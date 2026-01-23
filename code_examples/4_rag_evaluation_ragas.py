# eval_ragas.py

import os
from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from datasets import Dataset
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# ====== IMPORTA O PEGA AQUÍ TU CÓDIGO PARA CREAR query_engine ======
# Al final debes tener: query_engine listo
# y también idealmente: index (para retriever si quieres)
# --------------------------------------------------------------

# Ejemplo: asumo que has construido query_engine como en tu script
# y aquí solo haces la evaluación.

# En este Código RAG se realiza un chunking explícito y ligero de los documentos
# antes de crear el índice vectorial en Qdrant. Esto permite un control más fino
# sobre el tamaño y la superposición de los chunks, optimizando la recuperación
# de información relevante para preguntas específicas.

import qdrant_client
from qdrant_client.http import models as qmodels

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
    PromptTemplate,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore


# ==== CONFIG QDRANT ====
collection_name = "chat_with_docs"
client = qdrant_client.QdrantClient(host="localhost", port=6333)

# ==== CARGA DE DOCS ====
loader = SimpleDirectoryReader(
    input_dir="./docs",
    required_exts=[".pdf"],
    recursive=True,
)
docs = loader.load_data()
print(f"[DEBUG] Documentos cargados: {len(docs)}")


# ==== AÑADIR MEATADATA A LOS DOCS ====
for doc in docs:
    file_path = doc.metadata.get("file_path", "")
    filename = os.path.basename(file_path)
    # los metadatos son un diccionario
    doc.metadata = {
        **(doc.metadata or {}),
        "doc_id": filename.replace(".pdf", ""),
        "filename": filename,
        "source_type": "pdf",
        "category": "biografia",  # ejemplo
    }

# Si queremos forzar los metadatos en los chunks, podemos añadirlos como diccionarios
"""
for doc in docs:
    doc.metadata["doc_id"] = "tesla"
    doc.metadata["category"] = "biografia"
"""

# ==== EMBEDDINGS LIGEROS ====
embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
Settings.embed_model = embed_model

# calcular dimensión y recrear colección
emb_dim = len(embed_model.get_text_embedding("test"))
print(f"[DEBUG] Dimensión de embedding: {emb_dim}")

# recreate colección
client.recreate_collection(
    collection_name=collection_name,
    vectors_config=qmodels.VectorParams(
        size=emb_dim, distance=qmodels.Distance.COSINE
    ),
)
print("[DEBUG] Colección recreada en Qdrant")

vector_store = QdrantVectorStore(client=client, collection_name=collection_name)
storage_context = StorageContext.from_defaults(vector_store=vector_store)


# ==== CHUNKING EXPLÍCITO Y LIGERO ====
splitter = SentenceSplitter(chunk_size=256, chunk_overlap=20)
chunks = splitter.get_nodes_from_documents(docs)
print(f"[DEBUG] Nodos/chunks creados: {len(chunks)}")

index = VectorStoreIndex(chunks, storage_context=storage_context)

# ==== LLM OLLAMA (EL MISMO QUE PROBASTE) ====
llm = Ollama(model="llama3.2:1b", request_timeout=60.0)
Settings.llm = llm

# ==== TEST SOLO DE RETRIEVAL (NO LLM) ====
question = "¿Qué era Nikola Tesla?"

retriever = index.as_retriever(similarity_top_k=2)
retrieved_nodes = retriever.retrieve(question)
print(f"[DEBUG] Nodos recuperados: {len(retrieved_nodes)}")

for i, n in enumerate(retrieved_nodes):
    text = n.node.get_content()
    print(f"\n[DEBUG] Chunk {i} longitud texto: {len(text)} caracteres")
    print(text[:400], "...")


# ==== PROMPT + QUERY ENGINE CON POCOS CHUNKS ====
template = """La información contextual se encuentra a continuación:
              ---------------------
              {context_str}
              ---------------------
              Dada la información contextual anterior, quiero que pienses
              paso a paso para responder a la pregunta de forma concisa.
              Si no sabes la respuesta, di «¡No lo sé!».

              Pregunta: {query_str}

              Respuesta: """

qa_prompt_tmpl = PromptTemplate(template)

query_engine = index.as_query_engine(
    similarity_top_k=2,        # MUY BAJO: solo 2 chunks de 256 → contexto pequeño
    response_mode="compact",   # respuesta compacta, menos tokens
)

query_engine.update_prompts(
    {"response_synthesizer:text_qa_template": qa_prompt_tmpl}
)

print("\n[DEBUG] Llamando al LLM con RAG minimal...")
response = query_engine.query(question)
print("\n[RESPUESTA]")
print(response)


def run_rag(question: str):
    """Ejecuta el RAG y devuelve answer + contexts (chunks usados)."""
    response = query_engine.query(question)

    answer = str(response)

    # contexts: lista de textos usados como evidencia
    contexts = []
    for sn in response.source_nodes:
        contexts.append(sn.node.get_content())

    return answer, contexts


# ====== DATASET DE PRUEBA ======
# pregunta y respuesta ideal
# ground_truth: respuesta "ideal" (puede ser 1 frase).
qa_pairs = [
    {
        "question": "¿Qué era Nikola Tesla?",
        "ground_truth": "Nikola Tesla fue un inventor e ingeniero eléctrico.",
    },
    {
        "question": "¿En qué campo destacó Nikola Tesla?",
        "ground_truth": "Destacó en ingeniería eléctrica y electromagnetismo.",
    },
    # añade más que estén explícitas en tu PDF
]

records = []
for item in qa_pairs:
    q = item["question"]
    gt = item["ground_truth"]

    answer, contexts = run_rag(q)

    records.append(
        {
            "question": q,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": gt,
        }
    )

df = pd.DataFrame(records)
print("\n=== Predicciones ===")
print(df[["question", "answer"]])

dataset = Dataset.from_pandas(df)

# ====== RAGAS ======
from ragas import evaluate
from ragas.metrics import (
    faithfulness, # qué tan fiel es la respuesta a los contextos
    answer_relevancy, # qué tan relevante es la respuesta respecto a la pregunta
    context_precision, # qué tan precisos son los contextos respecto a la pregunta
    context_recall, # qué tan completos son los contextos respecto a la pregunta
)

# ✅ Caso recomendado: usar un judge LLM cloud (OpenAI)
# Necesitas export OPENAI_API_KEY=...
# RAGAS detecta el provider por defecto en muchos setups.
# Si no, luego lo fijamos explícitamente.

groq_judge = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.0,
)
ragas_llm = LangchainLLMWrapper(groq_judge)
ragas_embeddings = embed_model # reutilizamos el mismo embedding ligero

results = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    llm=ragas_llm,
    embeddings=ragas_embeddings,
)

print("\n=== RAGAS results ===")
print(results)
print("\n=== RAGAS df ===")
print(results.to_pandas())
