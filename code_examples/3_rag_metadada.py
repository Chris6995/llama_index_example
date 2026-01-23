# En este Código RAG se realiza un chunking explícito y ligero de los documentos
# antes de crear el índice vectorial en Qdrant. Esto permite un control más fino
# sobre el tamaño y la superposición de los chunks, optimizando la recuperación
# de información relevante para preguntas específicas.
import os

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
