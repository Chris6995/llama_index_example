##### RAG con LlamaIndex y Qdrant #####


# En este código RAG se configura un reranker para mejorar la relevancia de los resultados
# recuperados de la base de datos vectorial Qdrant. Utilizamos un modelo de cross-encoder
# para reevaluar y ordenar los documentos recuperados antes de generar la respuesta

### ---------------- Configurar la base de datos vectorial Qdrant ---------------- ###

# establecer conexión con Qdrant (nuestra base de datos vectorial local) para RAG

# importamos el cliente Qdrant
import qdrant_client
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core import SimpleDirectoryReader
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings
from llama_index.llms.ollama import Ollama
from llama_index.core import PromptTemplate

# En Qdrant cada colección puede contener un conjunto de vectores. 
# Aquí, «chat_with_docs» está destinado a almacenar embeddings del documento para RAG

collection_name="chat_with_docs"

# inicializa una instancia de QdrantClient y la conectamos a Qdrant localmente
client = qdrant_client.QdrantClient(
    host="localhost",
    port=6333
)

### ----------------  Leer los documentos ---------------- ### 

# A continuación, configuraremos un cargador de documentos que lea archivos de un directorio específico
# y extraiga su contenido para utilizarlo en nuestro proceso RAG.

# Esto nos permitirá recuperar texto de archivos PDF, que posteriormente transformaremos 
# en incrustaciones y almacenaremos en la base de datos vectorial Qdrant creada anteriormente. 


# especificar la ruta del directorio de entrada que contiene los documentos PDF
input_dir_path = './docs'

# crear una instancia del cargador de documentos
loader = SimpleDirectoryReader(
            input_dir = input_dir_path,
            required_exts=[".pdf"],
            recursive=True
        )
# cargar los documentos desde el directorio especificado
docs = loader.load_data()

### ----------------  Crear el índice vectorial con Qdrant ---------------- ###

# función para crear el índice vectorial utilizando Qdrant
def create_index(documents):
    # configurar el almacen de vectores Qdrant
    vector_store = QdrantVectorStore(client=client,collection_name=collection_name)
    # configurar el contexto de almacenamiento
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    # crear el índice vectorial a partir de los documentos
    index = VectorStoreIndex.from_documents(documents,storage_context=storage_context)
    # devolver el índice creado
    return index

### ----------------  Cargar el modelo de embedding y los datos del índice ---------------- ###

# configurar el modelo de incrustación HuggingFace
embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    # model_name="BAAI/bge-large-en-v1.5/" # ocupa mucha más memoria
    trust_remote_code=True)

# asignar el modelo embedding a la configuración global
Settings.embed_model = embed_model
# crear el índice vectorial con los documentos cargados
index = create_index(docs)

### ----------------  Cargar el LLM ---------------- ###

# configurar el modelo Ollama
llm = Ollama(model="llama3.2:1b", request_timeout=120.0)

# asignar el modelo LLM a la configuración global
Settings.llm = llm


### ----------------  Definir la plantilla de prompts ---------------- ###


# definir la plantilla de prompt para preguntas y respuestas
template = """La información contextual se encuentra a continuación:
              ---------------------
              {context_str}
              ---------------------
              Dada la información contextual anterior, quiero que pienses
              paso a paso para responder a la pregunta de forma concisa.
              Si no sabes la respuesta, di «¡No lo sé!».

              Pregunta: {query_str}

              Respuesta: """

# crear el prompt de preguntas y respuestas
qa_prompt_tmpl = PromptTemplate(template)

### ---------------- Reranking ---------------- ###
# importar SentenceTransformerRerank desde LlamaIndex

# configurar el reranker utilizando un modelo de cross-encoder
rerank = SentenceTransformerRerank(
    model="cross-encoder/ms-marco-MiniLM-L-2-v2", 
    top_n=3
)

### ----------------  Consultar el documento ---------------- ###
# crear el motor de consulta a partir del índice vectorial
query_engine = index.as_query_engine(
    similarity_top_k=5, # subir a 10 si puede el hardware
    # node_postprocessors=[rerank] # añadir el reranker al motor de consulta
                                     )
# actualizar los prompts del motor de consulta
query_engine.update_prompts(
    {"response_synthesizer:text_qa_template": qa_prompt_tmpl}
)

# realizar una consulta de ejemplo
response = query_engine.query("Dónde nació Tesla?")
print(response)