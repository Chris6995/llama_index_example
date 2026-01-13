# Proyecto RAG con LlamaIndex + Ollama

Este proyecto crea un RAG local usando LlamaIndex y Ollama. Indexa documentos en `docs/` y consulta con un LLM local.

## Requisitos

- Python 3.10+
- Ollama instalado y en ejecucion
- Modelos descargados en Ollama

Modelos sugeridos:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

## Instalacion

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

1) Agrega documentos en `data/` (txt, md, pdf, etc.)
2) Indexa:

```bash
python rag_cli.py ingest
```

3) Consulta:

```bash
python rag_cli.py query "Tu pregunta aqui"
```

## Configuracion

Puedes cambiar modelos con variables de entorno:

```bash
export OLLAMA_MODEL=llama3.1
export OLLAMA_EMBED_MODEL=nomic-embed-text
```

Opcionalmente crea un `.env` con esas variables.

## Notas

- El indice se guarda en `storage/`.
- Si cambias los documentos, vuelve a ejecutar `ingest`.
