from llama_index.llms.ollama import Ollama

llm = Ollama(model="llama3.2:1b", request_timeout=60.0)

resp = llm.complete("¿Dónde nació Nikola Tesla?")
print(resp)
