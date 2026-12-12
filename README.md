# Python RAG Q&A

Retrieves the most relevant notes with TF-IDF and cosine similarity, then asks a local LLM to answer from them.

## Run
1. Install Ollama and run `ollama pull llama3.2`
2. `python rag.py "What is the minimum CGPA?"`

Without Ollama, the script prints the retrieved text only.
