"""Small RAG demo: TF-IDF retrieval, then answer generation with a local Ollama model."""
import collections, json, math, re, sys, urllib.request

def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def retrieve(question, chunks, k=2):
    df = collections.Counter(w for c in chunks for w in set(words(c)))
    def vector(text):
        return {w: n * math.log(1 + len(chunks) / df[w]) for w, n in collections.Counter(words(text)).items() if w in df}
    def cosine(a, b):
        norm = math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
        return sum(a[w] * b.get(w, 0) for w in a) / norm if norm else 0
    q = vector(question)
    return sorted(chunks, key=lambda c: cosine(q, vector(c)), reverse=True)[:k]

def generate(question, context):
    prompt = f"Answer using only this context.\n{context}\nQuestion: {question}"
    body = json.dumps({"model": "llama3.2", "prompt": prompt, "stream": False}).encode()
    with urllib.request.urlopen("http://localhost:11434/api/generate", body, timeout=120) as r:
        return json.load(r)["response"]

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is the minimum CGPA?"
    with open("notes.txt", encoding="utf-8") as f:
        chunks = [p.strip() for p in f.read().split("\n\n") if p.strip()]
    context = "\n".join(retrieve(question, chunks))
    try:
        print(generate(question, context))
    except OSError:
        print("Ollama is not running. Retrieved context:\n" + context)
