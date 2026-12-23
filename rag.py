"""Chat with your notes (RAG) + score it (evals).
  python rag.py ask "What is a deadlock?"
  python rag.py eval
"""
import csv, re, sys
from pathlib import Path

CHUNK, OVERLAP, TOP_K = 120, 30, 3          # experiment with these
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM = "llama3.2"

def split(text):
    words = text.split()
    step = CHUNK - OVERLAP
    return [" ".join(words[i:i + CHUNK]) for i in range(0, max(len(words) - OVERLAP, 1), step)] if words else []

def load_chunks(folder="notes"):
    chunks = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            pages = [p.extract_text() or "" for p in PdfReader(path).pages]
        elif path.suffix.lower() in (".txt", ".md"):
            pages = [path.read_text(encoding="utf-8")]
        else:
            continue
        for number, page in enumerate(pages, 1):
            chunks += [{"file": path.name, "page": number, "text": t} for t in split(page)]
    if not chunks:
        sys.exit("No text found. Add PDF/TXT/MD files to the notes folder.")
    return chunks

class Index:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBED_MODEL)
        self.chunks = load_chunks()
        self.vectors = self.model.encode([c["text"] for c in self.chunks], normalize_embeddings=True)

    def search(self, question):
        query = self.model.encode([question], normalize_embeddings=True)[0]
        from rank_bm25 import BM25Okapi
        words = lambda t: re.findall(r"\w+", t.lower())
        bm25 = BM25Okapi([words(c["text"]) for c in self.chunks])
        scores = [0.0] * len(self.chunks)
        for ranking in ((self.vectors @ query).argsort()[::-1],
                        bm25.get_scores(words(question)).argsort()[::-1]):
            for rank, i in enumerate(ranking):
                scores[i] += 1 / (60 + rank)
        best = sorted(range(len(scores)), key=lambda i: -scores[i])[:TOP_K]
        return [self.chunks[i] for i in best]

def answer(question, found):
    import ollama
    context = "\n\n".join(f"[{c['file']} p.{c['page']}] {c['text']}" for c in found)
    prompt = ("Answer using only the context. Cite the source in brackets. "
              "If the answer is not there, say \"I don't know\".\n\n"
              f"Context:\n{context}\n\nQuestion: {question}")
    reply = ollama.chat(model=LLM, options={"temperature": 0}, messages=[{"role": "user", "content": prompt}])
    return reply["message"]["content"] + "\nSources: " + ", ".join(sorted({f"{c['file']} p.{c['page']}" for c in found}))

def evaluate(index):
    with open("questions.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("Add some questions to questions.csv first.")
    found_ok = answer_ok = 0
    for row in rows:
        found = index.search(row["question"])
        keyword = row["keyword"].lower()
        hit = keyword == "don't know" or any(keyword in c["text"].lower() for c in found)
        reply = answer(row["question"], found)
        correct = keyword in re.sub(r"\[.*?\]", "", reply.split("\nSources:")[0]).lower()
        found_ok += hit
        answer_ok += correct
        print(f"search={'OK ' if hit else 'BAD'} answer={'OK ' if correct else 'BAD'} {row['question']}")
    print(f"\nSearch score: {found_ok}/{len(rows)}   Answer score: {answer_ok}/{len(rows)}")

if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "ask" and len(sys.argv) > 2:
        index = Index()
        print(answer(sys.argv[2], index.search(sys.argv[2])))
    elif command == "eval":
        evaluate(Index())
    else:
        print(__doc__)
