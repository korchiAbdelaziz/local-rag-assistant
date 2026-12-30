"""Smoke demo: ingest sample docs and ask questions. No Ollama required."""
from pathlib import Path

from app.rag import VectorStore, answer

store = VectorStore()
docs = [
    {"source": p.name, "text": p.read_text(encoding="utf-8")}
    for p in sorted(Path("data").glob("*.md"))
]
print(f"Ingested {store.ingest(docs)} chunks from {len(docs)} documents\n")

for question in [
    "How do I book a caregiver?",
    "When am I charged for a visit?",
    "Is my mood data shared?",
]:
    result = answer(store, question)
    print(f"Q: {question}\nA ({result['mode']}): {result['answer'][:200]}")
    print(f"Sources: {result['sources']}\n")
