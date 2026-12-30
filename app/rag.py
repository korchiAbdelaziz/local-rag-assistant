"""Core RAG pipeline: chunking, lightweight embeddings, retrieval, generation.

Design notes
------------
- Embeddings: a dependency-free TF-IDF vectorizer stands in for a neural
  embedding model (e.g. nomic-embed-text via Ollama) so the demo runs
  anywhere with zero downloads. Swap `TfidfEmbedder` for OllamaEmbeddings
  from langchain-ollama in production; the interface stays identical.
- Vector store: in-memory cosine similarity over chunk vectors. Swap for
  Chroma/FAISS/pgvector behind the same `VectorStore` interface.
- Generation: Ollama (local LLM) when reachable, otherwise an extractive
  fallback that answers from the retrieved chunks. Data never leaves the
  machine in either mode.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field

try:
    import httpx
except ImportError:  # demo must run with zero installs
    httpx = None

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def chunk_text(text: str, size: int = 280, overlap: int = 40) -> list[str]:
    """Split text into overlapping character chunks on word boundaries."""
    words, chunks, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > size and current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail + " " + word).strip()
        else:
            current = (current + " " + word).strip()
    if current:
        chunks.append(current)
    return chunks


class TfidfEmbedder:
    """Lightweight TF-IDF embeddings (no model download, fully offline)."""

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}

    def fit(self, docs: list[str]) -> None:
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(tokenize(doc)))
        n = max(len(docs), 1)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

    def embed(self, text: str) -> dict[str, float]:
        tf = Counter(tokenize(text))
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}


@dataclass
class Chunk:
    text: str
    source: str
    vector: dict[str, float] = field(default_factory=dict)


class VectorStore:
    def __init__(self) -> None:
        self.embedder = TfidfEmbedder()
        self.chunks: list[Chunk] = []

    def ingest(self, documents: list[dict]) -> int:
        """documents: [{'source': str, 'text': str}] -> number of chunks."""
        new: list[Chunk] = []
        for doc in documents:
            for piece in chunk_text(doc["text"]):
                new.append(Chunk(text=piece, source=doc.get("source", "unknown")))
        self.chunks.extend(new)
        self.embedder.fit([c.text for c in self.chunks])
        for chunk in self.chunks:
            chunk.vector = self.embedder.embed(chunk.text)
        return len(new)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self.embedder.embed(query)
        scored = [
            (c, sum(q.get(t, 0.0) * v for t, v in c.vector.items()))
            for c in self.chunks
        ]
        return sorted(scored, key=lambda x: x[1], reverse=True)[:k]


def _ollama_generate(prompt: str) -> str | None:
    if httpx is None:
        return None
    try:
        r = httpx.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=30,
        )
        r.raise_for_status()
        return r.json().get("response", "").strip() or None
    except Exception:
        return None  # Ollama not running -> extractive fallback


def answer(store: VectorStore, question: str, k: int = 3) -> dict:
    hits = [(c, s) for c, s in store.search(question, k) if s > 0]
    if not hits:
        return {"answer": "I don't have information about that in the app data yet.",
                "sources": [], "mode": "fallback"}
    context = "\n\n".join(f"[{c.source}] {c.text}" for c, _ in hits)
    prompt = (
        "You are the in-app assistant. Answer the user question using ONLY "
        "the context below. Be concise and helpful.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    generated = _ollama_generate(prompt)
    if generated:
        return {"answer": generated,
                "sources": [c.source for c, _ in hits], "mode": "ollama"}
    # Extractive fallback: best-matching chunk, trimmed to a clean excerpt.
    best = hits[0][0].text
    return {"answer": best[:400].strip(),
            "sources": [c.source for c, _ in hits], "mode": "fallback"}
