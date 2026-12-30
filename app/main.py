"""FastAPI service exposing the local RAG assistant.

Endpoints: GET /health, POST /ingest, POST /chat.
Run: uvicorn app.main:app --reload
"""
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from .rag import VectorStore, answer

app = FastAPI(title="Local RAG Assistant", version="1.0.0")
store = VectorStore()

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@app.on_event("startup")
def load_sample_data() -> None:
    docs = [
        {"source": p.name, "text": p.read_text(encoding="utf-8")}
        for p in sorted(DATA_DIR.glob("*.md"))
    ]
    if docs:
        store.ingest(docs)


class IngestRequest(BaseModel):
    documents: list[dict]  # [{"source": "faq.md", "text": "..."}]


class ChatRequest(BaseModel):
    question: str
    k: int = 3


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks_indexed": len(store.chunks)}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    added = store.ingest(req.documents)
    return {"chunks_added": added, "chunks_indexed": len(store.chunks)}


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    return answer(store, req.question, req.k)
