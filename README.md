# Local RAG Assistant

![Local RAG Assistant dashboard](assets/dashboard.webp)


A privacy-first **Retrieval-Augmented Generation (RAG)** assistant that can be
trained on the data of any mobile or web application and then guides users in
real time, answering their questions from the app's own content.

Everything runs **locally**: embeddings, retrieval and LLM inference
([Ollama](https://ollama.com)) stay on the machine, so user and business data
never leaves the infrastructure — a key requirement for sensitive domains
such as healthcare and care services.

## Why this project

- **Real need:** users get lost in apps; support teams repeat the same
  answers. An assistant grounded in the app's own documentation answers
  instantly and consistently.
- **Privacy by design:** no third-party AI API, no data exfiltration.
- **Grounded answers:** the LLM only answers from retrieved context, with
  sources, which limits hallucinations.

## Architecture

```
App docs / FAQ / help center
        │
        ▼
  Ingestion ──► Chunking (280 chars, 40 overlap)
        │
        ▼
  Embeddings ──► Vector store (cosine similarity)
        │              ▲
        │              │ top-k retrieval
        ▼              │
  FastAPI ──► /chat ──► Prompt (context + question)
                              │
                              ▼
                     Ollama local LLM ──► Answer + sources
                              │
                     (fallback: extractive answer
                      if Ollama is not running)
```

| Layer | This prototype | Production upgrade |
|---|---|---|
| Embeddings | TF-IDF (offline, zero download) | `nomic-embed-text` via Ollama / LangChain |
| Vector store | In-memory cosine search | Chroma / FAISS / pgvector |
| Orchestration | Plain Python pipeline | LangChain chains & retrievers |
| LLM | Ollama (`llama3.2`) + extractive fallback | Any Ollama model, quantized |
| API | FastAPI (`/health`, `/ingest`, `/chat`) | + auth, rate limiting, streaming |

The interfaces are deliberately identical between prototype and production,
so each component can be swapped without touching the API layer.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) Smoke demo (works without Ollama)
python demo.py

# 2) API server (sample docs in data/ are auto-ingested)
uvicorn app.main:app --reload
```

Optional — enable local LLM generation:

```bash
ollama pull llama3.2
ollama serve   # the API auto-detects it; otherwise it uses the fallback
```

## API examples

```bash
curl localhost:8000/health

curl -X POST localhost:8000/ingest -H 'Content-Type: application/json' -d '{
  "documents": [{"source": "faq.md", "text": "Refunds are issued within 5 days."}]
}'

curl -X POST localhost:8000/chat -H 'Content-Type: application/json' -d '{
  "question": "How do I book a caregiver?"
}'
# {"answer": "...", "sources": ["app-faq.md"], "mode": "ollama" | "fallback"}
```

## Project structure

```
app/rag.py     Chunking, embeddings, vector store, generation + fallback
app/main.py    FastAPI endpoints: /health, /ingest, /chat
data/          Sample application documentation (FAQ, features)
demo.py        Runnable smoke demo, no Ollama required
```

## Interview talking points

- **Problem:** app users need instant, accurate guidance; generic chatbots
  hallucinate and cloud APIs leak sensitive data.
- **Solution:** RAG grounded in the app's own docs, fully local inference
  with Ollama for confidentiality.
- **Key decisions:** chunk size/overlap trade-off, top-k retrieval, prompt
  constrained to context only, sources returned for trust, graceful
  extractive fallback when the LLM is unavailable.
- **Next steps:** neural embeddings + Chroma, streaming responses,
  evaluation set (faithfulness / answer relevance), per-tenant indexes.

## Likely Q&A

**Why RAG instead of fine-tuning?** Knowledge changes often; RAG updates by
re-ingesting documents, no retraining, and answers stay traceable to sources.

**Why local inference?** Data confidentiality (health/care data), no API
cost per token, works offline; trade-off is smaller models.

**How do you reduce hallucinations?** Context-only prompt, top-k retrieval
with similarity threshold, source attribution, fallback refusal when nothing
relevant is retrieved.

**How would you scale it?** Managed vector DB (pgvector/Chroma), async
ingestion queue, cached embeddings, quantized models, horizontal API replicas.

## Tech stack

Python · FastAPI · Ollama · LangChain (production) · RAG · TF-IDF embeddings
