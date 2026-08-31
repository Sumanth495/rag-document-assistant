# Hybrid RAG Research Assistant

A retrieval-augmented generation system for querying your own research papers and documents
(PDF, DOCX, Markdown, TXT), built with a **custom hybrid retrieval core** (dense + BM25 +
reciprocal rank fusion + cross-encoder re-ranking) and a lightweight LangChain generation layer,
served via FastAPI with a Streamlit UI supporting multi-document chat and persistent history.

Built to demonstrate both ML depth (retrieval quality, evaluation) and SDE fundamentals
(API design, containerization, testing).

## Why this isn't "just another LangChain RAG tutorial"

Most RAG demos wrap a vector store's `.similarity_search()` and call it done. This project
implements the pieces that actually determine answer quality from scratch:

- **Semantic chunking** — splits on embedding-based topic shifts instead of fixed character counts,
  so a chunk doesn't cut a table or paragraph in half.
- **Hybrid retrieval** — combines dense vector search (semantic meaning) with BM25 (exact keyword
  match) using Reciprocal Rank Fusion, because dense-only retrieval misses exact terms like
  product codes, names, or numbers.
- **Cross-encoder re-ranking** — a second, more expensive but more accurate model re-scores the
  top candidates before they reach the LLM.
- **Evaluation harness** — retrieval is measured (Recall@k, MRR) against a labeled QA set instead
  of eyeballing outputs, so retrieval changes are backed by numbers.

## Architecture

```
Document (PDF/DOCX/MD)
        │
        ▼
  ┌─────────────┐
  │   Parser    │  app/ingestion/parser.py
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │   Chunker   │  app/ingestion/chunker.py   (semantic, custom)
  └──────┬──────┘
         ▼
  ┌──────────────────────┐
  │  Embed + Index        │  app/retrieval/embeddings.py, vector_store.py, bm25_index.py
  └──────┬────────────────┘
         ▼
     [ Vector Store (Chroma) ] + [ BM25 Index ]
         │
Query ───┤
         ▼
  ┌────────────────────────┐
  │  Hybrid Retriever (RRF) │  app/retrieval/hybrid_retriever.py  (custom)
  └──────┬───────────────────┘
         ▼
  ┌────────────────────┐
  │  Cross-Encoder      │  app/retrieval/reranker.py  (custom)
  │  Re-ranker          │
  └──────┬──────────────┘
         ▼
  ┌────────────────────┐
  │  RAG Chain (LangChain) │  app/generation/rag_chain.py
  │  + citations          │
  └──────┬──────────────┘
         ▼
      Answer + cited sources
```

## Stack

| Layer          | Choice                                  | Why |
|----------------|------------------------------------------|-----|
| Parsing        | PyMuPDF, python-docx                     | Fast, reliable text + metadata extraction |
| Embeddings     | `BAAI/bge-small-en-v1.5` (local, free)   | No API cost, good MTEB score for size |
| Vector store   | Chroma (local, embedded)                 | Zero infra to run locally/in a container |
| Sparse search  | `rank_bm25`                              | Simple, dependency-light BM25 |
| Re-ranker      | `BAAI/bge-reranker-base` (cross-encoder) | Big quality jump over pure retrieval |
| Orchestration  | LangChain                                | Prompt templates, LLM call, streaming |
| LLM            | Any model via OpenRouter (swappable)     | Configurable via `.env`, no GPU needed for any component |
| API            | FastAPI                                  | Async, typed, auto-docs |
| UI             | Streamlit                                | Fast to build, good enough for a demo |
| Eval           | Custom harness + RAGAS-style metrics     | Recall@k, MRR, answer relevance |

## Project layout

```
app/
  ingestion/
    parser.py         # PDF/DOCX/MD -> raw text + metadata
    chunker.py         # semantic chunking (custom)
  retrieval/
    embeddings.py       # embedding model wrapper
    vector_store.py      # Chroma wrapper
    bm25_index.py         # BM25 sparse index (custom)
    hybrid_retriever.py    # dense + sparse fusion via RRF (custom)
    reranker.py             # cross-encoder re-ranking (custom)
  generation/
    rag_chain.py             # LangChain generation + citation formatting
  eval/
    eval_set.json             # labeled QA pairs
    evaluate.py                 # retrieval + generation metrics
  storage/
    db.py                        # SQLite: document registry + persistent chat history
  api/
    main.py                      # FastAPI app
frontend/
  streamlit_app.py               # chat UI (multi-document selection, persisted history)
scripts/
  ingest_docs.py                  # CLI to index a folder of documents
```

## Multi-document chat & persistent history

Every uploaded document is recorded in a small SQLite registry (`data/app.db`) alongside its
page/chunk counts. The Streamlit sidebar lists all indexed documents and lets you optionally
select a subset to scope retrieval to — leave the selection empty to search across everything
indexed. Chat messages (and the citations attached to each answer) are also persisted to SQLite,
so history survives a server restart instead of living only in Streamlit's session state.

## Running locally

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # add your OPENROUTER_API_KEY

# Index documents
python scripts/ingest_docs.py --path ./data/uploads

# Run API
uvicorn app.api.main:app --reload --port 8000

# Run UI (separate terminal)
streamlit run frontend/streamlit_app.py
```

## Running with Docker

```bash
docker compose up --build
```

## Evaluation

```bash
python -m app.eval.evaluate
```

Outputs Recall@5, MRR, and (if an LLM key is set) an LLM-judged answer-relevance score,
so retrieval changes can be measured rather than eyeballed.

## Deployment

This is set up to deploy straightforwardly as a Docker container on Fly.io or Render:
1. `fly launch` (or connect the repo on Render) — both auto-detect the Dockerfile
2. Set `OPENROUTER_API_KEY` as a secret/env var in the platform's dashboard
3. Mount a persistent volume for `data/vector_store` if you want the index to survive restarts

## Resume-ready framing

**Hybrid Retrieval-Augmented Generation (RAG) Research Assistant**
*Python | FastAPI | Streamlit | ChromaDB | LangChain | Sentence Transformers | BM25 | OpenRouter LLM*

- Built an end-to-end RAG assistant answering questions over uploaded PDF, DOCX, Markdown, and TXT
  documents using hybrid dense and sparse retrieval.
- Implemented semantic chunking with `BAAI/bge-small-en-v1.5` embeddings, indexed documents in
  ChromaDB, and combined vector similarity with BM25 lexical retrieval (fused via Reciprocal Rank
  Fusion) for improved recall.
- Improved retrieval quality using a cross-encoder (`BAAI/bge-reranker-base`) reranking stage before
  passing context to the LLM, reducing irrelevant retrievals and improving answer grounding
  (measure Recall@5 before/after on your own eval set and put the real number here).
- Developed a FastAPI backend for document ingestion, indexing, retrieval, and citation-aware
  answer generation, with a Streamlit frontend supporting multi-document chat, page-level
  citations, and persistent chat history (SQLite-backed).
- Engineered document metadata management (source, page number, chunk ID) to generate traceable
  citations and support querying across multiple uploaded research papers.
