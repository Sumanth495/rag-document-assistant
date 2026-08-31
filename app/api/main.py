"""FastAPI service exposing the RAG pipeline.

- POST /documents/upload    — save + index a new document
- GET  /documents            — list all indexed documents (for multi-doc selection)
- POST /query                 — ask a question (optionally scoped to chosen docs), get a cited answer
- GET  /chat/history           — fetch persisted chat history
- DELETE /chat/history           — clear chat history
- GET  /health                    — basic liveness check
"""
from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.generation.rag_chain import RAGChain
from app.ingestion.chunker import SemanticChunker
from app.ingestion.parser import parse_document
from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore
from app.storage import db

app = FastAPI(title="Hybrid RAG Research Assistant", version="1.1.0")

UPLOAD_DIR = Path("./data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

db.init_db()

# Loaded once at startup — embedding/reranker models are expensive to load per-request.
_vector_store = VectorStore()
_bm25_index = BM25Index()
_chunker = SemanticChunker()
_retriever = HybridRetriever(_vector_store, _bm25_index)
_reranker = Reranker.get()
_rag_chain = RAGChain()

# BM25 needs the full chunk corpus to rebuild its index on each new upload.
# Reconstruct it from what was already persisted, so restarting the server
# doesn't silently drop previously-indexed documents from keyword search.
_all_chunks: list = _bm25_index.load_existing_chunks()


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    sources: list[str] | None = None  # restrict retrieval to these filenames, if given


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


class ChatMessageIn(BaseModel):
    role: str
    content: str
    sources: list[dict] | None = None


@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": _vector_store.count()}


@app.get("/documents")
def list_documents():
    return db.list_documents()


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".pdf", ".docx", ".md", ".txt"):
        raise HTTPException(400, f"Unsupported file type: {suffix}")

    dest = UPLOAD_DIR / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    pages = parse_document(dest)
    chunks = _chunker.chunk_pages(pages)

    _vector_store.add_chunks(chunks)
    _all_chunks.extend(chunks)
    _bm25_index.build(_all_chunks)  # rebuild sparse index over the full corpus

    db.add_document(filename=file.filename, pages=len(pages), chunks=len(chunks))

    return {"filename": file.filename, "pages": len(pages), "chunks": len(chunks)}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if _vector_store.count() == 0:
        raise HTTPException(400, "No documents indexed yet — upload a document first.")

    db.add_chat_message("user", request.question)

    candidates = _retriever.retrieve(
        request.question, top_k=_rerank_pool_size(), sources=request.sources
    )
    reranked = _reranker.rerank(request.question, candidates, top_k=request.top_k)

    if not reranked:
        answer_text = "I couldn't find anything relevant in the selected documents."
        db.add_chat_message("assistant", answer_text)
        return QueryResponse(answer=answer_text, sources=[])

    result = _rag_chain.answer(request.question, reranked)
    formatted_sources = _format_sources(result.sources)

    db.add_chat_message("assistant", result.answer, formatted_sources)
    return QueryResponse(answer=result.answer, sources=formatted_sources)


@app.get("/chat/history")
def chat_history():
    return db.get_chat_history()


@app.delete("/chat/history")
def clear_chat_history():
    db.clear_chat_history()
    return {"status": "cleared"}


def _rerank_pool_size() -> int:
    # Pull more candidates than final top_k so the re-ranker has room to work with.
    from app.config import settings

    return max(settings.dense_top_k, settings.sparse_top_k)


def _format_sources(chunks: list[dict]) -> list[dict]:
    return [
        {
            "source": c.get("metadata", {}).get("source"),
            "page": c.get("metadata", {}).get("page_number"),
            "chunk_id": c.get("metadata", {}).get("chunk_id"),
            "text_preview": c["text"][:200],
            "rerank_score": c.get("rerank_score"),
        }
        for c in chunks
    ]
