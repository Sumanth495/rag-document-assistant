"""Thin wrapper around Chroma for dense vector storage/search.

Chroma runs embedded (no separate server process needed), which keeps the demo
easy to run locally or in a single Docker container — a managed vector DB would
be overkill for a portfolio-scale document set.
"""
from __future__ import annotations

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings
from app.ingestion.chunker import Chunk
from app.retrieval.embeddings import EmbeddingModel


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=settings.vector_store_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = EmbeddingModel.get()

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        embeddings = self.embedder.embed_texts([c.text for c in chunks])
        self.collection.add(
            ids=[c.id for c in chunks],
            embeddings=[e.tolist() for e in embeddings],
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "source": c.source,
                    "page_number": c.page_number,
                    "chunk_index": c.chunk_index,
                    "chunk_id": c.id,
                }
                for c in chunks
            ],
        )

    def search(self, query: str, top_k: int, sources: list[str] | None = None) -> list[dict]:
        query_embedding = self.embedder.embed_query(query)
        where = {"source": {"$in": sources}} if sources else None
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where,
        )
        return _format_results(results)

    def count(self) -> int:
        return self.collection.count()


def _format_results(results: dict) -> list[dict]:
    out = []
    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]
    for i in range(len(ids)):
        out.append(
            {
                "id": ids[i],
                "text": docs[i],
                "metadata": metas[i],
                # Chroma returns cosine distance; convert to a similarity score.
                "score": 1 - dists[i],
            }
        )
    return out
