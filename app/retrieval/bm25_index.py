"""BM25 sparse (keyword) index — the complement to dense vector search.

Dense embeddings capture meaning but often miss exact terms: product codes, IDs,
acronyms, names, numbers. BM25 catches exactly those, which is why hybrid search
(dense + sparse) consistently outperforms either alone in RAG literature.

This index is rebuilt in-memory on load, which is fine at portfolio scale
(thousands of chunks); a production system would persist the tokenized corpus.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.ingestion.chunker import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(self, persist_path: str | Path = "./data/vector_store/bm25.pkl"):
        self.persist_path = Path(persist_path)
        self.chunk_ids: list[str] = []
        self.chunk_texts: dict[str, str] = {}
        self.chunk_metadata: dict[str, dict] = {}
        self._bm25: BM25Okapi | None = None

    def build(self, chunks: list[Chunk]) -> None:
        self.chunk_ids = [c.id for c in chunks]
        self.chunk_texts = {c.id: c.text for c in chunks}
        self.chunk_metadata = {
            c.id: {"source": c.source, "page_number": c.page_number, "chunk_index": c.chunk_index}
            for c in chunks
        }
        tokenized_corpus = [tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._persist()

    def load_existing_chunks(self) -> list[Chunk]:
        """Reconstruct Chunk objects from the persisted index, so a fresh
        process can extend the corpus (via build()) without losing whatever
        was indexed in a previous run."""
        self._load()
        return [
            Chunk(
                id=cid,
                text=self.chunk_texts[cid],
                source=self.chunk_metadata[cid]["source"],
                page_number=self.chunk_metadata[cid]["page_number"],
                chunk_index=self.chunk_metadata[cid]["chunk_index"],
            )
            for cid in self.chunk_ids
        ]

    def search(self, query: str, top_k: int, sources: list[str] | None = None) -> list[dict]:
        if self._bm25 is None:
            self._load()
        if self._bm25 is None or not self.chunk_ids:
            return []

        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.chunk_ids, scores), key=lambda x: x[1], reverse=True)

        results = []
        for cid, score in ranked:
            if score <= 0:
                continue
            meta = self.chunk_metadata[cid]
            if sources and meta["source"] not in sources:
                continue
            results.append(
                {
                    "id": cid,
                    "text": self.chunk_texts[cid],
                    "metadata": meta,
                    "score": float(score),
                }
            )
            if len(results) >= top_k:
                break
        return results

    def _persist(self) -> None:
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.persist_path, "wb") as f:
            pickle.dump(
                {
                    "chunk_ids": self.chunk_ids,
                    "chunk_texts": self.chunk_texts,
                    "chunk_metadata": self.chunk_metadata,
                    "bm25": self._bm25,
                },
                f,
            )

    def _load(self) -> None:
        if not self.persist_path.exists():
            return
        with open(self.persist_path, "rb") as f:
            data = pickle.load(f)
        self.chunk_ids = data["chunk_ids"]
        self.chunk_texts = data["chunk_texts"]
        self.chunk_metadata = data["chunk_metadata"]
        self._bm25 = data["bm25"]
