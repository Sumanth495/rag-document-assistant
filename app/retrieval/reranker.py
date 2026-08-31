"""Cross-encoder re-ranking.

Bi-encoders (used for dense retrieval) embed the query and each document
*independently* then compare vectors — fast, but the model never sees the
query and document together. A cross-encoder feeds (query, document) pairs
through the model jointly, which is far more accurate at judging true
relevance, at the cost of being too slow to run over an entire corpus.

The standard pattern (used here) is: cheap hybrid retrieval narrows thousands
of chunks down to ~20 candidates, then the expensive cross-encoder re-ranks
just those 20 — getting most of the accuracy benefit at a fraction of the cost.
"""
from __future__ import annotations

from sentence_transformers import CrossEncoder

from app.config import settings


class Reranker:
    _instance: "Reranker | None" = None

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.reranker_model
        self.model = CrossEncoder(self.model_name)

    @classmethod
    def get(cls) -> "Reranker":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)

        for candidate, score in zip(candidates, scores):
            candidate["rerank_score"] = float(score)

        reranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
        return reranked[:top_k]
