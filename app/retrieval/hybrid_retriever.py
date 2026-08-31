"""Hybrid retrieval: fuses dense (vector) and sparse (BM25) rankings.

Why Reciprocal Rank Fusion (RRF) instead of averaging raw scores: cosine
similarity and BM25 scores live on completely different, incomparable scales,
so naively summing or weighting them is fragile and needs constant re-tuning.
RRF sidesteps this by only looking at *rank position* in each list:

    RRF_score(doc) = sum over each ranker of  1 / (k + rank_in_that_ranker)

Documents that rank highly in either (or both) lists float to the top, and the
constant `k` (60 is the standard default from the original RRF paper) dampens
the impact of any single very-high rank so one ranker can't dominate.
"""
from __future__ import annotations

from collections import defaultdict

from app.config import settings
from app.retrieval.bm25_index import BM25Index
from app.retrieval.vector_store import VectorStore


class HybridRetriever:
    def __init__(self, vector_store: VectorStore, bm25_index: BM25Index):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.rrf_k = settings.rrf_k

    def retrieve(self, query: str, top_k: int | None = None, sources: list[str] | None = None) -> list[dict]:
        top_k = top_k or settings.rerank_top_k
        dense_results = self.vector_store.search(query, top_k=settings.dense_top_k, sources=sources)
        sparse_results = self.bm25_index.search(query, top_k=settings.sparse_top_k, sources=sources)

        fused = self._reciprocal_rank_fusion([dense_results, sparse_results])
        return fused[:top_k]

    def _reciprocal_rank_fusion(self, ranked_lists: list[list[dict]]) -> list[dict]:
        scores: dict[str, float] = defaultdict(float)
        doc_lookup: dict[str, dict] = {}

        for ranked_list in ranked_lists:
            for rank, item in enumerate(ranked_list):
                doc_id = item["id"]
                scores[doc_id] += 1.0 / (self.rrf_k + rank + 1)
                doc_lookup[doc_id] = item

        fused_ids = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)
        results = []
        for doc_id in fused_ids:
            item = dict(doc_lookup[doc_id])
            item["rrf_score"] = scores[doc_id]
            results.append(item)
        return results
