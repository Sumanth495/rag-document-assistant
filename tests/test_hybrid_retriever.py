"""Unit tests for the RRF fusion logic (no model loading required — pure logic)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.retrieval.hybrid_retriever import HybridRetriever


class _FakeStore:
    pass


def test_rrf_fuses_and_boosts_docs_present_in_both_lists():
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.rrf_k = 60

    dense = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    sparse = [{"id": "b"}, {"id": "d"}, {"id": "a"}]

    fused = retriever._reciprocal_rank_fusion([dense, sparse])
    fused_ids = [f["id"] for f in fused]

    # "a" (rank1 dense, rank3 sparse) and "b" (rank2 dense, rank1 sparse)
    # should both outrank "c" and "d", which only appear in one list.
    assert set(fused_ids[:2]) == {"a", "b"}
    assert "c" in fused_ids and "d" in fused_ids


def test_rrf_handles_empty_lists():
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.rrf_k = 60
    assert retriever._reciprocal_rank_fusion([[], []]) == []


def test_rrf_single_list_preserves_order():
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.rrf_k = 60
    dense = [{"id": "x"}, {"id": "y"}, {"id": "z"}]
    fused = retriever._reciprocal_rank_fusion([dense, []])
    assert [f["id"] for f in fused] == ["x", "y", "z"]
