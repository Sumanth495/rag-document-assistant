"""Evaluation harness.

The point of this file is the thing most RAG side-projects skip: turning
"the demo looks fine" into an actual number. Two things are measured:

1. Retrieval quality — Recall@k and Mean Reciprocal Rank (MRR), computed
   against a hand-labeled QA set (app/eval/eval_set.json) where each question
   is tagged with which source document(s) actually answer it.
2. Generation quality (optional, needs an LLM key) — a simple LLM-as-judge
   relevance score, since exact-match scoring doesn't work for free-text answers.

Run: python -m app.eval.evaluate
"""
from __future__ import annotations

import json
from pathlib import Path

from app.generation.rag_chain import RAGChain
from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore

EVAL_SET_PATH = Path(__file__).parent / "eval_set.json"


def load_eval_set() -> list[dict]:
    with open(EVAL_SET_PATH) as f:
        data = json.load(f)
    return data["qa_pairs"]


def recall_at_k(retrieved_sources: list[str], relevant_sources: list[str]) -> float:
    if not relevant_sources:
        return 0.0
    hit = any(src in retrieved_sources for src in relevant_sources)
    return 1.0 if hit else 0.0


def reciprocal_rank(retrieved_sources: list[str], relevant_sources: list[str]) -> float:
    for rank, src in enumerate(retrieved_sources, start=1):
        if src in relevant_sources:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(top_k: int = 5, use_reranker: bool = True) -> dict:
    vector_store = VectorStore()
    bm25_index = BM25Index()
    retriever = HybridRetriever(vector_store, bm25_index)
    reranker = Reranker.get() if use_reranker else None

    qa_pairs = load_eval_set()
    recalls, mrrs = [], []

    for qa in qa_pairs:
        candidates = retriever.retrieve(qa["question"], top_k=max(top_k, 20))
        if reranker:
            candidates = reranker.rerank(qa["question"], candidates, top_k=top_k)
        else:
            candidates = candidates[:top_k]

        retrieved_sources = [c["metadata"]["source"] for c in candidates]
        recalls.append(recall_at_k(retrieved_sources, qa["relevant_sources"]))
        mrrs.append(reciprocal_rank(retrieved_sources, qa["relevant_sources"]))

    return {
        f"recall@{top_k}": sum(recalls) / len(recalls) if recalls else 0.0,
        "mrr": sum(mrrs) / len(mrrs) if mrrs else 0.0,
        "n_questions": len(qa_pairs),
    }


def evaluate_generation_relevance() -> dict:
    """LLM-as-judge: asks the LLM itself to rate 1-5 how well the generated
    answer addresses the question, given the reference answer. Crude but far
    better than no signal at all, and needs no extra dependencies."""
    vector_store = VectorStore()
    bm25_index = BM25Index()
    retriever = HybridRetriever(vector_store, bm25_index)
    reranker = Reranker.get()
    rag_chain = RAGChain()
    judge = RAGChain()  # reuse the same LLM as a judge

    qa_pairs = load_eval_set()
    scores = []

    for qa in qa_pairs:
        candidates = retriever.retrieve(qa["question"], top_k=20)
        reranked = reranker.rerank(qa["question"], candidates, top_k=5)
        result = rag_chain.answer(qa["question"], reranked)

        judge_prompt = (
            f"Question: {qa['question']}\n"
            f"Reference answer: {qa['reference_answer']}\n"
            f"Generated answer: {result.answer}\n\n"
            "Rate the generated answer's relevance and correctness vs the reference "
            "on a scale of 1-5. Reply with ONLY the number."
        )
        judge_result = judge.answer(judge_prompt, retrieved_chunks=[])
        try:
            score = float(judge_result.answer.strip().split()[0])
        except (ValueError, IndexError):
            score = None
        scores.append(score)

    valid_scores = [s for s in scores if s is not None]
    return {
        "avg_relevance_score": sum(valid_scores) / len(valid_scores) if valid_scores else None,
        "n_scored": len(valid_scores),
    }


if __name__ == "__main__":
    print("Evaluating retrieval (with re-ranking)...")
    retrieval_metrics = evaluate_retrieval(top_k=5, use_reranker=True)
    print(json.dumps(retrieval_metrics, indent=2))

    print("\nEvaluating retrieval WITHOUT re-ranking (baseline comparison)...")
    baseline_metrics = evaluate_retrieval(top_k=5, use_reranker=False)
    print(json.dumps(baseline_metrics, indent=2))

    print("\nEvaluating generation relevance (requires OPENROUTER_API_KEY)...")
    try:
        gen_metrics = evaluate_generation_relevance()
        print(json.dumps(gen_metrics, indent=2))
    except Exception as e:
        print(f"Skipped generation eval: {e}")
