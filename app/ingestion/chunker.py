"""Semantic chunking.

Naive chunkers split every N characters, which regularly cuts a sentence, a table
row, or a code block in half — and the resulting garbage chunk poisons retrieval
downstream. This chunker instead:

  1. Splits text into sentences.
  2. Embeds each sentence.
  3. Walks through consecutive sentences and starts a new chunk when the
     cosine similarity between consecutive sentence embeddings drops below a
     threshold (i.e. the topic shifts) OR the running chunk exceeds a target
     token budget.
  4. Adds a small sentence-level overlap between chunks so context isn't lost
     at boundaries.

This is a lightweight version of the "semantic chunking" technique described in
several RAG papers/blog posts (e.g. Greg Kamradt's semantic chunking write-up) —
implemented here from scratch rather than pulled from a library, since retrieval
quality lives and dies by chunk quality.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from uuid import uuid4

import numpy as np

from app.config import settings
from app.ingestion.parser import ParsedPage
from app.retrieval.embeddings import EmbeddingModel

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page_number: int
    chunk_index: int
    metadata: dict = field(default_factory=dict)


def split_sentences(text: str) -> list[str]:
    # Collapse excess whitespace first so the regex behaves predictably.
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = _SENTENCE_SPLIT_RE.split(text)
    return [s.strip() for s in sentences if s.strip()]


def _approx_token_count(text: str) -> int:
    # Cheap approximation (~4 chars/token for English) — avoids pulling in a
    # tokenizer just for chunk sizing.
    return max(1, len(text) // 4)


class SemanticChunker:
    def __init__(self, embedder: EmbeddingModel | None = None):
        self.embedder = embedder or EmbeddingModel()
        self.similarity_threshold = settings.semantic_similarity_threshold
        self.target_tokens = settings.chunk_target_tokens
        self.overlap_sentences = settings.chunk_overlap_sentences

    def chunk_page(self, page: ParsedPage) -> list[Chunk]:
        sentences = split_sentences(page.text)
        if not sentences:
            return []
        if len(sentences) == 1:
            return [
                Chunk(
                    id=str(uuid4()),
                    text=sentences[0],
                    source=page.source,
                    page_number=page.page_number,
                    chunk_index=0,
                )
            ]

        embeddings = self.embedder.embed_texts(sentences)
        boundaries = self._find_boundaries(embeddings, sentences)

        chunks: list[Chunk] = []
        start = 0
        all_ends = boundaries + [len(sentences)]
        for chunk_idx, end in enumerate(all_ends):
            group = sentences[start:end]
            if group:
                chunks.append(
                    Chunk(
                        id=str(uuid4()),
                        text=" ".join(group),
                        source=page.source,
                        page_number=page.page_number,
                        chunk_index=chunk_idx,
                    )
                )
            # Sentence-level overlap: the next chunk starts a few sentences
            # before this one ended, so context carries across the boundary.
            start = max(end - self.overlap_sentences, 0)
        return chunks

    def _find_boundaries(self, embeddings: np.ndarray, sentences: list[str]) -> list[int]:
        """Return sentence indices where a new chunk should start."""
        boundaries: list[int] = []
        running_tokens = _approx_token_count(sentences[0])

        for i in range(1, len(sentences)):
            sim = _cosine_similarity(embeddings[i - 1], embeddings[i])
            running_tokens += _approx_token_count(sentences[i])

            topic_shift = sim < self.similarity_threshold
            too_long = running_tokens > self.target_tokens

            if topic_shift or too_long:
                boundaries.append(i)
                running_tokens = _approx_token_count(sentences[i])

        return boundaries

    def chunk_pages(self, pages: list[ParsedPage]) -> list[Chunk]:
        all_chunks: list[Chunk] = []
        for page in pages:
            all_chunks.extend(self.chunk_page(page))
        return all_chunks


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-8
    return float(np.dot(a, b) / denom)
