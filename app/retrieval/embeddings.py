"""Wraps a local sentence-transformers embedding model.

Using a local open-source embedder (bge-small) instead of an API means: no per-call
cost, no network dependency for indexing, and it's small enough to run comfortably
on a CPU for a demo-sized document collection.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings


class EmbeddingModel:
    _instance: "EmbeddingModel | None" = None

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.embedding_model
        self.model = SentenceTransformer(self.model_name)

    @classmethod
    def get(cls) -> "EmbeddingModel":
        """Lazy singleton so we only load the model weights once per process."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def embed_query(self, query: str) -> np.ndarray:
        # bge models recommend a query instruction prefix for asymmetric search.
        prefixed = f"Represent this sentence for searching relevant passages: {query}"
        return self.model.encode([prefixed], normalize_embeddings=True)[0]
