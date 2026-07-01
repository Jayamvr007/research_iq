"""
ResearchIQ — Embedder using bge-m3
Generates dense vector embeddings using BAAI/bge-m3 (local, free, multilingual).
"""

import logging
import numpy as np
from FlagEmbedding import BGEM3FlagModel
from core.config import settings

logger = logging.getLogger(__name__)


class Embedder:
    """Singleton embedder using bge-m3 for dense embeddings."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        self.model = BGEM3FlagModel(
            settings.EMBEDDING_MODEL,
            use_fp16=True,       # Half precision for speed
        )
        self._initialized = True
        logger.info("✅ Embedding model loaded")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts. Returns list of 1024-dim vectors."""
        output = self.model.encode(
            texts,
            batch_size=12,
            max_length=8192,
            return_dense=True,
            return_sparse=False,    # Dense only for standard embedding
            return_colbert_vecs=False,
        )
        return output["dense_vecs"].tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_texts([query])[0]

    def embed_with_sparse(self, texts: list[str]) -> dict:
        """
        Embed with BOTH dense AND sparse weights (for hybrid search).
        bge-m3 is unique: it produces both from a single model pass.
        """
        output = self.model.encode(
            texts,
            batch_size=12,
            max_length=8192,
            return_dense=True,
            return_sparse=True,     # Also get sparse BM25-like weights
            return_colbert_vecs=False,
        )
        return {
            "dense": output["dense_vecs"].tolist(),
            "sparse": output["lexical_weights"],  # dict of {token_id: weight}
        }


# Singleton instance
embedder = Embedder()
