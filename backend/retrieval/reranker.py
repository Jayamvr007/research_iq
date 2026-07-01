"""
ResearchIQ — Cross-Encoder Reranker

After hybrid search returns ~50 rough candidates,
the cross-encoder reads (query + each doc) together and
gives a precise relevance score. Top-N are selected.
"""

import logging
from sentence_transformers import CrossEncoder
from core.config import settings

logger = logging.getLogger(__name__)

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Cross-encoder reranker singleton."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        logger.info(f"Loading cross-encoder: {CROSS_ENCODER_MODEL}")
        self.model = CrossEncoder(CROSS_ENCODER_MODEL, max_length=512)
        self._initialized = True
        logger.info("✅ Cross-encoder loaded")

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_n: int = None,
    ) -> list[dict]:
        """
        Rerank documents using cross-encoder.

        Args:
            query: The search query
            documents: List of dicts with 'content' key
            top_n: Number of top results to return (default: settings.RERANK_TOP_N)

        Returns:
            Top-N documents sorted by relevance score (highest first)
        """
        if not documents:
            return []

        top_n = top_n or settings.RERANK_TOP_N

        # Create (query, document_text) pairs for the cross-encoder
        pairs = [(query, doc["content"]) for doc in documents]

        # Cross-encoder scores all pairs
        scores = self.model.predict(pairs)

        # Attach scores to documents and sort
        scored_docs = [
            {**doc, "rerank_score": float(score)}
            for doc, score in zip(documents, scores)
        ]
        scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)

        logger.info(
            f"📊 Reranked {len(documents)} docs → top {top_n} | "
            f"Best score: {scored_docs[0]['rerank_score']:.2f}"
        )

        return scored_docs[:top_n]


# Singleton
reranker = Reranker()
