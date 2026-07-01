"""
ResearchIQ — Hybrid Search (Dense Vector + Sparse BM25)

Combines two types of search and fuses their scores with
Reciprocal Rank Fusion (RRF) for best-of-both results.

Dense search  → finds semantically similar documents
Sparse search → finds documents with exact keyword matches
RRF fusion    → combines rankings from both approaches
"""

import logging
from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.models import (
    SearchRequest,
    NamedVector,
    SparseVector,
    NamedSparseVector,
    Filter,
    FieldCondition,
    MatchValue,
)
from tavily import TavilyClient

from retrieval.embedder import embedder
from core.config import settings

logger = logging.getLogger(__name__)


from core.qdrant_client import get_sync_client

class HybridSearcher:
    def __init__(self):
        self.qdrant = get_sync_client()
        self.tavily = TavilyClient(api_key=settings.TAVILY_API_KEY)
        self.collection = settings.QDRANT_COLLECTION

    async def search_kb(
        self,
        query: str,
        top_k: int = 20,
        filters: dict = None,
    ) -> list[dict]:
        """
        Hybrid search on internal Qdrant knowledge base.
        Uses dense + sparse vectors with RRF fusion.
        """
        # Get both dense and sparse embeddings from bge-m3
        embeddings = embedder.embed_with_sparse([query])
        dense_vector = embeddings["dense"][0]
        sparse_weights = embeddings["sparse"][0]

        # Convert sparse weights to Qdrant SparseVector format
        indices = [int(k) for k in sparse_weights.keys()]
        values = [float(v) for v in sparse_weights.values()]

        # Run hybrid search sequentially (sync client) using the new v1.18 API
        dense_response = self.qdrant.query_points(
            collection_name=self.collection,
            query=dense_vector,
            using="dense",
            limit=top_k,
            with_payload=True,
        )
        dense_results = dense_response.points
        
        sparse_response = self.qdrant.query_points(
            collection_name=self.collection,
            query=SparseVector(indices=indices, values=values),
            using="sparse",
            limit=top_k,
            with_payload=True,
        )
        sparse_results = sparse_response.points

        # Apply RRF fusion to merge rankings
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results)
        return fused[:top_k]

    def _reciprocal_rank_fusion(
        self,
        dense_results: list,
        sparse_results: list,
        k: int = 60,
    ) -> list[dict]:
        """
        Reciprocal Rank Fusion (RRF):
        score(doc) = 1/(k + rank_in_dense) + 1/(k + rank_in_sparse)

        Docs that appear high in BOTH lists get the highest combined score.
        """
        scores = {}
        doc_data = {}

        for rank, result in enumerate(dense_results):
            doc_id = result.id
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
            doc_data[doc_id] = {
                "id": doc_id,
                "content": result.payload.get("content", ""),
                "metadata": result.payload.get("metadata", {}),
                "source": result.payload.get("source", "internal_kb"),
            }

        for rank, result in enumerate(sparse_results):
            doc_id = result.id
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
            if doc_id not in doc_data:
                doc_data[doc_id] = {
                    "id": doc_id,
                    "content": result.payload.get("content", ""),
                    "metadata": result.payload.get("metadata", {}),
                    "source": result.payload.get("source", "internal_kb"),
                }

        # Sort by fused RRF score (descending)
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            {**doc_data[doc_id], "rrf_score": score}
            for doc_id, score in sorted_docs
        ]

    async def search_web(self, query: str, max_results: int = 5) -> list[dict]:
        """Search the web using Tavily for current information."""
        logger.info(f"🌐 Web search: {query[:60]}")

        response = self.tavily.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",  # More thorough search
        )

        return [
            {
                "id": f"web_{i}",
                "content": r.get("content", ""),
                "metadata": {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "published_date": r.get("published_date", ""),
                },
                "source": "web",
                "rrf_score": 1.0,
            }
            for i, r in enumerate(response.get("results", []))
        ]

    async def search(
        self,
        query: str,
        web_query: str = None,
        use_internal_kb: bool = True,
        top_k: int = 20,
    ) -> list[dict]:
        """
        Combined search: internal KB + web search.
        Returns merged results ready for reranking.
        """
        results = []

        if use_internal_kb:
            kb_results = await self.search_kb(query, top_k=top_k)
            results.extend(kb_results)
            logger.info(f"📚 KB results: {len(kb_results)}")

        # Use raw query for web search to avoid bad results from HyDE passage + prevent Tavily length limit crashes
        actual_web_query = web_query if web_query else query
        if len(actual_web_query) > 390:
            logger.warning(f"⚠️ Web query too long ({len(actual_web_query)} chars). Truncating to 390.")
            actual_web_query = actual_web_query[:390]

        web_results = await self.search_web(actual_web_query, max_results=5)
        results.extend(web_results)
        logger.info(f"🌐 Web results: {len(web_results)}")

        return results
