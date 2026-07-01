"""
ResearchIQ — Qdrant Client Factory

Uses in-memory Qdrant for local development (no server needed!).
Switch to server mode for production by setting QDRANT_USE_SERVER=true in .env
"""

from qdrant_client import QdrantClient, AsyncQdrantClient
from core.config import settings
import logging

logger = logging.getLogger(__name__)

# Module-level singleton clients
_sync_client = None
_async_client = None


def get_sync_client() -> QdrantClient:
    global _sync_client
    if _sync_client is None:
        if getattr(settings, "QDRANT_USE_SERVER", False):
            _sync_client = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
            logger.info(f"Connected to Qdrant server at {settings.QDRANT_HOST}:{settings.QDRANT_PORT}")
        else:
            # Persistent local mode — perfect for dev, no Docker needed!
            _sync_client = QdrantClient(path="local_qdrant")
            logger.info("✅ Qdrant running in LOCAL DISK mode (dev)")
    return _sync_client


def get_async_client() -> AsyncQdrantClient:
    global _async_client
    if _async_client is None:
        if getattr(settings, "QDRANT_USE_SERVER", False):
            _async_client = AsyncQdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
        else:
            _async_client = AsyncQdrantClient(path="local_qdrant")
    return _async_client
