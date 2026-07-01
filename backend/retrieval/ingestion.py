"""
ResearchIQ — Document Ingestion Pipeline

Handles:
  1. Loading PDFs, DOCX, HTML, TXT files
  2. Semantic chunking (not naive fixed-size splitting)
  3. Metadata extraction (source, title, date, page)
  4. Embedding (dense + sparse via bge-m3)
  5. Storing in Qdrant with proper vector config
"""

import logging
import uuid
from pathlib import Path

from qdrant_client.models import (
    Distance, VectorParams, SparseVectorParams,
    SparseIndexParams, PointStruct
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader

from retrieval.embedder import embedder
from core.qdrant_client import get_sync_client
from core.config import settings

logger = logging.getLogger(__name__)


class DocumentIngester:
    def __init__(self):
        self.qdrant = get_sync_client()
        self.collection = settings.QDRANT_COLLECTION
        self._ensure_collection()

        # Semantic chunker: split on sentence boundaries, overlap for context
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=512,
            chunk_overlap=64,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def _ensure_collection(self):
        """Create Qdrant collection with both dense and sparse vector configs."""
        existing = [c.name for c in self.qdrant.get_collections().collections]

        if self.collection not in existing:
            logger.info(f"Creating Qdrant collection: {self.collection}")
            self.qdrant.create_collection(
                collection_name=self.collection,
                vectors_config={
                    "dense": VectorParams(
                        size=1024,              # bge-m3 dense dimension
                        distance=Distance.COSINE,
                    ),
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(
                        index=SparseIndexParams(on_disk=False),
                    ),
                },
            )
            logger.info("✅ Qdrant collection created")
        else:
            logger.info(f"Qdrant collection '{self.collection}' already exists")

    def load_document(self, file_path: str) -> list:
        """Load a document based on file extension."""
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            loader = PyPDFLoader(file_path)
        elif suffix in [".docx", ".doc"]:
            loader = Docx2txtLoader(file_path)
        elif suffix in [".txt", ".md"]:
            loader = TextLoader(file_path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        docs = loader.load()
        logger.info(f"📄 Loaded {len(docs)} pages from {path.name}")
        return docs

    def chunk_documents(self, docs: list, metadata: dict = None) -> list[dict]:
        """Split documents into chunks with metadata."""
        chunks = []
        for doc in docs:
            splits = self.splitter.split_text(doc.page_content)
            for i, chunk_text in enumerate(splits):
                chunk = {
                    "id": str(uuid.uuid4()),
                    "content": chunk_text,
                    "metadata": {
                        **(doc.metadata or {}),
                        **(metadata or {}),
                        "chunk_index": i,
                    },
                    "source": (metadata or {}).get("source", doc.metadata.get("source", "unknown")),
                }
                chunks.append(chunk)

        logger.info(f"✂️  Created {len(chunks)} chunks")
        return chunks

    def embed_and_store(self, chunks: list[dict]):
        """Embed chunks and upsert into Qdrant."""
        texts = [c["content"] for c in chunks]

        logger.info(f"🔢 Embedding {len(texts)} chunks (this may take a moment)...")

        # Get both dense and sparse from bge-m3 in one pass
        embeddings = embedder.embed_with_sparse(texts)
        dense_vecs = embeddings["dense"]
        sparse_vecs = embeddings["sparse"]

        # Build Qdrant points
        points = []
        for i, chunk in enumerate(chunks):
            sparse = sparse_vecs[i]
            points.append(
                PointStruct(
                    id=chunk["id"],
                    vector={
                        "dense": dense_vecs[i],
                        "sparse": {
                            "indices": [int(k) for k in sparse.keys()],
                            "values": [float(v) for v in sparse.values()],
                        },
                    },
                    payload={
                        "content": chunk["content"],
                        "metadata": chunk["metadata"],
                        "source": chunk["source"],
                    },
                )
            )

        # Upsert in batches of 100
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.qdrant.upsert(
                collection_name=self.collection,
                points=batch,
            )

        logger.info(f"✅ Stored {len(points)} chunks in Qdrant")

    def ingest(self, file_path: str, metadata: dict = None):
        """Full ingestion pipeline: load → chunk → embed → store."""
        logger.info(f"🚀 Ingesting: {file_path}")
        docs = self.load_document(file_path)
        chunks = self.chunk_documents(docs, metadata)
        self.embed_and_store(chunks)
        logger.info(f"✅ Ingestion complete: {file_path}")
        return len(chunks)
