#!/usr/bin/env python3
"""
ResearchIQ — Quick Start Script
Run this to ingest sample documents and test the full pipeline.

Usage:
    python scripts/quickstart.py
"""

import sys
import asyncio
sys.path.insert(0, "backend")

from rich.console import Console
from rich.panel import Panel
from rich.progress import track

console = Console()


async def main():
    console.print(Panel.fit(
        "[bold cyan]🧠 ResearchIQ — Quick Start[/bold cyan]\n"
        "This will test your setup end-to-end",
        border_style="cyan"
    ))

    # Step 1: Check Qdrant connection
    console.print("\n[bold]Step 1:[/bold] Testing Qdrant connection...")
    try:
        from core.qdrant_client import get_sync_client
        client = get_sync_client()
        client.get_collections()
        console.print("  ✅ Qdrant is running (in-memory)")
    except Exception as e:
        console.print(f"  ❌ Qdrant failed: {e}")
        return

    # Step 2: Test embedding model
    console.print("\n[bold]Step 2:[/bold] Loading embedding model (bge-m3)...")
    try:
        from retrieval.embedder import embedder
        test_vec = embedder.embed_query("test query")
        console.print(f"  ✅ Embedding model loaded (dim={len(test_vec)})")
    except Exception as e:
        console.print(f"  ❌ Embedding model failed: {e}")
        return

    # Step 3: Create a sample document and ingest it
    console.print("\n[bold]Step 3:[/bold] Creating and ingesting sample document...")
    import os
    sample_path = "/tmp/researchiq_sample.txt"
    with open(sample_path, "w") as f:
        f.write("""
        NVIDIA's AI Chip Market Dominance

        NVIDIA Corporation has established an overwhelming dominance in the AI accelerator
        market, holding approximately 80-90% market share as of 2024. The company's H100
        and A100 GPUs have become the de facto standard for training large language models.

        Key competitors attempting to challenge NVIDIA's position include:
        1. AMD with its MI300X GPU, claiming competitive performance on inference workloads
        2. Intel with its Gaudi 3 accelerator, targeting cost-conscious enterprise customers
        3. Google with its TPU v5, primarily used internally and via Google Cloud
        4. Cerebras Systems with wafer-scale processors for specific LLM workloads
        5. Groq with its LPU (Language Processing Unit) focused on low-latency inference

        NVIDIA's CUDA ecosystem remains its strongest competitive moat, with years of
        developer tooling, libraries (cuDNN, NCCL), and optimization making it difficult
        for enterprises to switch to alternative hardware.
        """)

    from retrieval.ingestion import DocumentIngester
    ingester = DocumentIngester()
    n_chunks = ingester.ingest(
        file_path=sample_path,
        metadata={"source": "sample_doc", "topic": "AI chips"},
    )
    console.print(f"  ✅ Ingested sample document ({n_chunks} chunks)")

    # Step 4: Test hybrid search
    console.print("\n[bold]Step 4:[/bold] Testing hybrid search...")
    from retrieval.hybrid_search import HybridSearcher
    searcher = HybridSearcher()
    results = await searcher.search_kb("NVIDIA competitors in AI chips", top_k=5)
    console.print(f"  ✅ Hybrid search returned {len(results)} results")
    if results:
        console.print(f"  📄 Top result: {results[0]['content'][:80]}...")

    # Step 5: Test reranking
    console.print("\n[bold]Step 5:[/bold] Testing cross-encoder reranking...")
    from retrieval.reranker import reranker
    reranked = reranker.rerank("NVIDIA competitors", results, top_n=3)
    console.print(f"  ✅ Reranked to top {len(reranked)} results")

    console.print("\n" + "─" * 50)
    console.print(Panel.fit(
        "[bold green]✅ All systems operational![/bold green]\n\n"
        "Next steps:\n"
        "1. Set your API keys in [cyan].env[/cyan]\n"
        "2. Start the backend: [cyan]cd backend && uvicorn main:app --reload[/cyan]\n"
        "3. Start the frontend: [cyan]cd frontend && npm run dev[/cyan]\n"
        "4. Open [cyan]http://localhost:3000[/cyan]",
        border_style="green"
    ))


if __name__ == "__main__":
    asyncio.run(main())
