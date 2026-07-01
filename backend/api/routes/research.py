"""
ResearchIQ — /api/research endpoint with SSE streaming
"""

import time
import json
import logging
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from api.schemas import ResearchRequest, ResearchResponse
from graph.research_graph import run_research_graph
from guardrails.guardrail_engine import GuardrailEngine

logger = logging.getLogger(__name__)
router = APIRouter()
guardrail = GuardrailEngine()


async def event_stream(query: str, mode: str, use_internal_kb: bool, domains: list):
    """Generate SSE events as the research pipeline progresses."""

    def send(event: str, data: dict):
        return f"data: {json.dumps({'event': event, 'data': data})}\n\n"

    try:
        # Step 1 — Run LangGraph research graph
        yield send("status", {"message": "✅ Input received. Starting research..."})
        start_time = time.time()
        async for event in run_research_graph(
            query=query,
            mode=mode,
            use_internal_kb=use_internal_kb,
            domains=domains,
        ):
            yield send(event["type"], event["data"])

        elapsed = round(time.time() - start_time, 2)
        yield send("complete", {"latency_seconds": elapsed})

    except Exception as e:
        logger.error(f"Research pipeline error: {e}", exc_info=True)
        yield send("error", {"message": f"Internal error: {str(e)}"})


@router.post("/research/stream")
async def research_stream(request: ResearchRequest):
    """
    Stream research progress via Server-Sent Events (SSE).
    Frontend connects to this and receives real-time updates.
    """
    return StreamingResponse(
        event_stream(
            query=request.query,
            mode=request.mode,
            use_internal_kb=request.use_internal_kb,
            domains=request.domains,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/research", response_model=ResearchResponse)
async def research(request: ResearchRequest):
    """
    Standard (non-streaming) research endpoint.
    Returns the full report once the pipeline completes.
    """
    start_time = time.time()
    result = None

    async for event in run_research_graph(
        query=request.query,
        mode=request.mode,
        use_internal_kb=request.use_internal_kb,
        domains=request.domains,
    ):
        if event["type"] == "final_result":
            result = event["data"]

    elapsed = round(time.time() - start_time, 2)
    result["metadata"]["latency_seconds"] = elapsed
    return result
