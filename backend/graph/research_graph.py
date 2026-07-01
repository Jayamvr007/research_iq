"""
ResearchIQ — LangGraph State Machine (The Orchestrator)

This is the "brain" of ResearchIQ. It defines the full research workflow
as a directed graph with conditional edges (retry loops for quality gates).

Graph Flow:
  START
    → plan_research
    → retrieve_evidence ←──────────────┐ (retry if quality low)
    → [check_retrieval_quality]         │
    → generate_report ←────────────────┼─┐ (refine if quality low)
    → evaluate_report                   │ │
    → [check_report_quality] ───────────┘─┘
    → deliver_report
    → END
"""

import logging
from typing import AsyncGenerator
from langgraph.graph import StateGraph, END

from graph.state import ResearchState
from graph.nodes import (
    check_guardrails,
    reject_query,
    plan_research,
    retrieve_evidence,
    generate_report,
    evaluate_report,
    check_output_guardrails,
    deliver_report,
    check_retrieval_quality,
    check_report_quality,
)

logger = logging.getLogger(__name__)


def route_guardrails(state: ResearchState) -> str:
    """Route based on guardrail check."""
    if state.get("guardrail_triggered"):
        return "reject_query"
    return "plan_research"


def route_output_guardrails(state: ResearchState) -> str:
    """Route based on output guardrail check."""
    if state.get("guardrail_triggered"):
        return "reject_query"
    return "deliver_report"


def build_graph() -> StateGraph:
    """Build and compile the LangGraph research workflow."""

    workflow = StateGraph(ResearchState)

    # ── Add Nodes ─────────────────────────────────────────
    workflow.add_node("check_guardrails", check_guardrails)
    workflow.add_node("reject_query", reject_query)
    workflow.add_node("plan_research", plan_research)
    workflow.add_node("retrieve_evidence", retrieve_evidence)
    workflow.add_node("generate_report", generate_report)
    workflow.add_node("evaluate_report", evaluate_report)
    workflow.add_node("check_output_guardrails", check_output_guardrails)
    workflow.add_node("deliver_report", deliver_report)

    # ── Entry Point ───────────────────────────────────────
    workflow.set_entry_point("check_guardrails")

    # ── Linear Edges ──────────────────────────────────────
    workflow.add_edge("reject_query", END)
    workflow.add_edge("plan_research", "retrieve_evidence")
    workflow.add_edge("generate_report", "evaluate_report")
    workflow.add_edge("deliver_report", END)

    # ── Conditional Edges (Quality Gates) ─────────────────
    workflow.add_conditional_edges(
        "check_guardrails",
        route_guardrails,
        {
            "reject_query": "reject_query",
            "plan_research": "plan_research",
        },
    )

    workflow.add_conditional_edges(
        "retrieve_evidence",
        check_retrieval_quality,
        {
            "retrieve_evidence": "retrieve_evidence",   # Retry retrieval
            "generate_report": "generate_report",       # Proceed to writing
        },
    )

    workflow.add_conditional_edges(
        "evaluate_report",
        check_report_quality,
        {
            "generate_report": "generate_report",       # Refine report
            "check_output_guardrails": "check_output_guardrails",  # Scan final report
        },
    )

    workflow.add_conditional_edges(
        "check_output_guardrails",
        route_output_guardrails,
        {
            "reject_query": "reject_query",
            "deliver_report": "deliver_report",
        },
    )

    return workflow.compile()


# Compile the graph once at module import
graph = build_graph()


async def run_research_graph(
    query: str,
    mode: str = "deep",
    use_internal_kb: bool = True,
    domains: list = [],
) -> AsyncGenerator[dict, None]:
    """
    Run the full research pipeline and yield events as they happen.
    Used by the SSE endpoint to stream progress to the frontend.
    """
    initial_state: ResearchState = {
        "query": query,
        "mode": mode,
        "use_internal_kb": use_internal_kb,
        "domains": domains,
        "sub_questions": [],
        "retrieved_passages": [],
        "retrieval_quality_score": 0.0,
        "retrieval_attempts": 0,
        "report_draft": "",
        "citations": [],
        "report_quality_score": 0.0,
        "refinement_feedback": "",
        "refinement_attempts": 0,
        "final_report": "",
        "quality_scores": {},
        "metadata": {},
        "error": None,
    }

    NODE_MESSAGES = {
        "check_guardrails": "🛡️ Guardrail: Analyzing query for safety and compliance...",
        "reject_query": "🚫 Guardrail: Query rejected.",
        "plan_research": "🗺️ Planner: Breaking query into sub-questions...",
        "retrieve_evidence": "🔍 Retriever: Searching KB + web with hybrid search...",
        "generate_report": "✍️ Writer: Generating structured report...",
        "evaluate_report": "⚖️ Evaluator: Grading report against RAGAS and LLM Judge rubric...",
        "check_output_guardrails": "🛡️ Guardrail: Scanning final report for unsafe content...",
        "deliver_report": "✅ Pipeline: Preparing final delivery...",
    }

    async for event in graph.astream(initial_state):
        node_name = list(event.keys())[0]
        node_state = event[node_name]

        # Yield status message to SSE stream
        yield {
            "type": "status",
            "data": {"message": NODE_MESSAGES.get(node_name, f"Running {node_name}...")}
        }

        # Yield quality scores when evaluation is done
        if node_name == "evaluate_report" and "quality_scores" in node_state:
            yield {
                "type": "quality_scores",
                "data": node_state["quality_scores"]
            }

        # Yield final result
        if node_name in ["deliver_report", "reject_query"]:
            yield {
                "type": "final_result",
                "data": {
                    "report": node_state.get("final_report", ""),
                    "citations": node_state.get("citations", []),
                    "quality_scores": node_state.get("quality_scores", {}),
                    "metadata": node_state.get("metadata", {}),
                }
            }
