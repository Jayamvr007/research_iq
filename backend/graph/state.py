"""
ResearchIQ — LangGraph State Definition
"""

from typing import TypedDict, Annotated, Optional
import operator


class ResearchState(TypedDict):
    """
    The shared state object passed between every node in the LangGraph.
    All agents read from and write to this state.
    """
    # Input
    query: str
    mode: str                       # "deep" or "quick"
    use_internal_kb: bool
    domains: list[str]

    # Guardrails
    guardrail_triggered: bool       # True if rejected
    guardrail_reason: str           # Rejection message

    # Planning output
    sub_questions: list[str]        # Agent 1 creates these

    # Retrieval output
    retrieved_passages: list[dict]  # Agent 2 finds these
    retrieval_quality_score: float  # RAGAS context scores
    retrieval_attempts: int         # Count retries

    # Report generation
    report_draft: str               # Agent 3 writes this
    citations: list[dict]
    report_quality_score: float     # RAGAS faithfulness + LLM judge
    refinement_feedback: str        # Critic's notes for improvement
    refinement_attempts: int        # Count refinement loops

    # Final
    final_report: str
    quality_scores: dict
    metadata: dict
    error: Optional[str]
