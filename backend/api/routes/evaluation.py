"""
ResearchIQ — /api/evaluation endpoint
Returns aggregate quality metrics across all research requests.
"""

from fastapi import APIRouter
from api.schemas import EvaluationResponse

router = APIRouter()

# In-memory store for demo. In production, use a database.
evaluation_store = []


def record_evaluation(scores: dict):
    """Called after each research request to store metrics."""
    evaluation_store.append(scores)


@router.get("/evaluation/metrics", response_model=EvaluationResponse)
async def get_metrics():
    """Return aggregated evaluation metrics across all requests."""
    if not evaluation_store:
        return EvaluationResponse(
            average_faithfulness=0,
            average_relevancy=0,
            average_context_precision=0,
            average_context_recall=0,
            total_requests=0,
            pass_rate=0,
        )

    n = len(evaluation_store)
    passed = sum(1 for s in evaluation_store if s.get("overall") == "PASS")

    return EvaluationResponse(
        average_faithfulness=round(sum(s.get("faithfulness", 0) for s in evaluation_store) / n, 3),
        average_relevancy=round(sum(s.get("answer_relevancy", 0) for s in evaluation_store) / n, 3),
        average_context_precision=round(sum(s.get("context_precision", 0) for s in evaluation_store) / n, 3),
        average_context_recall=round(sum(s.get("context_recall", 0) for s in evaluation_store) / n, 3),
        total_requests=n,
        pass_rate=round(passed / n, 3),
    )
