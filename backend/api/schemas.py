"""
ResearchIQ — Pydantic Schemas for API Request/Response
"""

from typing import Optional
from pydantic import BaseModel, Field


# ── Request ───────────────────────────────────────────────

class ResearchRequest(BaseModel):
    query: str = Field(..., description="The research question", min_length=10)
    mode: str = Field(default="deep", description="'deep' or 'quick'")
    use_internal_kb: bool = Field(default=True, description="Search internal KB")
    domains: list[str] = Field(default=[], description="Topic domains to focus on")


class IngestRequest(BaseModel):
    file_path: str = Field(..., description="Path to document to ingest")
    metadata: dict = Field(default={}, description="Additional metadata")


# ── Response ──────────────────────────────────────────────

class QualityScores(BaseModel):
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    llm_judge_score: float
    overall: str  # "PASS" or "FAIL"


class ResearchMetadata(BaseModel):
    total_tokens: int
    cost_usd: float
    latency_seconds: float
    langsmith_trace_url: Optional[str] = None


class ResearchResponse(BaseModel):
    report: str
    citations: list[dict]
    quality_scores: QualityScores
    metadata: ResearchMetadata


class EvaluationResponse(BaseModel):
    average_faithfulness: float
    average_relevancy: float
    average_context_precision: float
    average_context_recall: float
    total_requests: int
    pass_rate: float
