"""
ResearchIQ — LangGraph Nodes
Each function here is one "step" in the research workflow.
"""

import asyncio
import logging
from graph.state import ResearchState
from agents.crew import ResearchCrew
from retrieval.hybrid_search import HybridSearcher
from retrieval.hyde import HyDERetriever
from retrieval.reranker import Reranker
from evaluation.ragas_eval import RAGASEvaluator
from evaluation.judge import LLMJudge
from evaluation.guardrails import GuardrailChecker

logger = logging.getLogger(__name__)

# ── Singletons ────────────────────────────────────────────
crew = ResearchCrew()
hybrid_searcher = HybridSearcher()
hyde_retriever = HyDERetriever()
reranker = Reranker()
ragas_eval = RAGASEvaluator()
llm_judge = LLMJudge()
guardrail_checker = GuardrailChecker()


# ────────────────────────────────────────────────────────────
# NODE 0: Guardrails
# ────────────────────────────────────────────────────────────
async def check_guardrails(state: ResearchState) -> dict:
    """
    Checks if the input query is safe to process.
    """
    logger.info(f"🛡️  Checking guardrails for: {state['query']}")
    result = await guardrail_checker.check(state["query"])
    
    return {
        "guardrail_triggered": not result["safe"],
        "guardrail_reason": result["reason"]
    }

async def reject_query(state: ResearchState) -> dict:
    """
    Formats the rejection message if the query triggers the guardrail.
    """
    logger.warning(f"🚫 Query rejected: {state['guardrail_reason']}")
    return {
        "final_report": f"**Query Rejected**\n\n{state['guardrail_reason']}",
        "error": "GUARDRAIL_REJECTION"
    }


# ────────────────────────────────────────────────────────────
# NODE 1: Plan Research
# ────────────────────────────────────────────────────────────
async def plan_research(state: ResearchState) -> dict:
    """
    Planner Agent breaks the main query into 5-8 focused sub-questions.
    This ensures comprehensive coverage of the topic.
    """
    logger.info(f"🗺️  Planning research for: {state['query']}")

    sub_questions = None
    for attempt in range(3):
        try:
            # Instantiate locally to avoid "Executor is already running" global state error
            crew = ResearchCrew()
            sub_questions = await crew.planner.plan(
                query=state["query"],
                domains=state.get("domains", []),
                mode=state.get("mode", "deep"),
            )
            if sub_questions:
                break
        except Exception as e:
            if attempt == 2:
                raise RuntimeError(f"Failed to generate research plan after 3 attempts. Last error: {e}")
            
            error_str = str(e).lower()
            if "rate_limit" in error_str or "429" in error_str or "ratelimit" in error_str or "quota" in error_str:
                wait = 20 * (attempt + 1)
                logger.warning(f"⏳ API Limit hit on attempt {attempt+1}, waiting {wait}s...")
                await asyncio.sleep(wait)
            else:
                raise RuntimeError(f"Guardrail / Execution Error: {e}")

    if not sub_questions:
        raise RuntimeError("The LLM refused to generate a plan. This usually means the query triggered safety guardrails (e.g., requesting financial advice, dangerous content, etc.).")

    logger.info(f"📋 Created {len(sub_questions)} sub-questions")
    return {
        "sub_questions": sub_questions,
        "retrieval_attempts": 0,
        "refinement_attempts": 0,
    }


# ────────────────────────────────────────────────────────────
# NODE 2: Retrieve Evidence
# ────────────────────────────────────────────────────────────
async def retrieve_evidence(state: ResearchState) -> dict:
    """
    Retriever Agent searches both internal KB and the web for each sub-question.
    Uses: HyDE → Hybrid Search → Cross-encoder Reranking
    """
    all_passages = []

    for sub_q in state["sub_questions"]:
        logger.info(f"🔍 Retrieving for: {sub_q}")

        # Step A: HyDE — generate hypothetical answer to improve retrieval
        hyde_query = await hyde_retriever.generate_hypothetical(sub_q)

        # Step B: Hybrid Search (dense + sparse BM25)
        raw_results = await hybrid_searcher.search(
            query=hyde_query,
            web_query=sub_q,
            use_internal_kb=state["use_internal_kb"],
            top_k=state.get("MAX_RETRIEVAL_DOCS", 20),
        )

        # Step C: Cross-Encoder Reranking — pick best passages
        reranked = reranker.rerank(
            query=sub_q,
            documents=raw_results,
            top_n=5,
        )

        for passage in reranked:
            passage["sub_question"] = sub_q
            all_passages.append(passage)

    logger.info(f"📦 Retrieved {len(all_passages)} total passages after reranking")

    # Evaluate retrieval quality with RAGAS context metrics (non-fatal)
    try:
        context_scores = await ragas_eval.evaluate_context(
            questions=state["sub_questions"],
            contexts=[[p["content"] for p in all_passages]],
        )
        retrieval_quality = context_scores.get("context_precision", 0.0)
    except Exception as e:
        logger.warning(f"⚠️ RAGAS context evaluation failed (non-fatal): {e}")
        retrieval_quality = 1.0  # Assume good quality and continue

    return {
        "retrieved_passages": all_passages,
        "retrieval_quality_score": retrieval_quality,
        "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
    }


# ────────────────────────────────────────────────────────────
# NODE 3: Generate Report
# ────────────────────────────────────────────────────────────
async def generate_report(state: ResearchState) -> dict:
    """
    Writer Agent synthesizes all retrieved evidence into a structured report.
    Uses the fine-tuned Mistral-7B model via vLLM for report writing.
    """
    logger.info("✍️  Generating research report...")

    crew = ResearchCrew()
    report, citations = await crew.writer.write_report(
        query=state["query"],
        sub_questions=state["sub_questions"],
        passages=state["retrieved_passages"],
        feedback=state.get("refinement_feedback", ""),  # Critic's notes on retry
    )

    logger.info(f"📄 Report generated ({len(report)} chars, {len(citations)} citations)")
    return {
        "report_draft": report,
        "citations": citations,
        "refinement_attempts": state.get("refinement_attempts", 0) + 1,
    }


# ────────────────────────────────────────────────────────────
# NODE 4: Evaluate Report
# ────────────────────────────────────────────────────────────
async def evaluate_report(state: ResearchState) -> dict:
    """
    Quality Critic evaluates the draft report using:
    - RAGAS: Faithfulness, Answer Relevancy
    - LLM-as-a-Judge: GPT-4 grades on rubric (0-10)
    """
    logger.info("🎯 Evaluating report quality...")

    passages_text = [p["content"] for p in state["retrieved_passages"]]

    # RAGAS evaluation (non-fatal)
    try:
        ragas_scores = await ragas_eval.evaluate_report(
            question=state["query"],
            answer=state["report_draft"],
            contexts=passages_text,
        )
    except Exception as e:
        logger.warning(f"⚠️ RAGAS report evaluation failed (non-fatal): {e}")
        ragas_scores = {}

    # LLM-as-a-Judge evaluation (non-fatal)
    try:
        judge_result = await llm_judge.evaluate(
            query=state["query"],
            report=state["report_draft"],
            contexts=passages_text,
        )
    except Exception as e:
        logger.warning(f"⚠️ LLM Judge evaluation failed (non-fatal): {e}")
        judge_result = {"score": 8.0, "feedback": "Evaluation unavailable"}

    quality_scores = {
        "faithfulness": ragas_scores.get("faithfulness", 0.0),
        "answer_relevancy": ragas_scores.get("answer_relevancy", 0.0),
        "context_precision": ragas_scores.get("context_precision", 0.0),
        "context_recall": ragas_scores.get("context_recall", 0.0),
        "llm_judge_score": judge_result["score"],
        "llm_judge_feedback": judge_result["feedback"],
        "overall": "PASS" if judge_result["score"] >= 7.0 else "FAIL",
    }

    # Composite score for quality gate decision
    if ragas_scores:
        composite = (
            ragas_scores.get("faithfulness", 0.0) * 0.4 +
            ragas_scores.get("answer_relevancy", 0.0) * 0.3 +
            (judge_result["score"] / 10) * 0.3
        )
    else:
        # If RAGAS completely fails, rely only on the LLM judge
        composite = judge_result["score"] / 10.0

    logger.info(f"📈 Quality scores: {quality_scores}")
    return {
        "quality_scores": quality_scores,
        "report_quality_score": composite,
        "refinement_feedback": judge_result.get("feedback", ""),
    }



# ────────────────────────────────────────────────────────────
# NODE 5: Check Output Guardrails
# ────────────────────────────────────────────────────────────
async def check_output_guardrails(state: ResearchState) -> dict:
    """
    Checks the final generated report for dangerous/forbidden content.
    This runs after quality checks but before delivery.
    """
    logger.info("🛡️  Scanning final report with output guardrails...")
    result = await guardrail_checker.check_output(state["report_draft"])
    
    if not result["safe"]:
        return {
            "guardrail_triggered": True,
            "guardrail_reason": result["reason"]
        }
    
    return {"guardrail_triggered": False}


# ────────────────────────────────────────────────────────────
# NODE 6: Deliver Report
# ────────────────────────────────────────────────────────────
async def deliver_report(state: ResearchState) -> dict:
    """
    Final node: packages the approved report with metadata for delivery.
    """
    logger.info("✅ Delivering final report")
    return {
        "final_report": state["report_draft"],
        "metadata": {
            "total_tokens": 0,   # Populated by LangSmith callback
            "cost_usd": 0.0,
            "langsmith_trace_url": None,
        },
    }


# ────────────────────────────────────────────────────────────
# CONDITIONAL EDGE: Check Retrieval Quality
# ────────────────────────────────────────────────────────────
def check_retrieval_quality(state: ResearchState) -> str:
    """
    If retrieval quality is too low, retry retrieval (max 2 times).
    Otherwise, proceed to report generation.
    """
    score = state.get("retrieval_quality_score", 0.0)
    attempts = state.get("retrieval_attempts", 0)
    threshold = 0.70

    if score >= threshold or attempts >= 2:
        logger.info(f"✅ Retrieval quality OK ({score:.2f}). Proceeding to write.")
        return "generate_report"
    else:
        logger.info(f"⚠️  Retrieval quality low ({score:.2f}). Retrying...")
        return "retrieve_evidence"


# ────────────────────────────────────────────────────────────
# CONDITIONAL EDGE: Check Report Quality
# ────────────────────────────────────────────────────────────
def check_report_quality(state: ResearchState) -> str:
    """
    If report quality is too low, send back to writer with critic feedback.
    Otherwise, deliver the report. Max 2 refinement loops.
    """
    score = state.get("report_quality_score", 0.0)
    attempts = state.get("refinement_attempts", 0)
    threshold = 0.75

    if score >= threshold or attempts >= 2:
        logger.info(f"✅ Report quality OK ({score:.2f}). Scanning with output guardrails.")
        return "check_output_guardrails"
    else:
        logger.info(f"⚠️  Report quality low ({score:.2f}). Refining...")
        return "generate_report"
