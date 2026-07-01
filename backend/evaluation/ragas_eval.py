"""
ResearchIQ — RAGAS Evaluation Pipeline

Evaluates RAG quality using metrics compatible with Groq's API
(which does not support n > 1 completions, ruling out answer_relevancy):
  1. Faithfulness      — Is the answer grounded in the context? (hallucination detector)
  2. Context Precision — Are the retrieved chunks relevant to the question?
"""

import logging
import asyncio
from ragas import evaluate
from ragas.metrics import faithfulness, context_precision
from datasets import Dataset
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from core.config import settings

logger = logging.getLogger(__name__)


class RAGASEvaluator:
    def __init__(self):
        from langchain_openai import ChatOpenAI
        # Groq llama-3.1-8b-instant: 131,072 TPM — no rate limit issues
        self.llm = ChatOpenAI(
            model="llama-3.1-8b-instant",
            openai_api_key=settings.XAI_API_KEY,
            openai_api_base="https://api.groq.com/openai/v1",
            max_tokens=512,
        )
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=settings.GEMINI_API_KEY,
        )
        # answer_relevancy uses n>1 — Groq does not support n>1, so excluded
        self.metrics = [faithfulness, context_precision]

    async def evaluate_report(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        ground_truth: str = None,
    ) -> dict:
        """
        Evaluate faithfulness and context precision for a generated report.

        Returns:
            Dict with scores for each metric (0.0–1.0)
        """
        logger.info("📊 Running RAGAS evaluation...")

        # Limit contexts to avoid exceeding token limits
        truncated_contexts = [c[:500] for c in contexts[:5]]

        data = {
            "user_input": [question],
            "response": [answer[:1000]],  # Truncate answer for eval
            "retrieved_contexts": [truncated_contexts],
            "reference": [ground_truth if ground_truth else question],
        }

        dataset = Dataset.from_dict(data)

        result = await asyncio.to_thread(
            evaluate,
            dataset=dataset,
            metrics=self.metrics,
            llm=self.llm,
            embeddings=self.embeddings,
        )

        scores = {
            "faithfulness": round(float(result.get("faithfulness", 0)), 4),
            "answer_relevancy": 0.0,   # Not evaluated — Groq does not support n>1
            "context_precision": round(float(result.get("context_precision", 0)), 4),
            "context_recall": 0.0,     # Not evaluated (needs ground truth)
        }

        logger.info(f"RAGAS scores: {scores}")
        return scores

    async def evaluate_context(
        self,
        questions: list[str],
        contexts: list[list[str]],
    ) -> dict:
        """
        Evaluate only context quality (no answer needed).
        Used after retrieval to decide if we need to retry.
        """
        q = questions[0] if questions else ""
        c = [ctx[:500] for ctx in (contexts[0] if contexts else [])[:5]]

        data = {
            "user_input": [q],
            "response": [""],
            "retrieved_contexts": [c],
            "reference": [q],
        }

        dataset = Dataset.from_dict(data)
        result = await asyncio.to_thread(
            evaluate,
            dataset=dataset,
            metrics=[context_precision],
            llm=self.llm,
            embeddings=self.embeddings,
        )

        return {"context_precision": round(float(result.get("context_precision", 0)), 4)}
