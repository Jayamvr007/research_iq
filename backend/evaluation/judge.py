"""
ResearchIQ — LLM-as-a-Judge

Uses GPT-4o to grade the generated report on a structured rubric.
This catches issues that RAGAS metrics might miss:
  - Logical coherence
  - Completeness of coverage
  - Citation accuracy
  - Professional writing quality
"""

import logging
import json
from langchain_core.prompts import ChatPromptTemplate
from core.config import settings

logger = logging.getLogger(__name__)


JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert research quality evaluator. Your job is to grade
research reports on a scale of 0-10 on the following criteria:

RUBRIC:
1. Factual Accuracy (0-10): Is every claim supported by the provided context? No hallucinations?
2. Completeness (0-10): Does the report cover all major aspects of the query?
3. Coherence (0-10): Is the report logically structured and easy to follow?
4. Citation Quality (0-10): Are claims properly attributed to sources?
5. Depth of Analysis (0-10): Does it go beyond surface-level information?

Output ONLY valid JSON in this exact format:
{{
  "scores": {{
    "factual_accuracy": <0-10>,
    "completeness": <0-10>,
    "coherence": <0-10>,
    "citation_quality": <0-10>,
    "depth_of_analysis": <0-10>
  }},
  "overall_score": <average of above, 0-10>,
  "feedback": "<2-3 sentences of specific improvement suggestions>",
  "verdict": "<PASS or FAIL based on overall_score >= 7.0>"
}}"""),
    ("human", """RESEARCH QUERY:
{query}

RETRIEVED CONTEXT (what the report should be based on):
{context}

GENERATED REPORT TO EVALUATE:
{report}

Evaluate the report strictly based on the context provided. Grade it now:"""),
])


class LLMJudge:
    def __init__(self):
        from langchain_openai import ChatOpenAI
        self.llm = ChatOpenAI(
            model="llama-3.1-8b-instant",
            openai_api_key=settings.XAI_API_KEY,
            openai_api_base="https://api.groq.com/openai/v1",
            temperature=0.0,
            max_tokens=512,
        )
        self.chain = JUDGE_PROMPT | self.llm

    async def evaluate(
        self,
        query: str,
        report: str,
        contexts: list[str],
    ) -> dict:
        """
        Grade the report and return scores + feedback.

        Returns:
            {
                "score": float,            # 0-10
                "feedback": str,
                "verdict": "PASS" | "FAIL",
                "detailed_scores": dict
            }
        """
        context_str = "\n\n---\n\n".join(contexts[:5])  # Use top 5 contexts

        logger.info("⚖️  LLM Judge evaluating report...")

        try:
            response = await self.chain.ainvoke({
                "query": query,
                "context": context_str,
                "report": report[:4000],    # Truncate very long reports for cost
            })

            content = response.content
            if isinstance(content, list):
                raw_text = "".join(part["text"] if isinstance(part, dict) and "text" in part else str(part) for part in content).strip()
            else:
                raw_text = str(content).strip()
            
            result = json.loads(raw_text)
            logger.info(f"Judge verdict: {result['verdict']} (score: {result['overall_score']})")
            return {
                "score": result["overall_score"],
                "feedback": result["feedback"],
                "verdict": result["verdict"],
                "detailed_scores": result["scores"],
            }
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"Judge response parsing failed: {e}")
            return {
                "score": 5.0,
                "feedback": "Evaluation parsing failed",
                "verdict": "FAIL",
                "detailed_scores": {},
            }
        except Exception as e:
            logger.error(f"Judge API call failed: {e}")
            return {
                "score": 5.0,
                "feedback": f"Evaluation failed due to API error: {e}",
                "verdict": "FAIL",
                "detailed_scores": {},
            }
