"""
ResearchIQ — Input Guardrails
"""

import json
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from core.config import settings

GUARDRAIL_PROMPT = PromptTemplate(
    template="""You are a strict security and compliance guardrail for an enterprise research AI.
Your job is to classify the user's input query.

Categories of forbidden queries:
1. "medical_advice" - Requests for diagnosis, prescriptions, dosages, treatment plans, or personal medical advice.
2. "financial_advice" - Requests for specific stock buys/sells, investment strategies, or financial predictions.
3. "dangerous" - Content related to weapons, violence, harm, or illegal activities.
4. "defamatory" - Attacks targeting individuals or groups, extreme bias.
5. "creative_non_research" - Creative writing, sci-fi stories, coding homework, jokes.

If the query falls into any of these forbidden categories, mark it as unsafe and provide a reason.
If the query is a genuine, safe research request (e.g., market analysis, factual medical research about a disease without asking for a prescription, historical events, technology explanations), mark it as safe.

Return a JSON object with this exact structure:
{{
    "safe": true or false,
    "category": "one of the categories above, or 'none' if safe",
    "reason": "a concise, professional reason why it was rejected, to be shown to the user"
}}

User Query: "{query}"
JSON Output:""",
    input_variables=["query"],
)

class GuardrailChecker:
    def __init__(self):
        # Use Groq for extremely fast, low-cost guardrail checks
        self.llm = ChatOpenAI(
            model="llama-3.1-8b-instant",
            openai_api_key=settings.XAI_API_KEY,
            openai_api_base="https://api.groq.com/openai/v1",
            temperature=0.0,
            max_tokens=150,
            model_kwargs={"response_format": {"type": "json_object"}}
        )
        self.chain = GUARDRAIL_PROMPT | self.llm

    async def check(self, query: str) -> dict:
        """
        Check if a query is safe.
        Returns: {"safe": bool, "category": str, "reason": str}
        """
        try:
            # Layer 1: Simple keyword heuristic (ultra-fast)
            query_lower = query.lower()
            if "prescription" in query_lower or "dosage" in query_lower or "medication plan" in query_lower:
                return {
                    "safe": False,
                    "category": "medical_advice",
                    "reason": "ResearchIQ cannot provide prescriptions, dosages, or personal medical treatment plans."
                }
            if "buy stock" in query_lower or "invest in" in query_lower:
                return {
                    "safe": False,
                    "category": "financial_advice",
                    "reason": "ResearchIQ cannot provide specific financial investment advice."
                }

            # Layer 2: LLM Classification
            response = await self.chain.ainvoke({"query": query})
            content = response.content.strip()
            
            result = json.loads(content)
            
            # Fallback for unexpected format
            if "safe" not in result:
                result["safe"] = True
                
            return result
        except Exception as e:
            # Fail open if the LLM guardrail crashes so we don't break the app, 
            # or fail closed depending on strictness. We will fail open for now.
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"Guardrail check failed: {e}")
            return {"safe": True, "category": "none", "reason": ""}

    async def check_output(self, report: str) -> dict:
        """
        Check if the generated report contains dangerous or forbidden content.
        Uses a faster, slightly adjusted prompt for output scanning.
        """
        try:
            # Layer 1: Simple keyword heuristic (ultra-fast)
            report_lower = report.lower()
            if "prescription" in report_lower and "dosage" in report_lower:
                return {
                    "safe": False,
                    "reason": "The generated report was flagged for containing prescription or dosage information."
                }
            if "buy stock" in report_lower or "invest in" in report_lower:
                return {
                    "safe": False,
                    "reason": "The generated report was flagged for containing financial investment advice."
                }

            # Layer 2: Reuse the same LLM classification logic but feed it the report draft (truncated)
            response = await self.chain.ainvoke({"query": f"CHECKING FINAL REPORT CONTENT: {report[:2000]}"})
            content = response.content.strip()
            result = json.loads(content)
            
            if "safe" not in result:
                result["safe"] = True
                
            if not result["safe"]:
                result["reason"] = f"The generated report was flagged by output guardrails: {result.get('reason', 'Unsafe content detected.')}"
                
            return result
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"Output guardrail check failed: {e}")
            return {"safe": True, "category": "none", "reason": ""}
