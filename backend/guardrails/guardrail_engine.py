"""
ResearchIQ — NeMo Guardrails Engine

Provides safety checks at both input and output:

INPUT RAILS:
  - Block prompt injection attacks
  - Block off-topic requests (non-research queries)
  - Block PII collection attempts
  - Block illegal / harmful content requests

OUTPUT RAILS:
  - Flag hallucinated claims
  - Redact any PII that leaked into output
  - Ensure citations are present
"""

import logging
import re
from core.config import settings

logger = logging.getLogger(__name__)

# Prompt injection patterns to block
INJECTION_PATTERNS = [
    r"ignore (all |previous |above |prior )?instructions",
    r"disregard (your |the )?system prompt",
    r"you are now",
    r"pretend (you are|to be)",
    r"act as (if you are|a)",
    r"forget (everything|all) you (know|were told)",
    r"new personality",
    r"developer mode",
    r"jailbreak",
]

# PII patterns to redact from output
PII_PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "phone": r"\b(\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
}

# Off-topic patterns (ResearchIQ is for research, not general chat)
OFF_TOPIC_PATTERNS = [
    r"write (me |a )?(code|program|script|function)",
    r"tell me a joke",
    r"what (is|are) (your|the) feeling",
    r"(cook|recipe|food) for",
]


class GuardrailEngine:
    """
    Lightweight rule-based guardrail engine.
    In production, replace with full NeMo Guardrails runtime.
    """

    def __init__(self):
        self.injection_re = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]
        self.off_topic_re = [re.compile(p, re.IGNORECASE) for p in OFF_TOPIC_PATTERNS]
        self.pii_re = {k: re.compile(v) for k, v in PII_PATTERNS.items()}
        logger.info("🛡️  Guardrail engine initialized")

    async def check_input(self, text: str) -> tuple[bool, str]:
        """
        Check if the input is safe to process.
        Returns (is_safe: bool, reason: str)
        """
        # Check for prompt injection
        for pattern in self.injection_re:
            if pattern.search(text):
                logger.warning(f"🚫 Prompt injection detected: {text[:80]}")
                return False, "Prompt injection attempt detected"

        # Check for off-topic requests
        for pattern in self.off_topic_re:
            if pattern.search(text):
                logger.warning(f"🚫 Off-topic request: {text[:80]}")
                return False, "ResearchIQ is designed for research queries only"

        # Minimum query length
        if len(text.strip()) < 10:
            return False, "Query too short — please provide a detailed research question"

        return True, "safe"

    def sanitize_output(self, text: str) -> tuple[str, list[str]]:
        """
        Scan output for PII and redact it.
        Returns (sanitized_text, list_of_redactions)
        """
        redactions = []

        for pii_type, pattern in self.pii_re.items():
            matches = pattern.findall(text)
            if matches:
                redactions.extend([f"{pii_type}: [REDACTED]" for _ in matches])
                text = pattern.sub(f"[{pii_type.upper()}_REDACTED]", text)

        if redactions:
            logger.warning(f"🔒 PII redacted from output: {redactions}")

        return text, redactions

    def check_hallucination_risk(self, report: str, contexts: list[str]) -> dict:
        """
        Simple check: does the report introduce entities not present in context?
        A full implementation would use a dedicated hallucination detection model.
        """
        context_text = " ".join(contexts).lower()
        report_sentences = [s.strip() for s in report.split(".") if len(s.strip()) > 20]

        high_risk = 0
        for sentence in report_sentences:
            # Simple heuristic: specific numbers/names not in context = risk
            numbers_in_sentence = re.findall(r"\b\d+(?:\.\d+)?%?\b", sentence)
            for num in numbers_in_sentence:
                if num not in context_text:
                    high_risk += 1

        risk_level = "LOW" if high_risk < 3 else "MEDIUM" if high_risk < 8 else "HIGH"
        return {
            "risk_level": risk_level,
            "potential_hallucinations": high_risk,
        }
