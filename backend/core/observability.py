"""
ResearchIQ — LangSmith Observability Setup
"""

import os
from core.config import settings


def setup_langsmith():
    """Configure LangSmith tracing environment variables."""
    if settings.LANGCHAIN_API_KEY:
        os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
        os.environ["LANGCHAIN_TRACING_V2"] = str(settings.LANGCHAIN_TRACING_V2).lower()
        os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
