"""
ResearchIQ — Configuration (reads from .env)
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LLM
    OPENAI_API_KEY: str | None = None
    GEMINI_API_KEY: str | None = None
    XAI_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str = ""

    # Search
    TAVILY_API_KEY: str = ""

    # LangSmith
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_TRACING_V2: bool = True
    LANGCHAIN_PROJECT: str = "researchiq"

    # Qdrant
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION: str = "researchiq_kb"

    # Embedding
    EMBEDDING_MODEL: str = "BAAI/bge-m3"

    # Fine-tuned model
    FINETUNED_MODEL_PATH: str = "./models/mistral-7b-finetuned"
    VLLM_HOST: str = "http://localhost:8000"

    # App
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    MAX_RETRIEVAL_DOCS: int = 50
    RERANK_TOP_N: int = 5
    RAG_QUALITY_THRESHOLD: float = 0.70
    REPORT_QUALITY_THRESHOLD: float = 0.75

    class Config:
        import os
        env_file = os.path.join(os.path.dirname(__file__), "..", ".env")
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
