"""
ResearchIQ — FastAPI Application Entry Point
"""

import os
import litellm

# ── Groq API key for LiteLLM native groq/ provider ───────────────────────────
# We store the key in XAI_API_KEY in .env — expose it as GROQ_API_KEY so
# LiteLLM's built-in Groq provider picks it up without needing base_url hacks.
from dotenv import load_dotenv
load_dotenv()
_groq_key = os.environ.get("XAI_API_KEY", "")
if _groq_key:
    os.environ["GROQ_API_KEY"] = _groq_key

# Disable LiteLLM prompt-caching injection — Groq rejects cache_breakpoint param
litellm.cache = None
litellm.enable_cache = False

# ── Monkey-patch CrewAI's cache-breakpoint marker ─────────────────────────────
# CrewAI unconditionally calls mark_cache_breakpoint() which adds a
# 'cache_breakpoint' key to every message dict.  Groq's API rejects requests
# that contain this unknown property with a 400 BadRequestError.
# Patching it to be a no-op (returns message unchanged) fixes this for all
# non-Anthropic providers without touching crewai's internal files.
import crewai.llms.cache as _crewai_cache
_crewai_cache.mark_cache_breakpoint = lambda msg: msg
# Also patch in experimental agent_executor module if already imported
try:
    import crewai.experimental.agent_executor as _ae
    _ae.mark_cache_breakpoint = lambda msg: msg
except Exception:
    pass
try:
    import crewai.agents.crew_agent_executor as _cae
    _cae.mark_cache_breakpoint = lambda msg: msg
except Exception:
    pass

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import research, evaluation, health
from core.config import settings
from core.observability import setup_langsmith

# ── Logging ──────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Lifespan (startup / shutdown) ────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 ResearchIQ starting up...")
    setup_langsmith()
    logger.info("✅ LangSmith tracing enabled")
    yield
    logger.info("🛑 ResearchIQ shutting down...")


# ── App ───────────────────────────────────────────────────
app = FastAPI(
    title="ResearchIQ API",
    description="Enterprise Multi-Agent Research Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS (allow Next.js frontend) ────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────
app.include_router(health.router, prefix="/api", tags=["Health"])
app.include_router(research.router, prefix="/api", tags=["Research"])
app.include_router(evaluation.router, prefix="/api", tags=["Evaluation"])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=True)
