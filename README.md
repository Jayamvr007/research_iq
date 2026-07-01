# 🧠 ResearchIQ
### Enterprise Multi-Agent Research Intelligence Platform

> Ask any research question → Get a fully cited, AI-evaluated research report in minutes.

---

## Architecture

```
User Query → NeMo Guardrails → LangGraph Orchestrator
                                    ↓
                    ┌───────────────────────────────┐
                    │  CrewAI Planner Agent          │
                    │  (breaks query into 5-8 sub-Qs)│
                    └───────────────┬───────────────┘
                                    ↓
                    ┌───────────────────────────────┐
                    │  Hybrid Retrieval Pipeline     │
                    │  HyDE → Qdrant (Dense+Sparse)  │
                    │  → Cross-Encoder Reranking     │
                    └───────────────┬───────────────┘
                                    ↓
                    ┌───────────────────────────────┐
                    │  CrewAI Writer Agent           │
                    │  (synthesizes report w/ cites) │
                    └───────────────┬───────────────┘
                                    ↓
                    ┌───────────────────────────────┐
                    │  Evaluation Pipeline           │
                    │  RAGAS + LLM-as-a-Judge        │
                    │  (quality gate — retry if low) │
                    └───────────────┬───────────────┘
                                    ↓
                    ┌───────────────────────────────┐
                    │  Output Guardrails (NeMo)      │
                    │  PII redaction + safety scan   │
                    └───────────────┬───────────────┘
                                    ↓
                    Final Report + Quality Scores + Trace URL
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI + SSE streaming |
| Agent Orchestration | LangGraph (stateful, cyclical) |
| Multi-Agent Framework | CrewAI |
| Vector DB | Qdrant (dense + sparse hybrid) |
| Embedding | BAAI/bge-m3 (local, free) |
| Reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Query Enhancement | HyDE (Hypothetical Document Embeddings) |
| Web Search | Tavily API |
| Evaluation | RAGAS + LLM-as-a-Judge (GPT-4o) |
| Guardrails | NeMo Guardrails |
| Observability | LangSmith |
| Fine-tuning | PEFT/QLoRA (Mistral-7B) |
| Serving | vLLM |

---

## Quick Start

### Prerequisites
- Python 3.11+
- Docker (for Qdrant)
- Node.js 18+ (for frontend)

### 1. Clone and Setup

```bash
git clone <repo>
cd researchiq

# Copy environment file
cp .env.example .env
# Edit .env and add your API keys
```

### 2. Start Qdrant (Vector Database)

```bash
docker run -p 6333:6333 -p 6334:6334 \
  -v $(pwd)/qdrant_storage:/qdrant/storage \
  qdrant/qdrant:v1.11.0
```

### 3. Install Backend Dependencies

```bash
cd backend
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Run Quick Start Test

```bash
# From project root
python scripts/quickstart.py
```

### 5. Start Backend

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8080 --reload
```

API docs: http://localhost:8080/docs

### 6. Ingest Your Documents

```bash
cd backend
python -c "
from retrieval.ingestion import DocumentIngester
ingester = DocumentIngester()
ingester.ingest('path/to/your/document.pdf', metadata={'source': 'my_doc'})
"
```

### 7. Test the API

```bash
curl -X POST http://localhost:8080/api/research \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the main competitors to NVIDIA in the AI chip market?",
    "mode": "deep",
    "use_internal_kb": true
  }'
```

### Or use Docker Compose (everything at once)

```bash
cp .env.example .env
# Fill in .env with your API keys
docker-compose up --build
```

---

## Project Structure

```
researchiq/
├── backend/
│   ├── main.py              ← FastAPI entry point
│   ├── core/                ← Config, observability
│   ├── api/                 ← Routes and schemas
│   ├── graph/               ← LangGraph state machine
│   ├── agents/              ← CrewAI agents
│   ├── retrieval/           ← Ingestion, hybrid search, reranker, HyDE
│   ├── evaluation/          ← RAGAS + LLM-as-a-Judge
│   └── guardrails/          ← NeMo guardrails engine
├── frontend/                ← Next.js UI
├── data/                    ← Documents and fine-tuning data
├── scripts/                 ← Quickstart and utility scripts
└── docker-compose.yml
```

---

## Quality Metrics (Returned with Every Report)

| Metric | Description | Target |
|---|---|---|
| Faithfulness | Is every claim grounded in retrieved context? | > 0.85 |
| Answer Relevancy | Does the report answer the question? | > 0.80 |
| Context Precision | Are retrieved chunks actually relevant? | > 0.75 |
| Context Recall | Was all relevant info retrieved? | > 0.70 |
| LLM Judge Score | GPT-4o grades on 5-criteria rubric (0-10) | > 7.0 |

---

## Built With (All from the Enterprise GenAI JD)

✅ RAG + Hybrid Search + Cross-Encoder Reranking  
✅ HyDE (Hypothetical Document Embeddings)  
✅ LangGraph (Stateful Multi-Step Workflow)  
✅ CrewAI (Multi-Agent Collaboration)  
✅ RAGAS (Faithfulness, Relevancy, Precision, Recall)  
✅ LLM-as-a-Judge  
✅ NeMo Guardrails (Input + Output Safety)  
✅ LangSmith (Full Observability & Tracing)  
✅ Qdrant (Vector DB with Metadata Filtering)  
✅ bge-m3 (Dense + Sparse Embeddings)  
✅ QLoRA Fine-tuning (Mistral-7B) — Phase 4  
✅ vLLM Serving — Phase 4  
