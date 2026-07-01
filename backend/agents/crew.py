"""
ResearchIQ — CrewAI Agents Definition

4 specialist agents that collaborate through LangGraph:
  1. Planner    — breaks query into sub-questions
  2. Retriever  — handled by retrieval pipeline (not a CrewAI agent)
  3. Writer     — synthesizes evidence into a report
  4. Critic     — handled by evaluation pipeline
"""

import logging
from crewai import Agent, Task, Crew, LLM
from core.config import settings

logger = logging.getLogger(__name__)


class PlannerAgent:
    """Research Planner — creates a research plan from the user query."""

    def __init__(self):
        self.llm = LLM(
            model="groq/llama-3.1-8b-instant",
            api_key=settings.XAI_API_KEY,
            max_tokens=512,
        )
        self.agent = Agent(
            role="Senior Research Strategist",
            goal=(
                "Break down complex research queries into 3 specific, "
                "focused sub-questions that together will give comprehensive coverage."
            ),
            backstory=(
                "You are a seasoned researcher with 20 years of experience in "
                "structuring complex research projects. You excel at identifying "
                "all the angles that need to be investigated for thorough analysis."
            ),
            llm=self.llm,
            verbose=True,
        )

    async def plan(self, query: str, domains: list, mode: str) -> list[str]:
        """Generate sub-questions for the research query."""
        n_questions = 3  # Reduced to 3 to optimize token limits

        task = Task(
            description=f"""Given this research query: "{query}"

Domains to focus on: {', '.join(domains) if domains else 'all relevant domains'}

Create exactly {n_questions} specific sub-questions that together will provide
comprehensive coverage of this topic. Each question should:
1. Be specific and answerable from research documents
2. Cover a different aspect of the main query
3. Be ordered from foundational to advanced

Return ONLY a numbered list of questions, nothing else.""",
            expected_output=f"A numbered list of exactly {n_questions} specific research sub-questions",
            agent=self.agent,
        )

        crew = Crew(agents=[self.agent], tasks=[task], verbose=False)
        result = await crew.kickoff_async()

        # Parse numbered list into Python list
        lines = str(result).strip().split("\n")
        questions = []
        for line in lines:
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith("-")):
                cleaned = line.lstrip("0123456789.-) ").strip()
                if cleaned:
                    questions.append(cleaned)

        logger.info(f"📋 Planner created {len(questions)} sub-questions")
        return questions[:n_questions]


class WriterAgent:
    """Report Writer — synthesizes retrieved evidence into a structured report."""

    def __init__(self):
        self.llm = LLM(
            model="groq/llama-3.1-8b-instant",
            api_key=settings.XAI_API_KEY,
            max_tokens=1500,
        )
        self.agent = Agent(
            role="Senior Research Analyst & Technical Writer",
            goal=(
                "Write comprehensive, well-structured research reports that synthesize "
                "multiple sources into clear insights with proper citations."
            ),
            backstory=(
                "You are an expert research analyst who has written hundreds of "
                "enterprise research reports. You write with precision, cite sources "
                "meticulously, and present complex information clearly."
            ),
            llm=self.llm,
            verbose=True,
        )

    async def write_report(
        self,
        query: str,
        sub_questions: list[str],
        passages: list[dict],
        feedback: str = "",
    ) -> tuple[str, list[dict]]:
        """Generate the full research report from retrieved passages."""

        # Format context — limit to top 5 passages, 300 chars each for strict token optimization
        context_str = ""
        citations = []
        for i, p in enumerate(passages[:5]):
            source = p.get("source", "unknown")
            url = p.get("metadata", {}).get("url", "")
            snippet = p["content"][:300]
            context_str += f"\n[Source {i+1}] {source}\n{snippet}\n"
            citations.append({
                "id": i + 1,
                "source": source,
                "url": url,
                "excerpt": p["content"][:200],
            })

        refinement_note = f"\n\nIMPROVEMENT FEEDBACK from previous draft:\n{feedback}" if feedback else ""

        task = Task(
            description=f"""Write a research report answering: "{query}"

Questions covered:
{chr(10).join(f'- {q}' for q in sub_questions[:4])}

Research context:
{context_str}
{refinement_note}

REQUIREMENTS:
1. Structure: Executive Summary → Key Findings → Analysis → Conclusion
2. Length: 400-600 words
3. Cite sources using [Source N] notation inline
4. Be factual — only state what is supported by the context
5. Use markdown formatting with headers (##, ###)
6. End with a "References" section""",
            expected_output="A complete, well-structured research report in markdown format with inline citations",
            agent=self.agent,
        )

        crew = Crew(agents=[self.agent], tasks=[task], verbose=False)
        report = str(await crew.kickoff_async())

        logger.info(f"✍️  Report written ({len(report)} chars)")
        return report, citations


class ResearchCrew:
    """Container for all CrewAI agents."""

    def __init__(self):
        logger.info("Initializing CrewAI agents (Ollama backend)...")
        self.planner = PlannerAgent()
        self.writer = WriterAgent()
        logger.info("✅ CrewAI agents ready")
