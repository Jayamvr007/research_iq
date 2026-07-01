"""
ResearchIQ — HyDE (Hypothetical Document Embeddings)

Instead of embedding the raw user query, HyDE asks the LLM to generate
a hypothetical perfect answer, then embeds THAT for retrieval.

Why? The hypothetical answer lives in "document space" semantically,
so it finds more relevant passages than the short query alone would.

Example:
  Query: "What are AI chip alternatives to NVIDIA?"
  HyDE generates: "Companies producing AI chips as alternatives to NVIDIA
                   include AMD (MI300X), Intel (Gaudi 3), Google (TPU v5),
                   Cerebras, Groq, and SambaNova..."
  This hypothetical answer is then embedded and used for vector search.
"""

import logging
from langchain_core.prompts import ChatPromptTemplate
from core.config import settings

logger = logging.getLogger(__name__)


HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a research expert. Given a question, write a concise,
factual hypothetical passage (3-5 sentences) that would perfectly answer it.
Write as if this passage exists in a research document. Be specific and technical."""),
    ("human", "Question: {question}\n\nHypothetical answer passage:"),
])


class HyDERetriever:
    def __init__(self):
        from langchain_openai import ChatOpenAI
        self.llm = ChatOpenAI(
            model="llama-3.1-8b-instant",
            openai_api_key=settings.XAI_API_KEY,
            openai_api_base="https://api.groq.com/openai/v1",
            temperature=0.1,
            max_tokens=150,  # HyDE only needs a short hypothetical passage
        )
        self.chain = HYDE_PROMPT | self.llm

    async def generate_hypothetical(self, question: str) -> str:
        """
        Generate a hypothetical document that would answer the question.
        Returns the hypothetical text to be used as the search query.
        """
        logger.info(f"🔮 HyDE: Generating hypothetical for: {question[:60]}...")

        response = await self.chain.ainvoke({"question": question})
        content = response.content
        if isinstance(content, list):
            hypothetical = "".join(part["text"] if isinstance(part, dict) and "text" in part else str(part) for part in content).strip()
        else:
            hypothetical = str(content).strip()

        logger.debug(f"HyDE output: {hypothetical[:100]}...")
        return hypothetical
