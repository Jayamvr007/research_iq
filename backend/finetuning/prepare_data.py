"""
ResearchIQ — Synthetic Dataset Generation for Fine-Tuning

This script uses GPT-4o to generate high-quality examples of 
research reports. It generates a `train.jsonl` file with instruction/response pairs.
"""

import json
import logging
import asyncio
from pathlib import Path
from openai import AsyncOpenAI
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

# Topics to generate synthetic research for
TOPICS = [
    "Competitive analysis of open-source vs closed-source LLMs in 2025",
    "Impact of quantum computing on modern cryptography",
    "Adoption rates of Retrieval-Augmented Generation in Fortune 500 companies",
    "Comparison of vector database architectures: Qdrant vs Milvus vs Pinecone",
    "The role of specialized silicon (LPUs) in reducing LLM inference latency",
]

SYSTEM_PROMPT = """You are an expert enterprise research analyst.
Your task is to generate a high-quality, structured research report based on a given topic.

The report MUST include:
1. Executive Summary
2. Key Findings
3. Detailed Analysis
4. Conclusion

Use Markdown formatting. Include synthetic inline citations like [Source 1] and a References section at the end.
Limit the report to ~400 words for the fine-tuning dataset."""


async def generate_example(topic: str) -> dict:
    """Generate a single fine-tuning example."""
    logger.info(f"Generating synthetic report for: {topic}")
    
    instruction = f"Write a comprehensive research report on the following topic:\n{topic}"
    
    response = await client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ],
        temperature=0.7,
        max_tokens=1000,
    )
    
    report = response.choices[0].message.content
    
    # ChatML format which works well with modern models like Mistral
    return {
        "messages": [
            {"role": "system", "content": "You are an expert enterprise research analyst. Write structured, well-cited research reports."},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": report}
        ]
    }


async def main():
    output_dir = Path(__file__).parent.parent.parent / "data" / "finetuning"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "train.jsonl"
    
    logger.info(f"Generating {len(TOPICS)} synthetic examples...")
    
    # Run concurrently
    tasks = [generate_example(topic) for topic in TOPICS]
    examples = await asyncio.gather(*tasks)
    
    with open(output_file, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
            
    logger.info(f"✅ Generated {len(examples)} examples and saved to {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
