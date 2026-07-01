import os
import logging
from dotenv import load_dotenv

# Ensure we load settings
load_dotenv("/Users/jayam/Documents/researchiq/backend/.env")

from retrieval.ingestion import DocumentIngester

logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    ingester = DocumentIngester()
    print("Created Qdrant collection!")
    
    # Let's ingest a small mock text to make sure the collection is populated
    with open("mock_kb.txt", "w") as f:
        f.write("Google recently released Gemini 2.5 Flash and Gemini 2.0 Flash in 2026. The new models are incredibly fast and capable.")
        
    ingester.ingest("mock_kb.txt")
    print("Ingestion complete.")
