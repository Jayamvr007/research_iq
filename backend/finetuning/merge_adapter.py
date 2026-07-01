"""
ResearchIQ — Merge LoRA Adapter

This script takes the trained QLoRA adapter and merges it back into the base 
Mistral-7B model, saving it as a standalone model that can be served via vLLM.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"
ADAPTER_PATH = "./results/mistral-researchiq-adapter"
MERGED_OUTPUT_DIR = "./results/mistral-researchiq-merged"

def main():
    print(f"🔄 Loading base model: {BASE_MODEL_ID}")
    
    # Load base model in 16-bit to allow merging
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    
    print(f"📥 Loading LoRA adapter: {ADAPTER_PATH}")
    peft_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    
    print("융 Merging weights (this might take a few minutes)...")
    merged_model = peft_model.merge_and_unload()
    
    print(f"💾 Saving merged model to {MERGED_OUTPUT_DIR}")
    merged_model.save_pretrained(MERGED_OUTPUT_DIR)
    tokenizer.save_pretrained(MERGED_OUTPUT_DIR)
    
    print("✅ Successfully merged and saved the fine-tuned model!")

if __name__ == "__main__":
    main()
