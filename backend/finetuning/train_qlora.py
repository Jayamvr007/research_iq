"""
ResearchIQ — QLoRA Fine-Tuning Script (PyTorch/CUDA)

This script fine-tunes Mistral-7B using QLoRA to generate structured research reports.
It is designed to run on an NVIDIA GPU (e.g., in Google Colab, RunPod, or AWS).

Dependencies (install before running):
pip install transformers peft trl datasets bitsandbytes accelerate
"""

import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

# Configuration
MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"
DATASET_PATH = "../../data/finetuning/train.jsonl"
OUTPUT_DIR = "./results/mistral-researchiq-adapter"

def main():
    print("🚀 Initializing QLoRA Fine-Tuning Pipeline...")
    
    # 1. Load Dataset
    dataset = load_dataset("json", data_files={"train": DATASET_PATH})
    
    # 2. Configure 4-bit Quantization (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    
    # 3. Load Model & Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False
    
    # 4. Prepare for LoRA
    model = prepare_model_for_kbit_training(model)
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    
    # 5. Format Dataset for ChatML
    def format_chatml(example):
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        return {"text": text}
    
    train_dataset = dataset["train"].map(format_chatml)
    
    # 6. Set Training Arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=3,
        logging_steps=10,
        optim="paged_adamw_32bit",
        save_strategy="epoch",
        fp16=False,
        bf16=True,
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
    )
    
    # 7. Initialize Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=2048,
        tokenizer=tokenizer,
        args=training_args,
    )
    
    # 8. Train & Save Adapter
    print("📈 Starting Training...")
    trainer.train()
    
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"✅ Training Complete! Adapter saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
