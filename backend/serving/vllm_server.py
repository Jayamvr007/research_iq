"""
ResearchIQ — vLLM Inference Server

This script launches a high-throughput OpenAI-compatible API server using vLLM
to serve our fine-tuned Mistral-7B model.

Dependencies:
pip install vllm
"""

import os
import argparse
import subprocess

def start_vllm_server(model_path: str, port: int = 8000):
    """Start the vLLM server via subprocess."""
    
    print(f"🚀 Starting vLLM OpenAI-compatible server on port {port}")
    print(f"📦 Serving Model: {model_path}")
    
    # Run the vllm.entrypoints.openai.api_server
    cmd = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--port", str(port),
        "--served-model-name", "mistral-researchiq",
        "--dtype", "bfloat16",
        "--gpu-memory-utilization", "0.9",
        "--max-model-len", "4096",
    ]
    
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n🛑 vLLM server stopped.")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to start vLLM: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start vLLM Server")
    parser.add_argument("--model", type=str, default="../finetuning/results/mistral-researchiq-merged", help="Path to the merged model directory")
    parser.add_argument("--port", type=int, default=8000, help="Port to run the server on")
    
    args = parser.parse_args()
    
    # If the local merged model doesn't exist, fallback to base model for testing
    model_dir = args.model
    if not os.path.exists(model_dir):
        print(f"⚠️ Warning: Fine-tuned model not found at {model_dir}")
        print("Falling back to base Mistral-7B for demonstration purposes...")
        model_dir = "mistralai/Mistral-7B-Instruct-v0.2"
        
    start_vllm_server(model_dir, args.port)
