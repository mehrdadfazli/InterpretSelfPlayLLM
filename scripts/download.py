"""Download both models and MATH-500 into the /scratch HF cache. Run after `source env.sh`."""
import os

from datasets import load_dataset
from huggingface_hub import snapshot_download

assert os.environ.get("HF_HOME", "").startswith("/scratch/"), "source env.sh first"

MODELS = [
    "Qwen/Qwen2.5-Coder-7B",
    "andrewzh/Absolute_Zero_Reasoner-Coder-7b",
]

for repo_id in MODELS:
    path = snapshot_download(repo_id, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    print(f"{repo_id} -> {path}")

ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
print(ds)
