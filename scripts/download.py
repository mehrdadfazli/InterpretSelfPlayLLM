"""Download the pinned base and AZR checkpoints into the HF cache. Run after `source env.sh`.

AceCoder is not on the Hub in HF format any more; see scripts/convert_acecoder_gguf.py (or use the
converted checkpoint from the shared folder). Benchmarks come from the AZR repo clone ($AZR_REPO_DIR).
"""
import os

from huggingface_hub import snapshot_download

from stage1.config import AZR_REPO, AZR_REVISION, BASE_REPO, BASE_REVISION

assert os.environ.get("HF_HOME"), "source env.sh first (HF_HOME is not set)"

for repo_id, revision in [(BASE_REPO, BASE_REVISION), (AZR_REPO, AZR_REVISION)]:
    path = snapshot_download(repo_id, revision=revision,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    print(f"{repo_id}@{revision} -> {path}")
