"""Stage 1 settings: values from configs/stage1.yaml, machine-specific paths from env.sh."""

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "stage1.yaml"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value) if value else default


_SCRATCH = _env_path("SCRATCH_DIR", PROJECT_ROOT / "local")

# Local clone of the AZR repo at CONFIG["azr_repo"]["commit"] (vendored harness and benchmark data).
UPSTREAM_ROOT = _env_path("AZR_REPO_DIR", PROJECT_ROOT.parent / ".upstream" / "Absolute-Zero-Reasoner")
AZR_EVAL_ROOT = UPSTREAM_ROOT / CONFIG["azr_repo"]["eval_dir"]
AZR_DATA_ROOT = UPSTREAM_ROOT / CONFIG["azr_repo"]["data_dir"]
STAGE1_OUTPUT = PROJECT_ROOT / "outputs" / "stage1"

_MODELS = CONFIG["models"]
BASE_REPO = _MODELS["base"]["repo"]
BASE_REVISION = _MODELS["base"]["revision"]
AZR_REPO = _MODELS["azr"]["repo"]
AZR_REVISION = _MODELS["azr"]["revision"]
ACE_GGUF_REPO = _MODELS["acecoder"]["gguf_repo"]
ACE_GGUF_REVISION = _MODELS["acecoder"]["gguf_revision"]
ACE_GGUF_FILE = _MODELS["acecoder"]["gguf_file"]
ACE_GGUF_SHA256 = _MODELS["acecoder"]["gguf_sha256"]
ACE_GGUF_DIR = _env_path("ACECODER_GGUF_DIR", _SCRATCH / "gguf" / "acecoder")
ACE_MODEL_DIR = _env_path("ACECODER_MODEL_DIR", _SCRATCH / "models" / "acecoder-base-rule-bf16")

MODEL_SPECS = {
    "base": {"path": BASE_REPO, "revision": BASE_REVISION},
    "azr": {"path": AZR_REPO, "revision": AZR_REVISION},
    "acecoder": {"path": str(ACE_MODEL_DIR), "revision": ACE_GGUF_REVISION},
    # Stage 2 3B pair
    "base3b": {"path": _MODELS["base3b"]["repo"], "revision": _MODELS["base3b"]["revision"]},
    "azr3b": {"path": _MODELS["azr3b"]["repo"], "revision": _MODELS["azr3b"]["revision"]},
}

# Verbatim PROMPT_TEMPLATES["qwen-boxed"] from the official AZR math eval.
QWEN_BOXED_TEMPLATE = CONFIG["prompt"]["template"]
STOP_WORDS = list(CONFIG["stop"]["words"])
STOP_TOKEN_IDS = list(CONFIG["stop"]["token_ids"])
SAMPLING = CONFIG["sampling"]
VLLM = CONFIG["vllm"]
# Superseded azr_boxed prompt (archived scripts and notebooks/02_inspect_outputs.ipynb only).
AZR_BOXED_TEMPLATE = CONFIG["superseded"]["azr_boxed_template"]
