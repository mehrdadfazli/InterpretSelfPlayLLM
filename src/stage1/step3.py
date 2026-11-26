"""Shared helpers for Stage 1 Step 3 (divergence tokens)."""

import json
import re
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

from stage1.config import MODEL_SPECS, SAMPLING, STAGE1_OUTPUT
from stage1.harness import STOP_TOKEN_IDS, STOP_WORDS

SELECTED_PATH = STAGE1_OUTPUT / "selected_problems_qwenboxed.jsonl"
SAMPLES_DIR = STAGE1_OUTPUT / "samples_qwenboxed"
TRACES_PATH = STAGE1_OUTPUT / "step3_traces.jsonl"
MARGINS_DIR = STAGE1_OUTPUT / "margins"
CONTINUATIONS_DIR = STAGE1_OUTPUT / "step3_continuations"
CONTINUATIONS_AZR_DIR = STAGE1_OUTPUT / "step3_continuations_azr"
DIVERGENCE_PATH = STAGE1_OUTPUT / "divergence_tokens.parquet"
RUN_META_PATH = STAGE1_OUTPUT / "step3_run_meta.json"

EOT_ID = 151643  # <|endoftext|>
TOTAL_OUTPUT_CAP = SAMPLING["continuation"]["total_output_cap"]  # trace prefix plus continuation
PILOT_SIZE = 20
PILOT_SEED = 0
CANDIDATE_CAP = 50  # applied only if the pilot projects > 10 A100-hours


def resolve_model(name: str) -> str:
    if name not in MODEL_SPECS and Path(name).exists():  # a local checkpoint (e.g. a re-run step)
        return str(name)
    spec = MODEL_SPECS[name]
    path = Path(spec["path"])
    if path.exists():
        return str(path)
    return snapshot_download(spec["path"], revision=spec["revision"], local_files_only=True)


def file_key(problem_id: str) -> str:
    return problem_id.replace("/", "__")


def load_traces() -> list[dict]:
    return [json.loads(line) for line in TRACES_PATH.read_text().splitlines() if line.strip()]


def pilot_ids(traces: list[dict]) -> list[str]:
    rng = np.random.default_rng(PILOT_SEED)
    ids = sorted(t["problem_id"] for t in traces)
    return sorted(rng.choice(ids, size=PILOT_SIZE, replace=False).tolist())


def load_margins(model: str, problem_id: str) -> dict:
    with np.load(MARGINS_DIR / model / f"{file_key(problem_id)}.npz") as data:
        return {key: data[key] for key in data.files}


def stops_generation(token_id: int, token_text: str) -> str | int | None:
    """Stop reason if forcing this token would itself end generation, else None."""
    if token_id in STOP_TOKEN_IDS:
        return token_id
    for word in STOP_WORDS:
        if word in token_text:
            return word
    return None


def starts_stop_string(token_id: int, token_text: str) -> bool:
    """End-of-text, or a token that begins one of the harness stop strings."""
    if token_id in STOP_TOKEN_IDS:
        return True
    stripped = token_text.lstrip()
    # A prefix of a stop word counts only from 3 characters on ("ass", "use"), not "a" or "u".
    return bool(stripped) and any(
        stripped.startswith(word) or (len(stripped) >= 3 and word.startswith(stripped))
        for word in STOP_WORDS
    )


_LATEX_FORMAT = {"\\boxed", "\\[", "\\]", "\\(", "\\)", "$", "$$", "\\fbox"}
_CHAT = {"<|im_start|>", "<|im_end|>", "<|endoftext|>"}


def token_type(token_id: int, token_text: str) -> str:
    """Coarse token class from simple rules on the decoded string (spec 3e.3)."""
    if token_id == EOT_ID:
        return "end_of_text"
    s = token_text
    if s in _CHAT or "\n" in s or s.strip() in _LATEX_FORMAT or "\\boxed" in s or "$" in s:
        return "format"
    t = s.strip()
    if t and set(t) <= {"*", "#"}:  # markdown emphasis / headers
        return "format"
    if not t:
        return "punct_space"
    if re.fullmatch(r"[\d.,]+", t) and re.search(r"\d", t):
        return "number"
    if "\\" in t or re.fullmatch(r"[=+\-*/^_<>{}()\[\]|!%~&]+", t) or t in {"×", "÷", "≤", "≥", "≠", "π", "√"}:
        return "operator_math"
    if re.search(r"[A-Za-z]", t):
        return "word"
    return "punct_space"


def update_run_meta(section: str, values: dict) -> None:
    """Merge one script's settings and versions into step3_run_meta.json."""
    import platform

    import torch
    import transformers

    meta = json.loads(RUN_META_PATH.read_text()) if RUN_META_PATH.exists() else {}
    meta[section] = {
        **meta.get(section, {}), **values,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }
    temp = RUN_META_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(meta, indent=2, default=str) + "\n")
    temp.replace(RUN_META_PATH)
