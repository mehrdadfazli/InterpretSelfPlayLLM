"""Shared inputs of the Stage 2 GPU scripts: models, divergence rows in scope, traces, token sets."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from stage1.config import STAGE1_OUTPUT
from stage1.step3 import DIVERGENCE_PATH, load_traces, resolve_model

# Overridable for the CPU integration test (tests/test_neuron_pipeline.py); defaults are the real ones.
DEVICE = os.environ.get("STAGE2_DEVICE", "cuda")
STAGE2_OUTPUT = Path(os.environ.get("STAGE2_OUTPUT_DIR", STAGE1_OUTPUT.parent / "stage2"))

BASE_COLUMNS = ["problem_id", "t", "y_t", "base_token", "decisive"]
LABEL_COLUMNS = ["continuation_label", "azr_branch_label"]


def load_model(name: str):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        resolve_model(name), torch_dtype=torch.bfloat16, device_map=DEVICE, attn_implementation="sdpa")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def scope_rows(scope: str, div_path: Path = DIVERGENCE_PATH, extra_columns=()) -> pd.DataFrame:
    """Divergence-token rows read in a scope. decisive: problems with a decisive token, every
    candidate up to the last decisive one; candidates: every candidate."""
    have = set(pq.read_schema(div_path).names) if extra_columns else set()
    cols = BASE_COLUMNS + [c for c in extra_columns if c in have and c not in BASE_COLUMNS]
    div = pd.read_parquet(div_path, columns=cols)
    if scope == "decisive":
        last = div[div.decisive].groupby("problem_id").t.max()
        div = div[div.problem_id.isin(last.index)]
        div = div[div.t <= div.problem_id.map(last)]
    return div.sort_values(["problem_id", "t"]).reset_index(drop=True)


def trace_map(traces: str | None) -> dict:
    """problem_id -> trace (exact prompt and output token ids). None: the Stage 1 traces."""
    if traces:
        rows = [json.loads(x) for x in Path(traces).read_text().splitlines() if x.strip()]
    else:
        rows = load_traces()
    return {t["problem_id"]: t for t in rows}


def problem_inputs(trace: dict, sub: pd.DataFrame, device=None):
    """Input ids cut after the last position read, read positions, AZR's tokens and the base's tokens."""
    device = device or DEVICE
    prompt, output = trace["prompt_token_ids"], trace["output_token_ids"]
    t_max = int(sub.t.max())
    ids = torch.tensor([prompt + output[:t_max]], device=device)
    pos = torch.tensor((len(prompt) + sub.t.values - 1).tolist(), device=device)
    y = torch.tensor(sub.y_t.values.tolist(), device=device)
    assert all(output[t] == yt for t, yt in zip(sub.t.values, sub.y_t.values))
    alt = torch.tensor(sub.base_token.values.tolist(), device=device)
    return ids, pos, y, alt


def token_masks(sub: pd.DataFrame) -> dict[str, np.ndarray]:
    """Token sets within a problem's rows: decisive; both continuation branches correct
    ("inconsequential" disagreements); both branches wrong. The last two need the label columns."""
    masks = {"decisive": sub.decisive.to_numpy(bool)}
    if set(LABEL_COLUMNS) <= set(sub.columns):
        base, azr = sub.continuation_label, sub.azr_branch_label
        masks["both_correct"] = ((base == "correct") & (azr == "correct")).to_numpy()
        masks["both_wrong"] = ((base == "wrong") & (azr == "wrong")).to_numpy()
    return masks


def token_index(div_path: Path, index: pd.MultiIndex) -> dict[str, pd.MultiIndex]:
    """The token sets of token_masks as (problem_id, t) indexes, restricted to `index`."""
    cols = BASE_COLUMNS[:2] + ["decisive"] + LABEL_COLUMNS
    have = set(pq.read_schema(div_path).names)
    div = pd.read_parquet(div_path, columns=[c for c in cols if c in have]).set_index(["problem_id", "t"])
    div = div.loc[div.index.intersection(index)]
    masks = token_masks(div.reset_index())
    return {name: div.index[m] for name, m in masks.items()}


def device_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() and DEVICE != "cpu" else DEVICE
