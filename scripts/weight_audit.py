#!/usr/bin/env python
"""Stream checkpoint tensors and compute candidate-vs-base relative Frobenius changes."""

import argparse
import json
import math
import re
from contextlib import ExitStack
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from stage1.config import (
    ACE_MODEL_DIR, AZR_REPO, AZR_REVISION, BASE_REPO, BASE_REVISION, STAGE1_OUTPUT,
)

LAYER_RE = re.compile(r"model\.layers\.(\d+)\.(.+)")


def resolve(source: str, revision: str | None = None) -> Path:
    path = Path(source)
    if path.exists():
        return path.resolve()
    return Path(snapshot_download(source, revision=revision, local_files_only=True))


class Shards:
    def __init__(self, root: Path, stack: ExitStack):
        self.root = root
        index = json.loads((root / "model.safetensors.index.json").read_text())
        self.weight_map = index["weight_map"]
        self.handles = {
            shard: stack.enter_context(safe_open(root / shard, framework="pt", device="cpu"))
            for shard in sorted(set(self.weight_map.values()))
        }

    def tensor(self, key: str) -> torch.Tensor:
        return self.handles[self.weight_map[key]].get_tensor(key)


def metrics(base: torch.Tensor, candidate: torch.Tensor) -> tuple[float, float, float]:
    base = base.float()
    candidate = candidate.float()
    delta = candidate - base
    base_sq = torch.sum(base * base, dtype=torch.float64).item()
    delta_sq = torch.sum(delta * delta, dtype=torch.float64).item()
    absolute = math.sqrt(delta_sq)
    relative = absolute / math.sqrt(base_sq) if base_sq else float("nan")
    maximum = delta.abs().max().item()
    return relative, absolute, maximum


def audit_candidate(name: str, candidate_dir: Path, base_dir: Path) -> list[dict]:
    rows: list[dict] = []
    with ExitStack() as stack:
        base_store = Shards(base_dir, stack)
        cand_store = Shards(candidate_dir, stack)
        if set(base_store.weight_map) != set(cand_store.weight_map):
            missing = set(base_store.weight_map) - set(cand_store.weight_map)
            extra = set(cand_store.weight_map) - set(base_store.weight_map)
            raise RuntimeError(f"{name}: state keys differ; missing={missing}, extra={extra}")

        for index, key in enumerate(sorted(base_store.weight_map)):
            base = base_store.tensor(key)
            candidate = cand_store.tensor(key)
            if base.shape != candidate.shape:
                raise RuntimeError(f"{name}: shape mismatch for {key}: {base.shape} vs {candidate.shape}")
            rel, absolute, maximum = metrics(base, candidate)
            match = LAYER_RE.fullmatch(key)
            layer = int(match.group(1)) if match else None
            module = match.group(2) if match else key
            rows.append({
                "candidate": name, "granularity": "tensor", "tensor": key, "layer": layer,
                "head": None, "module": module, "slice": None, "shape": "x".join(map(str, base.shape)),
                "base_dtype": str(base.dtype), "candidate_dtype": str(candidate.dtype),
                "rel_frob": rel, "abs_frob": absolute, "max_abs": maximum,
            })

            if layer is not None and key.endswith("self_attn.q_proj.weight"):
                for head in range(28):
                    sl = slice(head * 128, (head + 1) * 128)
                    hrel, habs, hmax = metrics(base[sl, :], candidate[sl, :])
                    rows.append({
                        "candidate": name, "granularity": "head", "tensor": key, "layer": layer,
                        "head": head, "module": "self_attn.q_proj", "slice": "rows",
                        "shape": f"128x{base.shape[1]}", "base_dtype": str(base.dtype),
                        "candidate_dtype": str(candidate.dtype), "rel_frob": hrel,
                        "abs_frob": habs, "max_abs": hmax,
                    })
            elif layer is not None and key.endswith("self_attn.o_proj.weight"):
                for head in range(28):
                    sl = slice(head * 128, (head + 1) * 128)
                    hrel, habs, hmax = metrics(base[:, sl], candidate[:, sl])
                    rows.append({
                        "candidate": name, "granularity": "head", "tensor": key, "layer": layer,
                        "head": head, "module": "self_attn.o_proj", "slice": "columns",
                        "shape": f"{base.shape[0]}x128", "base_dtype": str(base.dtype),
                        "candidate_dtype": str(candidate.dtype), "rel_frob": hrel,
                        "abs_frob": habs, "max_abs": hmax,
                    })
            del base, candidate
            if index % 25 == 0:
                print(name, index, key, rel, flush=True)
    return rows


def make_heatmap(frame: pd.DataFrame, candidate: str, output: Path) -> None:
    data = frame[(frame.candidate == candidate) & (frame.granularity == "head")]
    heads = data.groupby(["layer", "head"], as_index=False).rel_frob.mean()
    matrix = heads.pivot(index="layer", columns="head", values="rel_frob")
    tensor = frame[(frame.candidate == candidate) & (frame.granularity == "tensor")]
    mlp = tensor[tensor.module.str.match(r"mlp\.(gate|up|down)_proj\.weight")]
    matrix["MLP"] = mlp.groupby("layer").rel_frob.mean()
    fig, ax = plt.subplots(figsize=(15, 9))
    image = ax.imshow(matrix.to_numpy(), aspect="auto", origin="lower")
    ax.set_title(f"Relative weight change: {candidate} vs base")
    ax.set_xlabel("Attention head (mean q rows / o columns), plus MLP")
    ax.set_ylabel("Layer")
    ax.set_xticks(range(29), [str(i) for i in range(28)] + ["MLP"], rotation=90)
    fig.colorbar(image, ax=ax, label="relative Frobenius change")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=STAGE1_OUTPUT)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_dir = resolve(BASE_REPO, BASE_REVISION)
    candidates = {
        "azr": resolve(AZR_REPO, AZR_REVISION),
        "acecoder": resolve(str(ACE_MODEL_DIR)),
    }
    rows = []
    for name, path in candidates.items():
        rows.extend(audit_candidate(name, path, base_dir))
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_dir / "weight_diff.csv", index=False)
    for name in candidates:
        make_heatmap(frame, name, args.out_dir / f"weight_diff_{name}_heatmap.png")

    tensor = frame[frame.granularity == "tensor"]
    special_mask = (
        tensor.tensor.isin(["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"])
        | tensor.tensor.str.contains("layernorm")
    )
    special = tensor[special_mask].copy()
    special.to_csv(args.out_dir / "weight_diff_special.csv", index=False)
    summary = {
        name: {
            "tensor_count": int(len(tensor[tensor.candidate == name])),
            "mean_tensor_rel_frob": float(tensor[tensor.candidate == name].rel_frob.mean()),
            "max_tensor_rel_frob": float(tensor[tensor.candidate == name].rel_frob.max()),
            "zero_tensor_count": int((tensor[tensor.candidate == name].rel_frob == 0).sum()),
        }
        for name in candidates
    }
    (args.out_dir / "weight_diff_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
