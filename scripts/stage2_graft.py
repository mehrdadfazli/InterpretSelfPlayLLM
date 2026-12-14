#!/usr/bin/env python
"""Weight grafts between two checkpoints of the same architecture (CPU).

Writes a copy of --base in which chosen parameters are replaced by --donor's:
  --mlp-layers 12,13,14      whole MLP sublayers (gate/up/down_proj and the post_attention_layernorm)
  --attn-layers all          whole attention sublayers (q/k/v/o_proj, biases, input_layernorm)
  --heads 19.2,13.6          single heads: their q_proj rows (+ bias) and o_proj columns (k/v are shared
                             across a GQA group and stay the base's)
  --neurons FILE:KEY:K       the top-K MLP neurons of a (layers x d_mlp) score array in an npz file
                             (gate/up_proj rows and down_proj column of each)
Everything else (embeddings, other layers, final norm, lm_head, config, tokenizer) is the base's.
A list is "all", single numbers, or ranges like 12-25.

    python scripts/stage2_graft.py --base base --donor azr --mlp-layers 12-14,16-25 --heads 19.2,13.6,18.23 \
        --out /scratch/$USER/grafts/base+azr16
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from stage1.step3 import resolve_model


def parse_layers(spec: str | None, n_layers: int) -> list[int]:
    if not spec:
        return []
    if spec == "all":
        return list(range(n_layers))
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = map(int, part.split("-"))
            out += list(range(a, b + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def index_of(d: Path) -> dict[str, str]:
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text())["weight_map"]
    with safe_open(str(d / "model.safetensors"), framework="pt") as h:
        return {k: "model.safetensors" for k in h.keys()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--mlp-layers")
    ap.add_argument("--attn-layers")
    ap.add_argument("--heads", help="comma list of layer.head")
    ap.add_argument("--neurons", help="npz:key:k, top-k by score")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, donor, out = Path(resolve_model(a.base)), Path(resolve_model(a.donor)), Path(a.out)
    cfg = json.loads((base / "config.json").read_text())
    L, H, d = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["hidden_size"]
    hd = d // H
    whole: set[str] = set()
    for l in parse_layers(a.mlp_layers, L):
        whole |= {f"model.layers.{l}.mlp.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")}
        whole.add(f"model.layers.{l}.post_attention_layernorm.weight")
    for l in parse_layers(a.attn_layers, L):
        whole |= {f"model.layers.{l}.self_attn.{p}.{w}" for p in ("q_proj", "k_proj", "v_proj") for w in ("weight", "bias")}
        whole |= {f"model.layers.{l}.self_attn.o_proj.weight", f"model.layers.{l}.input_layernorm.weight"}
    parts: dict[str, list[tuple[int, slice]]] = {}  # name -> [(dim, slice)]
    for hspec in (a.heads.split(",") if a.heads else []):
        l, h = map(int, hspec.split("."))
        sl = slice(h * hd, (h + 1) * hd)
        for n, dim in ((f"model.layers.{l}.self_attn.q_proj.weight", 0), (f"model.layers.{l}.self_attn.q_proj.bias", 0),
                       (f"model.layers.{l}.self_attn.o_proj.weight", 1)):
            parts.setdefault(n, []).append((dim, sl))
    n_neur = 0
    if a.neurons:
        path, key, k = a.neurons.split(":")
        sc = np.load(path)[key]
        flat = np.argsort(-sc, axis=None)[:int(k)]
        layers, units = np.unravel_index(flat, sc.shape)
        for l, u in zip(layers.tolist(), units.tolist()):
            for n, dim in ((f"model.layers.{l}.mlp.gate_proj.weight", 0), (f"model.layers.{l}.mlp.up_proj.weight", 0),
                           (f"model.layers.{l}.mlp.down_proj.weight", 1)):
                parts.setdefault(n, []).append((dim, slice(u, u + 1)))
        n_neur = len(flat)
    bidx, didx = index_of(base), index_of(donor)
    missing = (whole | set(parts)) - set(bidx)
    if missing:
        raise KeyError(f"not in base: {sorted(missing)[:5]}")
    out.mkdir(parents=True, exist_ok=True)
    changed, n_params = 0, 0
    for shard in sorted(set(bidx.values())):
        tensors = {}
        with safe_open(str(base / shard), framework="pt") as h:
            for n in h.keys():
                tensors[n] = h.get_tensor(n)
        for n in list(tensors):
            if n not in whole and n not in parts:
                continue
            with safe_open(str(donor / didx[n]), framework="pt") as h:
                src = h.get_tensor(n)
            if n in whole:
                tensors[n] = src.to(tensors[n].dtype)
                n_params += src.numel()
            else:
                t = tensors[n].clone()
                for dim, sl in parts[n]:
                    idx = [slice(None)] * t.dim()
                    idx[dim] = sl
                    t[tuple(idx)] = src[tuple(idx)].to(t.dtype)
                    n_params += src[tuple(idx)].numel()
                tensors[n] = t
            changed += 1
        save_file(tensors, str(out / shard), metadata={"format": "pt"})
    if (base / "model.safetensors.index.json").exists():
        shutil.copy(base / "model.safetensors.index.json", out / "model.safetensors.index.json")
    for f in base.iterdir():
        if f.suffix in (".json", ".txt", ".model", ".tiktoken") and not (out / f.name).exists():
            shutil.copy(f, out / f.name)
    meta = {"base": str(base), "donor": str(donor), "mlp_layers": a.mlp_layers, "attn_layers": a.attn_layers,
            "heads": a.heads, "neurons": a.neurons, "n_neurons": n_neur, "tensors_changed": changed,
            "params_replaced": int(n_params)}
    (out / "graft_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
