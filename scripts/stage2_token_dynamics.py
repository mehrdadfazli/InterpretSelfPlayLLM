#!/usr/bin/env python
"""Per-token readout at every kept checkpoint: when does each decisive token move? (1 GPU)

For the base, the released AZR and every kept checkpoint global_step_N of a re-run, teacher-force the
fixed Stage 1 traces through the model and record, at each of the 126 decisive tokens,
  margin     l[y] - max_{v != y} l[v]   (y = AZR's token; the F of stage2_dynamics.py is its mean)
  logit_diff l[y] - l[b]                (b = the base's token; the F of the attribution and counterfactuals)
  argmax_azr whether y is the model's top token
No patching, so this is a forward pass per problem (bf16 weights, fp32 lm_head).

Output: outputs/stage2/dynamics<tag>/tokens.parquet (one row per model x token), resumable by model.

    python scripts/stage2_token_dynamics.py --ckpt-dir /scratch/$USER/azr_rerun/azr_coder7b_logged/hf_checkpoints
"""

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd
import torch

from stage1.step3 import DIVERGENCE_PATH, load_traces

_spec = importlib.util.spec_from_file_location("dyn", Path(__file__).with_name("stage2_dynamics.py"))
_dyn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dyn)


@torch.no_grad()
def token_readout(model, dec: pd.DataFrame, traces: dict) -> pd.DataFrame:
    w = model.lm_head.weight.float()
    out = []
    for pid, sub in dec.groupby("problem_id"):
        tr = traces[pid]
        p, o = tr["prompt_token_ids"], tr["output_token_ids"]
        ids = torch.tensor([p + o[:int(sub.t.max())]], device="cuda")
        hid = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        pos = torch.tensor((len(p) + sub.t.values - 1).tolist(), device=hid.device)
        logits = hid[pos].float() @ w.T
        y = torch.tensor(sub.y_t.values.tolist(), device=logits.device)
        b = torch.tensor(sub.base_token.values.tolist(), device=logits.device)
        ly = logits.gather(1, y[:, None]).squeeze(1)
        lb = logits.gather(1, b[:, None]).squeeze(1)
        other = logits.clone()
        other.scatter_(1, y[:, None], float("-inf"))
        top = logits.argmax(1)
        for j, t in enumerate(sub.t.values):
            out.append({"problem_id": pid, "t": int(t), "margin": float(ly[j] - other[j].max()),
                        "logit_diff": float(ly[j] - lb[j]), "argmax_azr": bool(top[j] == y[j]),
                        "argmax_base": bool(top[j] == b[j])})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--base", default="base")
    ap.add_argument("--azr", default="azr")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out_dir = _dyn.ROOT / f"dynamics{a.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "tokens.parquet"
    have = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["model"])
    dec = pd.read_parquet(DIVERGENCE_PATH, columns=["problem_id", "t", "y_t", "base_token", "decisive", "benchmark"])
    dec = dec[dec.decisive]
    traces = {t["problem_id"]: t for t in load_traces()}
    parts = [have] if len(have) else []
    for name, mpath in _dyn.models(a.ckpt_dir, a.every, a.base, a.azr):
        if name in set(have.model):
            continue
        m = _dyn.load(mpath)
        r = token_readout(m, dec, traces)
        r.insert(0, "model", name)
        r["step"] = 0 if name == a.base else (-1 if name.endswith("_released") else int(name.split("_")[-1]))
        parts.append(r)
        pd.concat(parts, ignore_index=True).to_parquet(path, index=False)
        print(f"{name}: mean margin {r.margin.mean():+.4f}, mean logit diff {r.logit_diff.mean():+.4f}, "
              f"AZR argmax {r.argmax_azr.mean():.3f}", flush=True)
        del m
        torch.cuda.empty_cache()
    print(json.dumps({"wrote": str(path)}))


if __name__ == "__main__":
    main()
