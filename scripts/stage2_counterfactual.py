#!/usr/bin/env python
"""Counterfactual test of the attribution scores (the decision gate for attribution).

From a kept re-run checkpoint theta_k, train on subsets of the samples the run actually logged in
steps k+1 .. k+10, chosen by their attribution scores (computed at theta_k by stage2_attribution.py),
and measure the change in F (mean logit difference at the probe tokens, fp32, deterministic):

  top / bottom          N highest / lowest raw scores
  top_norm / bot_norm   N highest / lowest scores per response token per |mean advantage|
  adv_top / adv_bot     N highest / lowest mean advantage, ignoring the score (reward-only control)
  rand0 .. randR        N uniformly random samples (the null)
  type_<task>           N random samples of one task type, e.g. type_pred_code_i (only via --conditions)

Training mirrors one step of the run: loss = -sum A log pi over response tokens, token-mean per
mini-batch of 128, gradient clipping 1.0, AdamW lr 1e-6 betas (0.9, 0.999), no weight decay, fp32
master weights with bf16 autocast (bf16 weights cannot represent 1e-6 updates), fresh optimizer
state. --train-params all trains every weight; set trains only the component set S (as scored).
--optim sgd is a pipeline sanity check (first order, should follow the scores by construction).

Gate (fixed before running): with --optim adamw --train-params all, dF(top) > max dF(rand) and
dF(bottom) < min dF(rand) for pooled F at both checkpoints tested.

    python scripts/stage2_counterfactual.py --run-dir /scratch/$USER/azr_rerun/azr_coder3b_logged \
        --scores-dir outputs/stage2/attribution/azr_coder3b_logged_code3b_full --k 30 \
        --probe-div outputs/stage2/code_3b_full/code_divergence.parquet \
        --probe-traces outputs/stage2/code_3b_full/code_traces.jsonl --set-file SETS.json --set-name top16
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from stage1.config import STAGE1_OUTPUT
from stage1.step3 import resolve_model
from stage2.attribution import component_slices, sample_loss, target_value, unpack_dump_row
from stage2.patching import Component

_spec = importlib.util.spec_from_file_location("attr", Path(__file__).with_name("stage2_attribution.py"))
_attr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_attr)
build_probes = _attr.build_probes

OUT = STAGE1_OUTPUT.parent / "stage2" / "counterfactual"


@torch.no_grad()
def eval_F(model, probes, precision: str = "fp32") -> dict[str, float]:
    model.eval()
    with torch.autocast("cuda", enabled=False):
        return _eval_F(model, probes)


def _eval_F(model, probes) -> dict[str, float]:
    vals, ntok = {}, {}
    for grp in sorted({p["group"] for p in probes}):
        sub = [p for p in probes if p["group"] == grp]
        vals[f"F_{grp}"] = float(target_value(model, sub))
        ntok[f"F_{grp}"] = sum(len(p["pos"]) for p in sub)
    n = sum(ntok.values())
    vals["F"] = sum(vals[k] * ntok[k] / n for k in ntok)
    model.train()
    return vals


def select(pool: pd.DataFrame, n: int, n_random: int, seed: int, score_col: str = "score") -> dict[str, pd.DataFrame]:
    pool = pool.copy()
    pool["score"] = pool[score_col]
    pool["score_norm"] = pool.score / (pool.n_response.clip(lower=1) * pool.adv_mean.abs().clip(lower=1e-3))
    out = {"top": pool.nlargest(n, "score"), "bottom": pool.nsmallest(n, "score"),
           "top_norm": pool.nlargest(n, "score_norm"), "bot_norm": pool.nsmallest(n, "score_norm"),
           # does the score add anything beyond the reward signal? highest / lowest mean advantage
           "adv_top": pool.nlargest(n, "adv_mean"), "adv_bot": pool.nsmallest(n, "adv_mean")}
    for r in range(n_random):
        out[f"rand{r}"] = pool.sample(n=n, random_state=seed + r)
    # N random samples of one task type (only run when named in --conditions)
    for ds, sub in pool.groupby("data_source"):
        out[f"type_{ds}"] = sub.sample(n=min(n, len(sub)), random_state=seed)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--base-model", default="base3b")
    ap.add_argument("--k", type=int, required=True, help="kept checkpoint step (0 = base)")
    ap.add_argument("--probe-div", required=True)
    ap.add_argument("--probe-traces", required=True)
    ap.add_argument("--probe-tokens", default="all", choices=["decisive", "all"])
    ap.add_argument("--set-file", required=True)
    ap.add_argument("--set-name", default="top16")
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--n-random", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--optim", default="adamw", choices=["adamw", "sgd"])
    ap.add_argument("--sgd-lr", type=float, default=1e-3)
    ap.add_argument("--train-params", default="all", choices=["all", "set"])
    ap.add_argument("--conditions", nargs="*", help="subset of conditions to run")
    ap.add_argument("--max-len", type=int, default=12288)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", default="fp32", choices=["fp32"],
                    help="fp32 only. A bf16 model with fp32 trainable tensors under bf16 autocast was tested and fails:"
                         " autocast rounds the updated weights back to bf16, so 1e-6 updates never reach the forward"
                         " pass (3B, k=30, set: top +0.007 vs +0.079 in fp32; see invalid_mixed_precision.jsonl)")
    ap.add_argument("--device-map", default="cuda", help="'auto' splits the fp32 model across all visible GPUs (7B)")
    ap.add_argument("--score-col", default="score", help="column that ranks the samples, e.g. score_ekfac (MDA with EK-FAC)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    run = Path(a.run_dir)
    out_dir = OUT / (run.name + a.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"
    key = dict(k=a.k, optim=a.optim, train_params=a.train_params, n=a.n, precision=a.precision, seed=a.seed, score_col=a.score_col)
    done = set()
    if res_path.exists():
        for x in res_path.read_text().splitlines():
            r = json.loads(x)
            if all(r.get(kk, {"seed": 0, "score_col": "score"}.get(kk)) == v for kk, v in key.items()):  # rows before seeds: seed 0
                done.add(r["condition"])

    # pool: samples logged in steps k+1..k+10, scored at theta_k
    files = [Path(a.scores_dir) / f"scores_step{s:05d}.parquet" for s in range(a.k + 1, a.k + 11)]
    pool = pd.concat([pd.read_parquet(f) for f in files if f.exists()], ignore_index=True)
    assert (pool.checkpoint == a.k).all(), "scores were not computed at theta_k"
    pool = pool[pool.score.notna() & (pool.score != 0)]
    sets = select(pool, a.n, a.n_random, a.seed, a.score_col)
    conds = [c for c in (a.conditions or [c for c in sets if not c.startswith("type_")]) if c not in done]
    print(f"k={a.k} {a.optim}/{a.train_params}: pool {len(pool)} samples; pending {conds}", flush=True)
    if not conds:
        return
    dumps = {s: torch.load(run / "batch_dumps" / f"step_{s:05d}.pt", weights_only=False)
             for s in sorted(set(pd.concat(sets.values()).step))}

    path = resolve_model(a.base_model) if a.k == 0 else str(run / "hf_checkpoints" / f"global_step_{a.k}")
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, device_map=a.device_map,
                                                 attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    comps = [Component.parse(c) for c in json.loads(Path(a.set_file).read_text())[a.set_name]]
    slices = component_slices(model, comps)
    params = dict(model.named_parameters())
    if a.train_params == "set":
        names = {s.name for s in slices}
        for n_, p in params.items():
            p.requires_grad_(n_ in names)
        masks = {}
        for s in slices:
            m = masks.setdefault(s.name, torch.zeros_like(params[s.name], dtype=torch.bool))
            s.take(m).fill_(True)
    trainable = [p for p in params.values() if p.requires_grad]
    init = {n_: p.detach().to("cpu", copy=True) for n_, p in params.items() if p.requires_grad}
    probes = build_probes(a.probe_div, a.probe_traces, a.probe_tokens)
    F0 = eval_F(model, probes, a.precision)
    print(f"F at theta_{a.k}: {F0}", flush=True)

    for cond in conds:
        t0 = time.time()
        with torch.no_grad():
            for n_, p in params.items():
                if n_ in init:
                    p.copy_(init[n_].to(p.device))
        opt = (torch.optim.AdamW(trainable, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
               if a.optim == "adamw" else torch.optim.SGD(trainable, lr=a.sgd_lr))
        rows = sets[cond].sample(frac=1.0, random_state=a.seed)
        rows = rows[[int(unpack_dump_row(dumps[s], r)[0].numel()) <= a.max_len for s, r in zip(rows.step, rows.row)]]
        n_used, upd = 0, 0
        for b in range(0, len(rows), a.minibatch):
            mb = rows.iloc[b:b + a.minibatch]
            items = [unpack_dump_row(dumps[s], r) for s, r in zip(mb.step, mb.row)]
            n_tok = sum(int(adv.numel()) for _, _, adv in items)
            opt.zero_grad(set_to_none=True)
            for ids, n_prompt, adv in items:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = sample_loss(model, ids.to(model.device), n_prompt, adv.to(model.device)) / n_tok
                loss.backward()
            if a.train_params == "set":
                for n_, m in masks.items():
                    if params[n_].grad is not None:
                        params[n_].grad.mul_(m)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            n_used += len(items)
            upd += 1
        F1 = eval_F(model, probes, a.precision)
        with torch.no_grad():
            dnorm = float(torch.sqrt(sum(((p.detach().cpu() - init[n_]) ** 2).sum() for n_, p in params.items() if n_ in init)))
        rec = {**key, "condition": cond, "n_used": n_used, "updates": upd, "lr": a.lr if a.optim == "adamw" else a.sgd_lr,
               "mean_score": float(sets[cond].score.mean()), "mean_abs_adv": float(sets[cond].adv_mean.abs().mean()),
               "mean_len": float(sets[cond].n_response.mean()),
               "task_mix": sets[cond].data_source.value_counts().to_dict() if "data_source" in sets[cond] else {},
               "delta_param_norm": dnorm, **{f"{k}_0": v for k, v in F0.items()}, **{f"{k}_1": v for k, v in F1.items()},
               **{f"d{k}": F1[k] - F0[k] for k in F0}, "seconds": time.time() - t0}
        with res_path.open("a") as h:
            h.write(json.dumps(rec) + "\n")
        print(f"{cond}: dF={rec['dF']:+.5f} " + " ".join(f"d{k}={F1[k] - F0[k]:+.5f}" for k in F0 if k != "F")
              + f" |dtheta|={dnorm:.3e} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
