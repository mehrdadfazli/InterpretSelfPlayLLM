#!/usr/bin/env python
"""Step 5: score the logged training samples of an AZR re-run against the localized mechanism.

For every logged step s (batch dump step_XXXXX.pt) the parameters before the update are approximated
by the latest kept checkpoint theta_k with k < s (k = 0: the base model). At theta_k:
  g_F = grad of F (mean logit difference of AZR's token over the base's token at the probe tokens,
        fixed teacher-forced traces) w.r.t. the parameters of the component set S
  score_i = < g_F, -grad L_i >, L_i = - sum_t A_{i,t} log pi(y_{i,t})   (src/stage2/attribution.py)
score_i > 0: training on sample i moves F up, i.e. towards AZR's token preferences at the probes.

--probe-groups benchmark adds one target per probe benchmark (e.g. F_crux_o, F_crux_i) next to the
pooled F; each sample's gradient is computed once and scored against every target.

Output: outputs/stage2/attribution/<run><tag>/scores_stepXXXXX.parquet (one row per training sample:
step, row, problem type, uid, response length, mean advantage, score, score_<group>) and
gF_kXXXXX.json (F, |g_F| per target).

--checkpoints-only instead visits the base and every kept checkpoint and writes ckpt_kXXXXX.json:
F per target and, towards the next kept checkpoint k', the first-order prediction
<g_F(theta_k), theta_k' - theta_k> restricted to S (the measured change is F(theta_k') - F(theta_k)).

    python scripts/stage2_attribution.py --run-dir /scratch/$USER/azr_rerun/azr_coder3b_logged \
        --base-model base3b --probe-div outputs/stage2/math3b/divergence.parquet \
        --probe-traces outputs/stage2/math3b/traces.jsonl --set-file SETS.json --set-name top16 --steps 1 20
"""

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

from stage1.config import STAGE1_OUTPUT
from stage1.step3 import resolve_model
from stage2.attribution import (component_slices, delta_dot, grad_target, score_sample_multi, set_trainable,
                                unpack_dump_row)
from stage2.patching import Component

OUT = STAGE1_OUTPUT.parent / "stage2" / "attribution"


def build_probes(div_path: str, traces_path: str, tokens: str, group_col: str = "benchmark") -> list[dict]:
    """One probe per problem (and per value of group_col when it varies within a problem, e.g. a
    per-token category); the default groups by benchmark, which is constant within a problem."""
    div = pd.read_parquet(div_path)
    if tokens == "decisive":
        div = div[div.decisive]
    traces = {json.loads(x)["problem_id"]: json.loads(x) for x in Path(traces_path).read_text().splitlines() if x.strip()}
    has_group = group_col in div
    probes = []
    for key, sub in div.groupby(["problem_id", group_col] if has_group else "problem_id"):
        pid = key[0] if has_group else key
        tr = traces[pid]
        p, o = tr["prompt_token_ids"], tr["output_token_ids"]
        probes.append({"input_ids": p + o[:int(sub.t.max())], "pos": (len(p) + sub.t.values - 1).tolist(),
                       "y": sub.y_t.astype(int).tolist(), "alt": sub.base_token.astype(int).tolist(),
                       "group": str(key[1]) if has_group else "all"})
    return probes


def targets_at(model, probes: list[dict], params, slices, by_group: bool) -> tuple[dict, dict]:
    """Gradients and values of F (pooled over all probe tokens) and, if by_group, of F_<group>.

    F is a token mean, so F = sum_g (n_g / n) F_g and likewise for its gradient."""
    if not by_group:
        g, f = grad_target(model, probes, params, slices)
        return {"F": g}, {"F": f}
    grads, vals, n_tok = {}, {}, {}
    for grp in sorted({p["group"] for p in probes}):
        sub = [p for p in probes if p["group"] == grp]
        grads[f"F_{grp}"], vals[f"F_{grp}"] = grad_target(model, sub, params, slices)
        n_tok[f"F_{grp}"] = sum(len(p["pos"]) for p in sub)
    n = sum(n_tok.values())
    grads["F"] = sum(grads[k] * (n_tok[k] / n) for k in n_tok)
    vals["F"] = sum(vals[k] * n_tok[k] / n for k in n_tok)
    return grads, vals


def load_named(ckpt: str, names: set[str]) -> dict[str, torch.Tensor]:
    """Load only the named tensors from a HF safetensors checkpoint directory."""
    d = Path(ckpt)
    index = d / "model.safetensors.index.json"
    files = (sorted({f for n, f in json.loads(index.read_text())["weight_map"].items() if n in names})
             if index.exists() else ["model.safetensors"])
    out = {}
    for f in files:
        with safe_open(str(d / f), framework="pt") as h:
            for n in h.keys():
                if n in names:
                    out[n] = h.get_tensor(n)
    missing = names - set(out)
    if missing:
        raise KeyError(f"{ckpt}: missing {sorted(missing)[:3]} ...")
    return out


def checkpoint_for(step: int, kept: dict[int, str], base_path: str) -> tuple[int, str]:
    k = max([s for s in kept if s < step], default=0)
    return (k, kept[k]) if k else (0, base_path)


def load_at(path: str, comps):
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()  # gradient checkpointing needs train mode; Qwen2 has no dropout at these settings
    slices = component_slices(model, comps)
    return model, slices, set_trainable(model, slices)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="re-run experiment dir with batch_dumps/ and hf_checkpoints/")
    ap.add_argument("--base-model", default="base3b")
    ap.add_argument("--probe-div", required=True)
    ap.add_argument("--probe-traces", required=True)
    ap.add_argument("--probe-tokens", default="decisive", choices=["decisive", "all"])
    ap.add_argument("--probe-groups", default="none", choices=["none", "benchmark"],
                    help="benchmark: also one target per probe benchmark (F_<benchmark>)")
    ap.add_argument("--set-file", required=True)
    ap.add_argument("--set-name", default="top16")
    ap.add_argument("--steps", type=int, nargs=2, help="first and last step (inclusive)")
    ap.add_argument("--checkpoints-only", action="store_true",
                    help="write F and the first-order prediction to the next checkpoint at every kept checkpoint")
    ap.add_argument("--max-rows", type=int, default=0, help="score at most N rows per step (0 = all)")
    ap.add_argument("--max-len", type=int, default=12288, help="skip samples longer than this (tokens)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if not args.checkpoints_only and not args.steps:
        ap.error("--steps is required unless --checkpoints-only")

    run = Path(args.run_dir)
    out = OUT / (run.name + args.tag)
    out.mkdir(parents=True, exist_ok=True)
    kept = {int(re.search(r"(\d+)$", p.name).group(1)): str(p) for p in (run / "hf_checkpoints").glob("global_step_*")
            if (p / "config.json").exists()}
    comps = [Component.parse(c) for c in json.loads(Path(args.set_file).read_text())[args.set_name]]
    probes = build_probes(args.probe_div, args.probe_traces, args.probe_tokens)
    by_group = args.probe_groups == "benchmark"
    base_path = resolve_model(args.base_model)
    groups = {}
    for p in probes:
        groups[p["group"]] = groups.get(p["group"], 0) + len(p["pos"])
    meta_name = "run_meta_checkpoints.json" if args.checkpoints_only else f"run_meta_steps{args.steps[0]}-{args.steps[1]}.json"
    (out / meta_name).write_text(json.dumps({**vars(args), "components": [c.name for c in comps],
                                             "n_probe_problems": len(probes),
                                             "n_probe_tokens": sum(len(p["pos"]) for p in probes),
                                             "probe_tokens_by_group": groups}, indent=1))

    if args.checkpoints_only:
        ks = [0] + sorted(kept)
        path_of = {0: base_path, **kept}
        for i, k in enumerate(ks):
            dst = out / f"ckpt_k{k:05d}.json"
            # redo a record written when k was the last kept checkpoint (it has no prediction to the next one)
            if dst.exists() and ("next_k" in json.loads(dst.read_text()) or i + 1 == len(ks)):
                continue
            t0 = time.time()
            model, slices, params = load_at(path_of[k], comps)
            grads, vals = targets_at(model, probes, params, slices, by_group)
            rec = {"k": k, "path": path_of[k], "F": vals, "grad_norm": {n: float(g.norm()) for n, g in grads.items()},
                   "n_params": int(grads["F"].numel())}
            if i + 1 < len(ks):
                nxt = ks[i + 1]
                lin, dnorm = delta_dot(grads, params, slices, load_named(path_of[nxt], {s.name for s in slices}))
                rec.update({"next_k": nxt, "lin_pred_to_next": lin, "dtheta_norm": dnorm})
            dst.write_text(json.dumps(rec, indent=1))
            print(f"k={k}: F={vals['F']:.4f} " + (f"lin_pred_to_{rec['next_k']}={rec['lin_pred_to_next']['F']:+.4f} "
                                                   f"|dtheta|={rec['dtheta_norm']:.3e} " if "next_k" in rec else "")
                  + f"({time.time() - t0:.0f} s)", flush=True)
            del model, params, grads
            torch.cuda.empty_cache()
        return

    steps = [s for s in range(args.steps[0], args.steps[1] + 1)
             if (run / "batch_dumps" / f"step_{s:05d}.pt").exists() and not (out / f"scores_step{s:05d}.parquet").exists()]
    print(f"{len(steps)} steps pending; kept checkpoints: {sorted(kept)}; probe tokens by group: {groups}", flush=True)

    current_k, model, params, slices, g_t = None, None, None, None, None
    for s in steps:
        k, path = checkpoint_for(s, kept, base_path)
        if k != current_k:
            del model, g_t
            torch.cuda.empty_cache()
            model, slices, params = load_at(path, comps)
            g_t, vals = targets_at(model, probes, params, slices, by_group)
            (out / f"gF_k{k:05d}.json").write_text(json.dumps({"k": k, "path": path, "F": vals,
                                                              "grad_norm": {n: float(g.norm()) for n, g in g_t.items()}}))
            print(f"checkpoint k={k}: F={vals['F']:.4f} |gF|={float(g_t['F'].norm()):.4e} ({g_t['F'].numel()} params)",
                  flush=True)
            current_k = k
        d = torch.load(run / "batch_dumps" / f"step_{s:05d}.pt", weights_only=False)
        n = d["tensors"]["responses"].shape[0]
        rows = range(n) if not args.max_rows else torch.randperm(n, generator=torch.Generator().manual_seed(s))[:args.max_rows].tolist()
        recs, t0 = [], time.time()
        for i in rows:
            ids, n_prompt, adv = unpack_dump_row(d, i)
            rec = {"step": s, "row": i, "checkpoint": k, "n_prompt": n_prompt, "n_response": int(ids.numel() - n_prompt),
                   "adv_mean": float(adv.float().mean()) if adv.numel() else 0.0,
                   **{key: d["non_tensor"][key][i] for key in ("data_source", "uid", "index") if key in d["non_tensor"]}}
            if ids.numel() > args.max_len or adv.numel() == 0 or float(adv.abs().max()) == 0.0:
                val = 0.0 if adv.numel() and float(adv.abs().max()) == 0.0 else None
                sc = {name: val for name in g_t}
            else:
                sc = score_sample_multi(model, params, slices, g_t, ids.cuda(), n_prompt, adv.cuda())
            rec.update({("score" if name == "F" else "score_" + name[2:]): v for name, v in sc.items()})
            recs.append(rec)
        pd.DataFrame(recs).to_parquet(out / f"scores_step{s:05d}.parquet", index=False)
        print(f"step {s}: {len(recs)} rows scored at k={k} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
