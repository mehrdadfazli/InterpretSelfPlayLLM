#!/usr/bin/env python
"""MDA score with EK-FAC curvature at one kept checkpoint (2 GPUs).

At theta_k: fit EK-FAC on the component subspace from logged rollouts of steps k+1..k+10
(src/stage2/ekfac.py: Fisher with sampled labels at the response positions), compute
v = H^-1 grad F, then score every logged sample of those steps against both grad F (H = I, the
score of stage2_attribution.py) and v (MDA, Chen et al. 2026, Eq. 2):

  score        = <grad F,        -grad L_i>
  score_ekfac  = <H^-1 grad F,   -grad L_i>

Output: outputs/stage2/attribution/<run><tag>_ekfac/scores_stepXXXXX.parquet (same columns as
stage2_attribution.py plus score_ekfac), ekfac_k<k>.json (spectra, damping, timing, cos(grad F, v)).

    python scripts/stage2_ekfac.py --run-dir /scratch/$USER/azr_rerun/azr_coder7b_logged --k 80 --base-model base \
        --probe-div outputs/stage1/divergence_tokens.parquet --probe-traces outputs/stage1/step3_traces.jsonl \
        --probe-tokens decisive --set-file SETS.json --set-name top16 --tag _math7b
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

from stage1.step3 import resolve_model
from stage2.attribution import (component_slices, grad_target, long_dot, score_sample_multi, set_trainable,
                                unpack_dump_row, zero_grads)
from stage2.ekfac import EKFAC, Capture, blocks_from_slices, fisher_backward
from stage2.patching import Component

_spec = importlib.util.spec_from_file_location("attr", Path(__file__).with_name("stage2_attribution.py"))
_attr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_attr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--base-model", default="base")
    ap.add_argument("--probe-div", required=True)
    ap.add_argument("--probe-traces", required=True)
    ap.add_argument("--probe-tokens", default="decisive", choices=["decisive", "all"])
    ap.add_argument("--set-file", required=True)
    ap.add_argument("--set-name", default="top16")
    ap.add_argument("--n-fit", type=int, default=512, help="logged rollouts per EK-FAC pass")
    ap.add_argument("--max-fit-len", type=int, default=4096)
    ap.add_argument("--max-len", type=int, default=10240)
    ap.add_argument("--max-rows", type=int, default=0, help="score only this many rows per step (pilot)")
    ap.add_argument("--n-steps", type=int, default=10, help="score steps k+1 .. k+n")
    ap.add_argument("--damping-alpha", type=float, default=0.1)
    ap.add_argument("--damping-min", type=float, default=1e-5)
    ap.add_argument("--factor-budgets-gb", type=float, nargs="*", default=[58, 18],
                    help="EK-FAC memory per device: the other GPUs first, the model's GPU last")
    ap.add_argument("--eigh-dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    run = Path(a.run_dir)
    out = _attr.OUT / (run.name + a.tag + "_ekfac")
    out.mkdir(parents=True, exist_ok=True)
    steps = [s for s in range(a.k + 1, a.k + a.n_steps + 1) if (run / "batch_dumps" / f"step_{s:05d}.pt").exists()]
    pending = [s for s in steps if not (out / f"scores_step{s:05d}.parquet").exists()]
    if not pending:
        print("nothing to do")
        return
    path = resolve_model(a.base_model) if a.k == 0 else str(run / "hf_checkpoints" / f"global_step_{a.k}")
    comps = [Component.parse(c) for c in json.loads(Path(a.set_file).read_text())[a.set_name]]
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda:0",
                                                 attn_implementation="sdpa")
    model.config.use_cache = False
    model.train()
    slices = component_slices(model, comps)
    params = set_trainable(model, slices)
    blocks = blocks_from_slices(model, slices)
    n_gpu = torch.cuda.device_count()
    devices = [f"cuda:{i}" for i in range(1, n_gpu)] + ["cuda:0"]
    budgets = (a.factor_budgets_gb + [a.factor_budgets_gb[-1]] * len(devices))[:len(devices)] if n_gpu > 1 else [60.0]
    ek = EKFAC(blocks, devices, budgets, a.damping_alpha, a.damping_min)
    print(f"k={a.k}: {len(blocks)} blocks, {sum(b.nbytes() for b in blocks) / 2 ** 30:.1f} GB of factors on "
          f"{dict(pd.Series(ek.dev).value_counts())}", flush=True)

    dumps = {s: torch.load(run / "batch_dumps" / f"step_{s:05d}.pt", weights_only=False) for s in steps}
    rng = np.random.default_rng(a.seed)
    pool = [(s, i) for s in steps for i in range(dumps[s]["tensors"]["responses"].shape[0])]
    fit_rows = []
    for j in rng.permutation(len(pool)):
        s, i = pool[j]
        ids, n_prompt, _ = unpack_dump_row(dumps[s], i)
        if n_prompt < ids.numel() <= a.max_fit_len:
            fit_rows.append((ids, n_prompt))
        if len(fit_rows) == a.n_fit:
            break
    cap = Capture(model, [b.module for b in blocks])
    gen = torch.Generator().manual_seed(a.seed)
    timing = {}
    for name, add in (("factors", ek.add_factors), ("lambda", ek.add_lambda)):
        t0 = time.time()
        for j, (ids, n_prompt) in enumerate(fit_rows):
            fisher_backward(model, ids.cuda(0), n_prompt, generator=gen)
            add(cap)
            cap.clear()
            zero_grads(params)
            if j in (0, 9, 99) or (j + 1) % 100 == 0:
                print(f"  {name}: {j + 1}/{len(fit_rows)} sequences, {time.time() - t0:.0f} s", flush=True)
        timing[name] = time.time() - t0
        if name == "factors":
            torch.cuda.empty_cache()
            t0 = time.time()
            ek.eigendecompose(getattr(torch, a.eigh_dtype))
            timing["eigh"] = time.time() - t0
            print(f"  eigendecompositions: {timing['eigh']:.0f} s", flush=True)
    ek.finish_lambda()
    cap.remove()
    torch.cuda.empty_cache()

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    probes = _attr.build_probes(a.probe_div, a.probe_traces, a.probe_tokens)
    g_f, f0 = grad_target(model, probes, params, slices)
    v = ek.ihvp(g_f)
    summ, n_tok = ek.summary(), ek.n_tok
    ek.free()
    del ek
    torch.cuda.empty_cache()
    cos = long_dot(g_f, v) / (float(g_f.double().norm()) * float(v.double().norm()))
    per_block = []
    for b, srow in zip(blocks, summ):
        sl = slice(b.w_off, b.w_off + b.out_dim * b.in_dim)
        gb, vb = g_f[sl].double(), v[sl].double()
        per_block.append({**srow, "grad_norm": float(gb.norm()), "ihvp_norm": float(vb.norm()),
                          "cos": float(gb @ vb) / (float(gb.norm()) * float(vb.norm()) + 1e-300)})
    (out / f"ekfac_k{a.k:05d}.json").write_text(json.dumps(
        {"k": a.k, "path": path, "F": f0, "n_fit": len(fit_rows), "n_tokens": n_tok, "damping_alpha": a.damping_alpha,
         "damping_min": a.damping_min, "seed": a.seed, "cos_gradF_ihvp": cos, "timing_s": timing, "blocks": per_block},
        indent=1, default=str))
    print(f"F={f0:.4f} cos(grad F, H^-1 grad F)={cos:.4f}; clamped fraction max "
          f"{max(r['frac_clamped'] for r in summ):.3f}; timing {timing}", flush=True)

    targets = {"F": g_f, "F_ekfac": v}
    for s in pending:
        d = dumps[s]
        n = d["tensors"]["responses"].shape[0]
        rows = range(n) if not a.max_rows else torch.randperm(n, generator=torch.Generator().manual_seed(s))[:a.max_rows].tolist()
        recs, t0 = [], time.time()
        for i in rows:
            ids, n_prompt, adv = unpack_dump_row(d, i)
            rec = {"step": s, "row": i, "checkpoint": a.k, "n_prompt": n_prompt, "n_response": int(ids.numel() - n_prompt),
                   "adv_mean": float(adv.float().mean()) if adv.numel() else 0.0,
                   **{key: d["non_tensor"][key][i] for key in ("data_source", "uid", "index") if key in d["non_tensor"]}}
            if ids.numel() > a.max_len or adv.numel() == 0 or float(adv.abs().max()) == 0.0:
                val = 0.0 if adv.numel() and float(adv.abs().max()) == 0.0 else None
                sc = {name: val for name in targets}
            else:
                sc = score_sample_multi(model, params, slices, targets, ids.cuda(0), n_prompt, adv.cuda(0))
            rec.update({("score" if name == "F" else "score_" + name[2:]): val for name, val in sc.items()})
            recs.append(rec)
        pd.DataFrame(recs).to_parquet(out / f"scores_step{s:05d}.parquet", index=False)
        print(f"step {s}: {len(recs)} rows scored in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
