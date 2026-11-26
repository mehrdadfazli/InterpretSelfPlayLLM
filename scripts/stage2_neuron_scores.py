#!/usr/bin/env python
"""Neuron-level AtP scores for every MLP hidden unit, source -> target (GPU).

Per problem in scope: one source forward (MLP hidden activations of every layer), one target forward
with a graph from the input embeddings, and one backward per token set of the summed logit difference
l[y_t] - l[b_t] (AZR's token vs the base's) to every layer's MLP output. Token sets: decisive; both
continuation branches correct; both branches wrong (src/stage2/runio.py token_masks). The score
formula is in src/stage2/neurons.py. Also stores a readout-free baseline score: the size of each
neuron's contribution change, summed over positions (dnorm).

AtP is only used to rank neurons; every reported effect comes from patching (stage2_patch.py with
the sets from stage2_neuron_sets.py).

Output: outputs/stage2/neurons/<target>_from_<source><tag>/<scope>/scores/<problem>.npz with
atp_<token set> and dnorm (float32 [n_layers, d_mlp]), n_<token set> (token counts), problem_id,
and logit_diff (the target's clean logit differences at the read positions). Resumable per problem.

    python scripts/stage2_neuron_scores.py --source azr                       # math, decisive scope
    python scripts/stage2_neuron_scores.py --source azr --tag _code \\
        --div outputs/stage2/code/code_divergence.parquet --traces outputs/stage2/code/code_traces.jsonl
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from stage1.step3 import DIVERGENCE_PATH, file_key, resolve_model
from stage2.neurons import atp_scores, capture_mlp_acts, delta_norms, mlp_shape
from stage2.runio import (DEVICE, LABEL_COLUMNS, STAGE2_OUTPUT, device_name, load_model, problem_inputs,
                          scope_rows, token_masks, trace_map)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="base", help="registered model name or checkpoint path")
    parser.add_argument("--source", required=True, help="registered model name or checkpoint path")
    parser.add_argument("--scope", default="decisive", choices=["decisive", "candidates"])
    parser.add_argument("--div", default=str(DIVERGENCE_PATH), help="divergence-token parquet")
    parser.add_argument("--traces", help="traces jsonl (default: Stage 1 step3_traces.jsonl)")
    parser.add_argument("--tag", default="", help="suffix for the output folder, e.g. _code")
    parser.add_argument("--problems", nargs="*")
    parser.add_argument("--limit", type=int, help="first N problems only (pilot)")
    args = parser.parse_args()

    rows = scope_rows(args.scope, Path(args.div), extra_columns=LABEL_COLUMNS)
    traces = trace_map(args.traces)
    problems = sorted(rows.problem_id.unique())
    if args.problems:
        problems = [p for p in problems if p in set(args.problems)]
    if args.limit:
        problems = problems[:args.limit]

    label = lambda m: Path(m).name if "/" in m else m  # noqa: E731
    out_dir = STAGE2_OUTPUT / "neurons" / f"{label(args.target)}_from_{label(args.source)}{args.tag}" / args.scope / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = [p for p in problems if not (out_dir / f"{file_key(p)}.npz").exists()]
    print(f"{out_dir}: {len(pending)} of {len(problems)} problems pending", flush=True)
    if not pending:
        return

    target, source = load_model(args.target), load_model(args.source)
    n_layers, d_model, d_mlp = mlp_shape(target)
    w_tgt = target.lm_head.weight.float()
    src_w = [layer.mlp.down_proj.weight for layer in source.model.layers]
    meta = {"div": args.div, "traces": args.traces or "stage1", "target": args.target, "source": args.source,
            "scope": args.scope, "target_path": resolve_model(args.target), "source_path": resolve_model(args.source),
            "n_layers": n_layers, "d_model": d_model, "d_mlp": d_mlp, "metric": "sum of logit_diff over the token set",
            "dtype": "bfloat16 models, fp32 scores", "torch": torch.__version__, "gpu": device_name()}
    (out_dir.parent / "scores_meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    for pid in pending:
        start = time.time()
        sub = rows[rows.problem_id == pid]
        ids, pos, y, alt = problem_inputs(traces[pid], sub)
        masks_np = token_masks(sub)
        masks = {k: torch.tensor(v, device=DEVICE) for k, v in masks_np.items()}
        src_acts = capture_mlp_acts(source, ids)
        scores, tgt_acts = atp_scores(target, src_acts, src_w, ids, pos, y, alt, masks, w_tgt)
        dn = delta_norms(target, src_acts, tgt_acts, src_w)
        with torch.no_grad():
            h = target.model(input_ids=ids, use_cache=False).last_hidden_state[0, pos].float()
            logit_diff = (h * (w_tgt[y] - w_tgt[alt])).sum(-1).cpu().numpy()
        del src_acts, tgt_acts
        tmp = out_dir / f"{file_key(pid)}.tmp.npz"
        np.savez(tmp, problem_id=np.array(pid), dnorm=dn, logit_diff=logit_diff, t=sub.t.to_numpy(),
                 **{f"atp_{k}": v for k, v in scores.items()},
                 **{f"n_{k}": np.int64(m.sum()) for k, m in masks_np.items()})
        tmp.replace(out_dir / f"{file_key(pid)}.npz")
        n_tok = " ".join(f"{k}={int(m.sum())}" for k, m in masks_np.items())
        print(f"{pid}: T_in={ids.shape[1]} {n_tok} atp_decisive_sum={scores['decisive'].sum():.3f} "
              f"{time.time() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
