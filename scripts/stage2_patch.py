#!/usr/bin/env python
"""Stage 2: cross-model activation patching on the Stage 1 divergence tokens.

Teacher-forces AZR's Stage 1 traces (exact saved token ids) through a target model, patching
components from a source model run on the same tokens (src/stage2/patching.py), and reads the
margin m_t = l[y_t] - max_{v != y_t} l[v] and the logit difference l[y_t] - l[base_token] at the
divergence-token positions with the target's final norm and fp32 lm_head.

Each trace is cut right after the last position read (logits are causal), so a full sweep is cheap.

Scopes (which problems and which positions are read):
  decisive    95 problems with a decisive token; read every candidate up to the last decisive one
  candidates  150 problems with any candidate; read all 1,044 candidates

Modes:
  sets   named component sets, one batch row each. --sets sanity (built in): none, all components,
         all heads, all MLPs, and the 28 single-layer blocks. Or --sets FILE.json {name: [components]}.
         Or --sets FILE.npz: neuron sets from stage2_neuron_sets.py (MLP hidden units, optionally with
         components), described by FILE.manifest.json.
  sweep  every single component (28 x 28 heads + 28 MLPs = 812), --batch rows per forward pass.

Output: one parquet per problem in outputs/stage2/<target>_from_<source>/<scope>/<mode-name>/ with
columns problem_id, t, patch, margin, logit_diff. Resumable per problem. The unpatched target row
("none") and the clean source readout ("source_clean", the source's own lm_head) are always written.

    python scripts/stage2_patch.py --source azr --mode sets --sets sanity
    python scripts/stage2_patch.py --source azr --mode sweep
    python scripts/stage2_patch.py --source acecoder --mode sweep
    python scripts/stage2_patch.py --target azr --source base --mode sets --sets FILE.json  # reverse
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from stage1.step3 import DIVERGENCE_PATH, file_key, load_traces, resolve_model
from stage2.neurons import load_neuron_sets, set_summary
from stage2.patching import Component, PatchSet, all_components, cache_source, model_dims, run_patched
from stage2.runio import DEVICE, STAGE2_OUTPUT, device_name, load_model, scope_rows


def sanity_sets(n_layers: int, n_heads: int) -> dict[str, frozenset]:
    comps = all_components(n_layers, n_heads)
    sets = {
        "all": frozenset(comps),
        "heads": frozenset(c for c in comps if not c.is_mlp),
        "mlps": frozenset(c for c in comps if c.is_mlp),
    }
    for layer in range(n_layers):
        sets[f"layer:{layer}"] = frozenset(c for c in comps if c.layer == layer)
    return sets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="base", help="registered model name or checkpoint path")
    parser.add_argument("--source", required=True, help="registered model name or checkpoint path")
    parser.add_argument("--scope", default="decisive", choices=["decisive", "candidates"])
    parser.add_argument("--mode", required=True, choices=["sets", "sweep"])
    parser.add_argument("--sets", default="sanity", help="'sanity' or a JSON file {name: [component names]}")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--problems", nargs="*")
    parser.add_argument("--limit", type=int, help="first N problems only (pilot)")
    parser.add_argument("--div", default=str(DIVERGENCE_PATH), help="divergence-token parquet")
    parser.add_argument("--traces", help="traces jsonl (default: Stage 1 step3_traces.jsonl)")
    parser.add_argument("--tag", default="", help="suffix for the output folder, e.g. _code")
    args = parser.parse_args()

    rows = scope_rows(args.scope, Path(args.div))
    if args.traces:
        trace_list = [json.loads(x) for x in Path(args.traces).read_text().splitlines() if x.strip()]
    else:
        trace_list = load_traces()
    traces = {t["problem_id"]: t for t in trace_list}
    problems = sorted(rows.problem_id.unique())
    if args.problems:
        problems = [p for p in problems if p in set(args.problems)]
    if args.limit:
        problems = problems[:args.limit]

    run_name = "sweep" if args.mode == "sweep" else Path(args.sets).stem
    label = lambda m: Path(m).name if "/" in m else m  # noqa: E731
    out_dir = STAGE2_OUTPUT / f"{label(args.target)}_from_{label(args.source)}{args.tag}" / args.scope / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = [p for p in problems if not (out_dir / f"{file_key(p)}.parquet").exists()]
    print(f"{out_dir}: {len(pending)} of {len(problems)} problems pending", flush=True)
    if not pending:
        return

    target, source = load_model(args.target), load_model(args.source)
    n_layers, n_heads, _ = model_dims(target)
    w_tgt = target.lm_head.weight.float()
    w_src = source.lm_head.weight.float()
    if args.mode == "sweep":
        named = [(c.name, frozenset({c})) for c in all_components(n_layers, n_heads)]
    elif args.sets == "sanity":
        named = list(sanity_sets(n_layers, n_heads).items())
    elif args.sets.endswith(".npz"):
        named = load_neuron_sets(args.sets, target.config.intermediate_size, device=DEVICE)
    else:
        spec = json.loads(Path(args.sets).read_text())
        named = [(name, frozenset(Component.parse(c) for c in comps)) for name, comps in spec.items()]
    (out_dir / "patch_sets.json").write_text(json.dumps({name: set_summary(s) for name, s in named}, indent=1) + "\n")
    neuron_layers = sorted({l for _, s in named if isinstance(s, PatchSet) for l in s.neurons})

    meta = {"div": args.div, "traces": args.traces or "stage1", "target": args.target, "source": args.source, "scope": args.scope, "mode": args.mode,
            "sets": args.sets, "batch": args.batch, "n_patch_sets": len(named),
            "target_path": resolve_model(args.target), "source_path": resolve_model(args.source),
            "dtype": "bfloat16", "lm_head_dtype": "float32", "attn_implementation": "sdpa",
            "torch": torch.__version__, "gpu": device_name()}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    for pid in pending:
        start = time.time()
        trace, sub = traces[pid], rows[rows.problem_id == pid]
        prompt, output = trace["prompt_token_ids"], trace["output_token_ids"]
        t_max = int(sub.t.max())
        ids = torch.tensor([prompt + output[:t_max]], device=DEVICE)
        pos = torch.tensor((len(prompt) + sub.t.values - 1).tolist(), device=DEVICE)
        y = torch.tensor(sub.y_t.values.tolist(), device=DEVICE)
        assert all(output[t] == yt for t, yt in zip(sub.t.values, sub.y_t.values))
        alt = torch.tensor(sub.base_token.values.tolist(), device=DEVICE)

        cache = cache_source(source, ids, neuron_layers)
        results = []

        def record(name, out, i):
            results.append(pd.DataFrame({"problem_id": pid, "t": sub.t.values, "patch": name,
                                         "margin": out["margin"][i].cpu().numpy(),
                                         "logit_diff": out["logit_diff"][i].cpu().numpy()}))

        src_clean = run_patched(source, None, ids, [frozenset()], pos, y, alt, w_src)
        record("source_clean", src_clean, 0)
        # Every target forward uses the same batch shape (unpatched rows pad the last chunk), so the
        # bf16 kernels -- and hence rounding -- are identical for "none" and every patched row.
        base_out = run_patched(target, cache, ids, [frozenset()] * args.batch, pos, y, alt, w_tgt)
        record("none", base_out, 0)
        for b in range(0, len(named), args.batch):
            chunk = named[b:b + args.batch]
            sets = [s for _, s in chunk] + [frozenset()] * (args.batch - len(chunk))
            out = run_patched(target, cache, ids, sets, pos, y, alt, w_tgt)
            for i, (name, _) in enumerate(chunk):
                record(name, out, i)
        del cache
        df = pd.concat(results, ignore_index=True)
        tmp = out_dir / f"{file_key(pid)}.parquet.tmp"
        df.to_parquet(tmp, index=False)
        tmp.replace(out_dir / f"{file_key(pid)}.parquet")
        print(f"{pid}: T_in={ids.shape[1]} positions={len(sub)} sets={len(named)} "
              f"{time.time() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
