#!/usr/bin/env python
"""Build top-k component sets and layer-matched random controls from a sweep ranking.

Reads outputs/stage2/analysis/<pair>_<scope>_sweep.csv (metric=margin, tokens=--tokens), ranks
single components by recovery, and writes a JSON {name: [component names]} for
scripts/stage2_patch.py --mode sets --sets FILE:

  top{k}         the k highest-recovery components
  randkind{k}_{i}  i = 0..n_random-1: same number of MLPs and heads as top{k}, drawn uniformly from
                   all layers (excluding the top{k} members)
  randband{k}_{i}  same, but each replacement comes from within +-BAND layers of the component it
                   replaces (excluding the top{k} members). Note: matching on the exact layer is not
                   a control for MLPs (one per layer), so it is not used.

Also writes <out>.diagnostics.csv (stage2.analysis.control_diagnostics: distinct draws, band widening,
p-value floor, `valid`) and warns about controls that are nearly forced draws. The draws themselves
are unchanged by this check, so existing set files stay reproducible.

    python scripts/stage2_make_sets.py --source azr --ks 1 2 4 8 16 32 64 --n-random 100
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage1.step3 import DIVERGENCE_PATH
from stage2.analysis import control_diagnostics
from stage2.patching import Component, all_components

ROOT = DIVERGENCE_PATH.parents[1] / "stage2"


def matched_random(top: list[Component], pool: list[Component], rng, band: int | None) -> list[Component]:
    """Replace each top component by a random one of the same kind (any layer, or within +-band)."""
    excluded, out = set(top), []
    for c in top:
        width = band
        while True:  # widen the band until a candidate exists (top-k can fill whole layer ranges)
            cands = [x for x in pool if x.is_mlp == c.is_mlp and x not in excluded and x not in out
                     and (width is None or abs(x.layer - c.layer) <= width)]
            if cands or width is None:
                break
            width += 1
        out.append(cands[rng.integers(len(cands))])
    return sorted(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="base")
    parser.add_argument("--source", default="azr")
    parser.add_argument("--scope", default="decisive")
    parser.add_argument("--tokens", default="decisive")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--n-random", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--band", type=int, default=2)
    parser.add_argument("--out")
    parser.add_argument("--tag", default="", help="patch output folder suffix, as given to stage2_analyze.py")
    args = parser.parse_args()

    pair = f"{args.target}_from_{args.source}{args.tag}"
    tab = pd.read_csv(ROOT / "analysis" / f"{pair}_{args.scope}_sweep.csv")
    tab = tab[(tab.metric == "margin") & (tab.tokens == args.tokens)].sort_values("recovery", ascending=False)
    ranked = [Component.parse(p) for p in tab.patch]
    n_layers = max(c.layer for c in ranked) + 1
    n_heads = max(c.head for c in ranked) + 1
    pool = all_components(n_layers, n_heads)
    rng = np.random.default_rng(args.seed)
    sets = {}
    for k in args.ks:
        top = sorted(ranked[:k])
        sets[f"top{k}"] = [c.name for c in top]
        n_mlp = sum(c.is_mlp for c in top)
        if n_mlp > n_layers - n_mlp or (k - n_mlp) > n_layers * n_heads - (k - n_mlp):
            print(f"k={k}: {n_mlp} of {n_layers} MLPs are in the top set; no disjoint control possible, top set only")
            continue
        for i in range(args.n_random):
            sets[f"randkind{k}_{i}"] = [c.name for c in matched_random(top, pool, rng, None)]
            sets[f"randband{k}_{i}"] = [c.name for c in matched_random(top, pool, rng, args.band)]
    out = args.out or ROOT / "sets" / f"{pair}_{args.scope}_{args.tokens}_topk_controls.json"
    out = Path(out) if str(out).startswith("/") else ROOT / "sets" / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(sets, f, indent=1)
    print(f"wrote {len(sets)} sets to {out}")
    diag = control_diagnostics(sets, n_layers, band=args.band)
    if len(diag):
        diag.to_csv(Path(str(out)[:-len(".json")] + ".diagnostics.csv"), index=False)
        for _, r in diag[~diag.valid].iterrows():
            print(f"WARNING k={r.k} {r.control}: not a usable control ({r.n_distinct_mlp_subsets} distinct MLP subsets "
                  f"in {r.n_draws} draws, {r.draws_with_last_mlp} with the last layer's MLP)")


if __name__ == "__main__":
    main()
