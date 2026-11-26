#!/usr/bin/env python
"""Top-k component sets vs kind-matched random sets (any layer, or within +-2 layers) (CPU).

Reads a sets run (stage2_patch.py --mode sets --sets <topk json>) and the matching sanity run, and
for each k reports the top-k set's recovery (share of the all-component patch, proposal Eq. 2 /
Eq. 4 for the reverse direction), the random sets' mean and 95% range, and an empirical p-value
(1 + #random >= top) / (1 + n_random). Token sets: decisive, decisive_sampled (if available).
Each control row also carries the draw diagnostics of stage2.analysis.control_diagnostics (distinct
sets, band widening, p-value floor over distinct sets, `valid`): a control flagged invalid is a
nearly forced draw and must not be read as a comparison.

    python scripts/stage2_topk_analyze.py --target base --source azr     # sufficiency
    python scripts/stage2_topk_analyze.py --target azr --source base     # necessity (reverse)
"""

import argparse
import json

import numpy as np
import pandas as pd

from stage1.step3 import DIVERGENCE_PATH, resolve_model
from stage2.analysis import control_diagnostics, deltas, load_run, sampled_effects

ROOT = DIVERGENCE_PATH.parents[1] / "stage2"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="base")
    parser.add_argument("--source", default="azr")
    parser.add_argument("--scope", default="decisive")
    parser.add_argument("--sets-name", default="base_from_azr_decisive_decisive_topk_controls")
    args = parser.parse_args()
    pair = f"{args.target}_from_{args.source}"
    run = load_run(ROOT / pair / args.scope / args.sets_name)
    sanity = load_run(ROOT / pair / args.scope / "sanity")
    div = pd.read_parquet(DIVERGENCE_PATH, columns=["problem_id", "t", "decisive"]).set_index(["problem_id", "t"])
    token_sets = {"decisive": div.index[div.decisive]}
    eff_path = ROOT / "sampled_effect" / "results.jsonl"
    if eff_path.exists():
        eff = sampled_effects(eff_path).set_index(["problem_id", "t"])
        token_sets["decisive_sampled"] = token_sets["decisive"].intersection(eff.index[eff.effect >= 0.25])

    rows = []
    for metric in ("margin", "logit_diff"):
        d = deltas(run[run.patch != "source_clean"], metric)
        d_all = deltas(sanity, metric)["all"]
        for tname, idx in token_sets.items():
            idx = idx.intersection(d.index).intersection(d_all.index)
            rec = d.loc[idx].sum() / d_all.loc[idx].sum()
            ks = sorted({int(c[3:]) for c in rec.index if c.startswith("top")})
            groups = sorted({c.split("_")[0].rstrip("0123456789") for c in rec.index if c.startswith("rand")})
            for k in ks:
                top = rec[f"top{k}"]
                for g in groups:
                    rand = rec[[c for c in rec.index if c.startswith(f"{g}{k}_")]].to_numpy()
                    if not len(rand):
                        continue
                    rows.append({"metric": metric, "tokens": tname, "n_tokens": len(idx), "k": k,
                                 "control": g, "top_recovery": top, "rand_mean": rand.mean(),
                                 "rand_q025": np.quantile(rand, 0.025), "rand_q975": np.quantile(rand, 0.975),
                                 "rand_max": rand.max(), "n_random": len(rand),
                                 "p_empirical": (1 + (rand >= top).sum()) / (1 + len(rand))})
    tab = pd.DataFrame(rows)
    sets_file = ROOT / "sets" / f"{args.sets_name}.json"
    if sets_file.exists() and len(tab):
        from transformers import AutoConfig
        n_layers = AutoConfig.from_pretrained(resolve_model(args.target)).num_hidden_layers
        diag = control_diagnostics(json.loads(sets_file.read_text()), n_layers)
        tab = tab.merge(diag.drop(columns="n_draws"), on=["k", "control"], how="left")
    out = ROOT / "analysis" / f"{pair}_{args.scope}_{args.sets_name.split('_')[-1]}.csv"
    tab.to_csv(out, index=False)
    print(tab[tab.metric == "margin"].round(3).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
