#!/usr/bin/env python
"""Paired analysis of the held-out math evaluations written by stage2_eval_math.py (CPU).

Reads outputs/stage2/eval/<tag>/results.jsonl (one greedy output per held-out problem) and writes

  analysis/eval_heldout_summary.csv   per tag: accuracy (pooled, per benchmark), outcome shares, style
  analysis/eval_heldout_paired.csv    per comparison: discordant problems, McNemar mid-p, paired
                                      bootstrap CI of the accuracy difference and of the share of the
                                      base -> AZR gap (10,000 resamples of problems, stratified by benchmark)

    python scripts/stage2_eval_analyze.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from stage1.config import STAGE1_OUTPUT

ROOT = STAGE1_OUTPUT.parent / "stage2"
EVAL = ROOT / "eval"
OUTCOMES = ("correct", "wrong", "no_answer", "truncated")
# (tag, reference it is compared with)
PAIRS = [("azr", "base"), ("acecoder", "base"), ("azr", "acecoder"),
         ("rerun_step100", "base"), ("rerun_step200", "base"), ("rerun_step200", "azr"),
         ("base_nodollar", "base"), ("azr_noparen", "azr"),
         ("base+azr_mlp13", "base"), ("base+azr_top16", "base"), ("base+azr_neur4096", "base"),
         ("base+azr_mlp_ctrl13", "base"), ("base+azr_mlp_all", "base"), ("base+azr_attn_all", "base"),
         ("base+azr_mlp13", "base+azr_mlp_ctrl13"), ("base+azr_mlp_all", "azr"), ("azr+base_mlp13", "azr")]


def load(tag: str) -> pd.DataFrame:
    rows = [json.loads(x) for x in (EVAL / tag / "results.jsonl").read_text().splitlines() if x.strip()]
    d = pd.DataFrame(rows).drop(columns="text").set_index("problem_id")
    assert d.index.is_unique, tag
    return d


def mcnemar_midp(b: int, c: int) -> float:
    """Two-sided mid-p of the exact McNemar test (Fagerland et al. 2013); b, c = discordant counts."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * binom.cdf(k, n, 0.5) - binom.pmf(k, n, 0.5)))


def main() -> None:
    tags = sorted(p.name for p in EVAL.iterdir() if (p / "results.jsonl").exists())
    data = {t: load(t) for t in tags}
    ids = data["base"].index
    for t in tags:
        assert set(data[t].index) == set(ids), t
        data[t] = data[t].loc[ids]
    bench = data["base"].benchmark.to_numpy()
    summ = []
    for t in tags:
        d = data[t]
        row = {"tag": t, "n": len(d), "acc": d.correct.mean()}
        row |= {f"acc_{b}": d.correct[bench == b].mean() for b in sorted(set(bench))}
        row |= {f"share_{o}": (d.failure_label == o).mean() for o in OUTCOMES}
        row |= {"uses_paren": (d.latex_paren > 0).mean(), "uses_dollar": (d.dollar > 0).mean(),
                "uses_bold": (d.bold > 0).mean(), "mean_tokens": d.n_tokens.mean()}
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(ROOT / "analysis" / "eval_heldout_summary.csv", index=False)

    rng = np.random.default_rng(0)
    strata = [np.flatnonzero(bench == b) for b in sorted(set(bench))]
    boot = np.concatenate([rng.choice(s, size=(10_000, len(s))) for s in strata], axis=1)
    c_base, c_azr = data["base"].correct.to_numpy(float), data["azr"].correct.to_numpy(float)
    gap_boot = c_azr[boot].mean(1) - c_base[boot].mean(1)
    paired = []
    for t, ref in PAIRS:
        if t not in data or ref not in data:
            continue
        x, y = data[t].correct.to_numpy(float), data[ref].correct.to_numpy(float)
        gained, lost = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        diff_boot = x[boot].mean(1) - y[boot].mean(1)
        row = {"tag": t, "reference": ref, "acc": x.mean(), "acc_reference": y.mean(), "diff": x.mean() - y.mean(),
               "diff_lo": np.quantile(diff_boot, 0.025), "diff_hi": np.quantile(diff_boot, 0.975),
               "gained": gained, "lost": lost, "mcnemar_midp": mcnemar_midp(gained, lost)}
        for o in OUTCOMES[1:]:
            row[f"d_share_{o}"] = (data[t].failure_label == o).mean() - (data[ref].failure_label == o).mean()
        if ref == "base":  # share of the base -> AZR accuracy gap
            g = (x[boot].mean(1) - c_base[boot].mean(1)) / gap_boot
            row |= {"gap_share": (x.mean() - c_base.mean()) / (c_azr.mean() - c_base.mean()),
                    "gap_share_lo": np.quantile(g, 0.025), "gap_share_hi": np.quantile(g, 0.975)}
        paired.append(row)
    paired = pd.DataFrame(paired)
    paired.to_csv(ROOT / "analysis" / "eval_heldout_paired.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", lambda v: f"{v:.3f}")
    print(summ.to_string(index=False))
    print()
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
