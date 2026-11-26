#!/usr/bin/env python
"""Summarize the sampled token effect (stage2_sampled_effect.py) by token set (CPU).

effect = p_correct(base continues from AZR's token) - p_correct(base continues from its own argmax),
k samples per branch. Sets: decisive (greedy AZR branch right, base branch wrong), confirmed but not
decisive, reverse (greedy AZR branch wrong, base branch right). Writes
outputs/stage2/analysis/sampled_effect_{tokens,summary}.csv.
"""

import numpy as np
import pandas as pd

from stage1.step3 import DIVERGENCE_PATH
from stage2.analysis import sampled_effects

ROOT = DIVERGENCE_PATH.parents[1] / "stage2"
EFFECT_MIN = 0.25


def boot_mean(df: pd.DataFrame, col: str, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    by = df.groupby("problem_id")[col].agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(by), np.full(len(by), 1 / len(by)), size=n)
    est = (w @ by["sum"].to_numpy()) / (w @ by["size"].to_numpy())
    return float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def main() -> None:
    eff = sampled_effects(ROOT / "sampled_effect" / "results.jsonl")
    div = pd.read_parquet(DIVERGENCE_PATH, columns=["problem_id", "t", "decisive", "benchmark", "y_t_str", "base_token_str"])
    eff = eff.merge(div, on=["problem_id", "t"], how="left")
    eff["group"] = np.where(eff.decisive, "decisive",
                            np.where(eff.set == "confirmed", "confirmed_not_decisive", "reverse"))
    out = ROOT / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    eff.to_csv(out / "sampled_effect_tokens.csv", index=False)
    rows = []
    for g, sub in [("all", eff)] + list(eff.groupby("group")):
        lo, hi = boot_mean(sub, "effect")
        rows.append({"group": g, "n_tokens": len(sub), "n_problems": sub.problem_id.nunique(),
                     "mean_p_azr_branch": sub.p_azr_branch.mean(), "mean_p_base_branch": sub.p_base_branch.mean(),
                     "mean_effect": sub.effect.mean(), "ci_low": lo, "ci_high": hi,
                     f"share_effect_ge_{EFFECT_MIN}": (sub.effect >= EFFECT_MIN).mean(),
                     "share_effect_le_minus": (sub.effect <= -EFFECT_MIN).mean()})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "sampled_effect_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
