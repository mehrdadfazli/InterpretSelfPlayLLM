#!/usr/bin/env python
"""When does each kind of decisive token move? Analysis of stage2_token_dynamics.py output (CPU).

Per token category (latex delimiters / layout / word choice / number; see
outputs/stage2/sets/divergence_tokens_with_category.parquet) and checkpoint: mean logit difference
(AZR's token vs the base's), share of tokens where AZR's token is the argmax, and the share of the
base -> released-AZR gap closed. Onset per category: the breakpoint of a two-segment linear fit to
the mean logit difference over steps 0..200 (least squares over all breakpoints at kept checkpoints,
continuous at the break), with a 95% bootstrap interval over tokens (resampled within category).

Writes outputs/stage2/analysis/token_dynamics_<run>.csv (category x step table) and
token_dynamics_<run>_onsets.csv.

    python scripts/stage2_token_dynamics_analyze.py
"""

import argparse

import numpy as np
import pandas as pd

from stage1.config import STAGE1_OUTPUT

ROOT = STAGE1_OUTPUT.parent / "stage2"


def breakpoint_fit(steps: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    """Continuous two-segment linear fit; returns (break step, slope before, slope after)."""
    best = (None, np.inf, 0.0, 0.0)
    for b in steps[2:-2]:
        X = np.column_stack([np.ones_like(steps, dtype=float), steps, np.clip(steps - b, 0, None)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((X @ coef - y) ** 2).sum())
        if sse < best[1]:
            best = (int(b), sse, float(coef[1]), float(coef[1] + coef[2]))
    return best[0], best[2], best[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default=str(ROOT / "dynamics" / "tokens.parquet"))
    ap.add_argument("--categories", default=str(ROOT / "sets" / "divergence_tokens_with_category.parquet"))
    ap.add_argument("--run", default="azr_coder7b_logged")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    t = pd.read_parquet(a.tokens)
    cat = pd.read_parquet(a.categories, columns=["problem_id", "t", "decisive", "category"])
    cat = cat[cat.decisive].drop(columns="decisive")
    t = t.merge(cat, on=["problem_id", "t"])
    base = t[t.model == "base"].set_index(["problem_id", "t"])
    azr = t[t.model.str.endswith("_released")].set_index(["problem_id", "t"])
    run = t[t.step > 0].copy()
    rows = []
    for c, g in pd.concat([run.assign(category="all"), run]).groupby("category"):
        keys = g[["problem_id", "t"]].drop_duplicates()
        k = pd.MultiIndex.from_frame(keys)
        f0, f1 = base.logit_diff.reindex(k).mean(), azr.logit_diff.reindex(k).mean()
        for s, x in g.groupby("step"):
            rows.append({"category": c, "step": s, "n_tokens": len(x), "logit_diff": x.logit_diff.mean(),
                         "margin": x.margin.mean(), "argmax_azr": x.argmax_azr.mean(),
                         "gap_closed": (x.logit_diff.mean() - f0) / (f1 - f0), "base": f0, "azr": f1})
    tab = pd.DataFrame(rows)
    tab.to_csv(ROOT / "analysis" / f"token_dynamics_{a.run}.csv", index=False)
    print(tab.pivot_table(index="step", columns="category", values="gap_closed").round(2).to_string())
    print(tab.pivot_table(index="step", columns="category", values="argmax_azr").round(2).to_string())

    rng = np.random.default_rng(0)
    ons = []
    full = pd.concat([t[t.model == "base"].assign(step=0), run])
    for c in ["all"] + sorted(cat.category.unique()):
        g = full if c == "all" else full[full.category == c]
        piv = g.pivot_table(index=["problem_id", "t"], columns="step", values="logit_diff")
        steps = piv.columns.to_numpy()
        b, s0, s1 = breakpoint_fit(steps, piv.mean().to_numpy())
        boot = []
        for _ in range(a.n_boot):
            idx = rng.integers(0, len(piv), len(piv))
            boot.append(breakpoint_fit(steps, piv.iloc[idx].mean().to_numpy())[0])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        ons.append({"category": c, "n_tokens": len(piv), "break_step": b, "ci_low": lo, "ci_high": hi,
                    "slope_before_per10": s0 * 10, "slope_after_per10": s1 * 10})
    ons = pd.DataFrame(ons)
    ons.to_csv(ROOT / "analysis" / f"token_dynamics_{a.run}_onsets.csv", index=False)
    print(ons.round(3).to_string())


if __name__ == "__main__":
    main()
