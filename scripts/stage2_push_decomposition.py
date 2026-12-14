#!/usr/bin/env python
"""Which logged rollouts push the math readout F, and through what: reward contrast and content (CPU).

Each rollout's attribution score factors exactly as
    score_i = adv_i * n_i * c_i
(adv_i: its advantage, constant over the response in this run; n_i: response tokens; c_i: the mean
per-token alignment of its own tokens with grad F at the scoring checkpoint, c_i > 0 meaning
"reinforcing this response would raise F"). The run whitens advantages over the response tokens of
each task's batch separately (REINFORCE++ in AZR's per-task _compute_batch), so per step and task
sum_i n_i adv_i = 0 and the task's summed score is a pure token-weighted contrast:
    sum_i score_i = sum_i n_i adv_i (c_i - cbar),   cbar = token-weighted mean c of that task and step.
A task pushes F only to the extent that its rewarded responses' tokens are more aligned than its
penalized responses' tokens; its share of the batch does not matter. For the solver tasks the
advantage is a function of the outcome (correct / wrong / format failure), so the contrast splits
exactly into per-outcome contributions.

Writes to outputs/stage2/analysis/:
  push_<run>_outcomes.csv   window x task x outcome: contribution to the summed score, rows, tokens
  push_<run>_features.csv   window x task x outcome subset: Spearman of each response feature (per 100
                            tokens) with c z-scored within task and step (removes the checkpoint's
                            overall level and the drift between steps of one checkpoint)
  push_<run>_style.csv      per 10-step bin and role: mean feature rates (what the policy writes)

    python scripts/stage2_push_decomposition.py --features outputs/stage2/analysis/sample_features_azr_coder7b_logged.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from stage1.config import STAGE1_OUTPUT

TEXT = ["latex_inline", "latex_display", "dollar", "bold", "backtick", "fence", "step_lines", "numbered_lines",
        "bullet_lines", "header_lines", "w_i", "w_we", "w_lets", "w_determine", "w_find", "w_solve", "w_consider",
        "w_verify", "w_therefore", "w_code_snippet", "digits", "arith_exprs", "equals", "tok_azr", "tok_base"]
PROG = ["prog_arith", "prog_str", "prog_dict", "prog_sum", "prog_sort", "prog_loop"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--windows", nargs="*", default=["1-70", "71-130", "131-200"])
    a = ap.parse_args()
    run = Path(a.features).stem.replace("sample_features_", "")
    out = STAGE1_OUTPUT.parent / "stage2" / "analysis"
    f = pd.read_parquet(a.features)
    f = f[f.c.notna()].copy()
    edges = [0] + [int(w.split("-")[1]) for w in a.windows]
    f["window"] = pd.cut(f.step, edges, labels=a.windows).astype(str)
    g = f.groupby(["step", "data_source"])
    f["cbar"] = g.apply(lambda x: (x.n_response * x.c).sum() / x.n_response.sum()).reindex(
        pd.MultiIndex.from_frame(f[["step", "data_source"]])).to_numpy()
    f["contrib"] = f.n_response * f.adv_mean * (f.c - f.cbar)
    resid = float((f.contrib.sum() - f.score.sum()) / f.score.abs().sum())
    print(f"check: sum of contributions vs sum of scores, relative difference {resid:.2e}")

    oc = f.groupby(["window", "data_source", "outcome"]).agg(contribution=("contrib", "sum"), rows=("contrib", "size"),
                                                             tokens=("n_response", "sum"), adv=("adv_mean", "mean"),
                                                             mean_len=("n_response", "mean")).reset_index()
    tot = oc.groupby("window").contribution.transform("sum")
    oc["share_of_window"] = oc.contribution / tot
    oc.to_csv(out / f"push_{run}_outcomes.csv", index=False)
    print("\n== contribution to the summed score (1e3) and share of the window's total")
    p = oc.pivot_table(index=["data_source", "outcome"], columns="window", values=["contribution", "share_of_window"])
    print((p["contribution"] / 1e3).round(0).join(p["share_of_window"].round(2), rsuffix=" share").to_string())

    # what predicts content alignment, within task and step
    f["cz"] = f.groupby(["step", "data_source"]).c.transform(lambda x: (x - x.mean()) / (x.std() + 1e-12))
    rates = f[TEXT].div(f.n_response.clip(lower=1), axis=0) * 100
    rates.columns = [c + "_r" for c in TEXT]
    f = pd.concat([f, rates], axis=1)
    f["log_len"] = np.log(f.n_response.clip(lower=1))
    feats = list(rates.columns) + PROG + ["log_len"]
    rows = []
    for (win, ds), x in f.groupby(["window", "data_source"]):
        for sub in ("all", "correct", "wrong", "valid"):
            y = x if sub == "all" else x[x.outcome == sub]
            if len(y) < 100:
                continue
            for c in feats:
                if y[c].std() > 0:
                    r = stats.spearmanr(y[c], y.cz)
                    rows.append({"window": win, "data_source": ds, "subset": sub, "feature": c, "n": len(y),
                                 "rho": r.statistic, "p": r.pvalue, "mean": y[c].mean()})
    pd.DataFrame(rows).to_csv(out / f"push_{run}_features.csv", index=False)

    f["bin"] = ((f.step - 1) // 10) * 10 + 1
    style = f.groupby(["bin", "role"])[list(rates.columns) + ["n_response"]].mean().reset_index()
    style.to_csv(out / f"push_{run}_style.csv", index=False)
    print(f"\nwrote push_{run}_outcomes.csv, _features.csv, _style.csv")


if __name__ == "__main__":
    main()
