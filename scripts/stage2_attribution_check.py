#!/usr/bin/env python
"""Step 5 validation 1 (CPU): do the attribution scores agree with how F actually changed?

Reads one attribution folder (stage2_attribution.py: ckpt_k*.json from --checkpoints-only and
scores_step*.parquet from the step runs) and writes outputs/stage2/analysis/attribution_<name>_*.csv:

  _checkpoints  F (pooled and per probe group) at the base and every kept checkpoint
  _intervals    per interval k -> k' between kept checkpoints, for each target:
                  dF            measured F(theta_k') - F(theta_k)
                  lin_pred      <g_F(theta_k), theta_k' - theta_k> over the component set (the
                                parameters' actual change; tests whether F is locally linear in S)
                  score_sum     sum over the interval's training samples of <g_F, -grad L_i>
                  sgd_pred      lr * sum over steps and mini-batches of score_sum / tokens per mini-batch:
                                the change plain SGD would produce. The run uses AdamW (per-parameter
                                step sizes) and clips gradients, so only the sign and the ordering across
                                intervals are expected to match, not the magnitude.
  _types        per target, sum and mean score by training task type (data_source), whole range
  _summary      correlations across intervals (Pearson, Spearman) and sign agreement

Built-in check, if probe groups crux_o / crux_i exist: output-prediction probes (F_crux_o) should be
pushed mainly by deduction tasks (gen/pred_code_o), input-prediction probes (F_crux_i) mainly by
abduction tasks (gen/pred_code_i).

    python scripts/stage2_attribution_check.py --attr-dir outputs/stage2/attribution/azr_coder3b_logged_code3b_full
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage1.config import STAGE1_OUTPUT

ANALYSIS = STAGE1_OUTPUT.parent / "stage2" / "analysis"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attr-dir", required=True)
    ap.add_argument("--lr", type=float, default=1e-6, help="actor learning rate of the run (coder3b.sh: 1e-6)")
    ap.add_argument("--mini-batches", type=int, default=3, help="optimizer updates per step (384 rows / 128)")
    args = ap.parse_args()
    d = Path(args.attr_dir)
    stem = ANALYSIS / f"attribution_{d.name}"
    ANALYSIS.mkdir(parents=True, exist_ok=True)

    ck = sorted((json.loads(p.read_text()) for p in d.glob("ckpt_k*.json")), key=lambda r: r["k"])
    if not ck:
        raise SystemExit(f"no ckpt_k*.json in {d}; run stage2_attribution.py --checkpoints-only first")
    targets = list(ck[0]["F"])
    ck_tab = pd.DataFrame([{"k": r["k"], **{f"F[{t}]": r["F"][t] for t in targets},
                            "dtheta_norm_to_next": r.get("dtheta_norm")} for r in ck])
    ck_tab.to_csv(f"{stem}_checkpoints.csv", index=False)
    print(ck_tab.round(4).to_string(index=False))

    files = sorted(d.glob("scores_step*.parquet"))
    sc = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()
    col = {t: ("score" if t == "F" else "score_" + t[2:]) for t in targets}
    steps_have = set(sc.step) if len(sc) else set()

    rows = []
    for r, r_next in zip(ck, ck[1:]):
        k, k2 = r["k"], r_next["k"]
        steps = range(k + 1, k2 + 1)  # the updates between the two saves: steps k+1 .. k'
        covered = sum(s in steps_have for s in steps)
        sub = sc[sc.step.isin(steps)] if len(sc) else sc
        tok = sub.groupby("step").n_response.sum() / args.mini_batches if len(sub) else pd.Series(dtype=float)
        for t in targets:
            row = {"k": k, "k_next": k2, "target": t, "steps_scored": covered, "steps_total": len(steps),
                   "dF": r_next["F"][t] - r["F"][t], "lin_pred": r.get("lin_pred_to_next", {}).get(t)}
            if len(sub) and col[t] in sub:
                per_step = sub.groupby("step")[col[t]].sum()
                row["score_sum"] = float(per_step.sum())
                row["sgd_pred"] = float(args.lr * (per_step / tok.loc[per_step.index]).sum())
            rows.append(row)
    iv = pd.DataFrame(rows)
    iv.to_csv(f"{stem}_intervals.csv", index=False)
    print(iv.round(5).to_string(index=False))

    summ = []
    for t, g in iv.groupby("target", sort=False):
        full = g[g.steps_scored == g.steps_total] if "score_sum" in g else g.iloc[0:0]
        rec = {"target": t, "n_intervals": len(g), "dF_total": g.dF.sum(), "lin_pred_total": g.lin_pred.sum()}
        for name, sub, x in (("lin", g, "lin_pred"), ("score", full, "score_sum")):
            if x in sub and sub[x].notna().sum() >= 3:
                rec[f"pearson_dF_{name}"] = sub.dF.corr(sub[x])
                rec[f"spearman_dF_{name}"] = sub.dF.corr(sub[x], method="spearman")
                rec[f"sign_agree_{name}"] = float((np.sign(sub.dF) == np.sign(sub[x])).mean())
                rec[f"n_{name}"] = int(sub[x].notna().sum())
        summ.append(rec)
    summ = pd.DataFrame(summ)
    summ.to_csv(f"{stem}_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))

    if len(sc) and "data_source" in sc:
        typ = []
        for t in targets:
            if col[t] not in sc:
                continue
            g = sc.groupby("data_source")[col[t]]
            tab = pd.DataFrame({"sum": g.sum(), "mean": g.mean(), "n": g.size(),
                                "frac_pos": g.apply(lambda v: float((v > 0).mean()))})
            tab["share_of_abs"] = tab["sum"] / sc[col[t]].abs().sum()
            typ.append(tab.reset_index().assign(target=t))
        typ = pd.concat(typ, ignore_index=True)
        typ.to_csv(f"{stem}_types.csv", index=False)
        print(typ.round(4).to_string(index=False))
        piv = typ.pivot_table(index="data_source", columns="target", values="sum")
        if {"F_crux_o", "F_crux_i"} <= set(piv.columns):
            fam = piv.groupby(piv.index.str.extract(r"_code_([iof])$", expand=False)).sum()
            norm = fam / fam.abs().sum()
            print("\nBuilt-in check, score mass by task family (o = deduction, i = abduction, f = induction),"
                  " normalized per target:")
            print(norm[["F_crux_o", "F_crux_i"]].round(3).to_string())
    print(f"wrote {stem}_*.csv")


if __name__ == "__main__":
    main()
