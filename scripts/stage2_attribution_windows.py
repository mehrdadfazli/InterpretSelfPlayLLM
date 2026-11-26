#!/usr/bin/env python
"""Per-window and per-interval summaries of the attribution scores (CPU).

Reads the per-step scores of one attribution run (scores_step*.parquet: one row per logged rollout,
with its task `data_source`, mean advantage `adv_mean` and `score`) and, if present, the interval
table written by stage2_attribution_check.py (measured dF and summed score per 10-step interval).

Writes to outputs/stage2/analysis/:
  attribution_<run>_windows.csv        per window and task: net summed score, share of the window's
                                        net, 95% bootstrap CIs over steps and over whole 10-step
                                        intervals (the steps of one interval share a checkpoint)
  attribution_<run>_window_diffs.csv   share differences between consecutive windows, with CIs from
                                        both bootstraps (the interval one rests on few units: rough)
  attribution_<run>_interval_tasks.csv per 10-step interval: net score per task, leader and its
                                        margin over the runner-up, P(score > 0) for rewarded and
                                        penalized rollouts, their summed scores, measured dF
and prints the dF vs summed-score correlations per window with p-values.

    python scripts/stage2_attribution_windows.py \
        --scores-dir outputs/stage2/attribution/azr_coder7b_logged_math7b \
        --windows 1-70 71-130 131-200 1-200
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from stage1.config import STAGE1_OUTPUT

TASKS = ["pred_code_i", "pred_code_o", "pred_code_f", "gen_code_i", "gen_code_o", "gen_code_f"]


def shares(per_unit: pd.DataFrame) -> pd.Series:
    net = per_unit.sum()
    return net / net.sum()


def boot(per_unit: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap the task shares by resampling rows (steps or intervals) with replacement."""
    vals = per_unit.values
    out = np.empty((n_boot, vals.shape[1]))
    for b in range(n_boot):
        t = vals[rng.integers(0, len(vals), len(vals))].sum(axis=0)
        out[b] = t / t.sum()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--windows", nargs="+", default=["1-70", "71-130", "131-200", "1-200"],
                    help="step windows FIRST-LAST (inclusive)")
    ap.add_argument("--interval", type=int, default=10, help="steps per checkpoint interval")
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    name = Path(a.scores_dir).name
    out_dir = STAGE1_OUTPUT.parent / "stage2" / "analysis"
    s = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.scores_dir}/scores_step*.parquet"))],
                  ignore_index=True)
    s["interval"] = (s.step - 1) // a.interval * a.interval  # interval k covers steps k+1 .. k+interval
    per_step = s.groupby(["step", "data_source"]).score.sum().unstack(fill_value=0.0).reindex(columns=TASKS, fill_value=0.0)
    per_iv = s.groupby(["interval", "data_source"]).score.sum().unstack(fill_value=0.0).reindex(columns=TASKS, fill_value=0.0)
    rng = np.random.default_rng(a.seed)

    rows, boots, iboots = [], {}, {}
    for w in a.windows:
        lo, hi = map(int, w.split("-"))
        ps = per_step.loc[lo:hi]
        pi = per_iv.loc[(per_iv.index + 1 >= lo) & (per_iv.index + a.interval <= hi)]
        sh, bs, bi = shares(ps), boot(ps, a.n_boot, rng), boot(pi, a.n_boot, rng)
        boots[w], iboots[w] = bs, bi
        ws = s[(s.step >= lo) & (s.step <= hi)]
        tot = ps.values.sum(axis=1)
        tot_ci = np.percentile([tot[rng.integers(0, len(tot), len(tot))].sum() for _ in range(a.n_boot)], [2.5, 97.5])
        for j, t in enumerate(TASKS):
            rows.append({"window": w, "task": t, "n_steps": len(ps), "n_intervals": len(pi), "net": ps[t].sum(), "share": sh[t],
                         "share_lo_step": np.percentile(bs[:, j], 2.5), "share_hi_step": np.percentile(bs[:, j], 97.5),
                         "share_lo_interval": np.percentile(bi[:, j], 2.5), "share_hi_interval": np.percentile(bi[:, j], 97.5),
                         "window_net": ps.values.sum(), "window_net_lo": tot_ci[0], "window_net_hi": tot_ci[1],
                         "p_pos_rewarded": (ws[ws.adv_mean > 0].score > 0).mean(),
                         "p_pos_penalized": (ws[ws.adv_mean < 0].score > 0).mean()})
    win = pd.DataFrame(rows)
    win.to_csv(out_dir / f"attribution_{name}_windows.csv", index=False)

    diffs = []
    for w1, w2 in zip(a.windows[:-1], a.windows[1:]):
        d, di = boots[w2] - boots[w1], iboots[w2] - iboots[w1]  # independent resamples of the two windows
        for j, t in enumerate(TASKS):
            diffs.append({"from": w1, "to": w2, "task": t,
                          "diff": win[(win.window == w2) & (win.task == t)].share.item()
                          - win[(win.window == w1) & (win.task == t)].share.item(),
                          "diff_lo_step": np.percentile(d[:, j], 2.5), "diff_hi_step": np.percentile(d[:, j], 97.5),
                          "p_diff_ge0_step": float((d[:, j] >= 0).mean()),
                          "diff_lo_interval": np.percentile(di[:, j], 2.5), "diff_hi_interval": np.percentile(di[:, j], 97.5)})
    pd.DataFrame(diffs).to_csv(out_dir / f"attribution_{name}_window_diffs.csv", index=False)

    iv = per_iv.copy()
    iv["total"] = iv[TASKS].sum(axis=1)
    order = np.argsort(-iv[TASKS].values, axis=1)
    iv["leader"] = [TASKS[o[0]] for o in order]
    iv["runner_up"] = [TASKS[o[1]] for o in order]
    iv["leader_margin"] = [r[o[0]] - r[o[1]] for r, o in zip(iv[TASKS].values, order)]
    g = s.groupby("interval")
    iv["p_pos_rewarded"] = g.apply(lambda x: (x[x.adv_mean > 0].score > 0).mean())
    iv["p_pos_penalized"] = g.apply(lambda x: (x[x.adv_mean < 0].score > 0).mean())
    iv["sum_rewarded"] = g.apply(lambda x: x[x.adv_mean > 0].score.sum())
    iv["sum_penalized"] = g.apply(lambda x: x[x.adv_mean < 0].score.sum())
    check = out_dir / f"attribution_{name}_intervals.csv"
    if check.exists():
        c = pd.read_csv(check)
        c = c[c.target == "F"].set_index("k")[["dF", "lin_pred", "score_sum"]]
        iv = iv.join(c)
    iv.index.name = "k"
    iv.reset_index().to_csv(out_dir / f"attribution_{name}_interval_tasks.csv", index=False)

    if "dF" in iv:
        for w in a.windows:
            lo, hi = map(int, w.split("-"))
            x = iv[(iv.index + 1 >= lo) & (iv.index + a.interval <= hi)].dropna(subset=["dF"])
            if len(x) < 3:
                continue
            pr, pp = stats.pearsonr(x.dF, x.score_sum)
            sr, sp = stats.spearmanr(x.dF, x.score_sum)
            sign = (np.sign(x.dF) == np.sign(x.score_sum)).mean()
            print(f"{w}: {len(x)} intervals, dF vs summed score Pearson {pr:.2f} (p = {pp:.3f}), "
                  f"Spearman {sr:.2f} (p = {sp:.3f}), sign agreement {sign:.2f} "
                  f"({(x.dF > 0).sum()} dF > 0, {(x.score_sum > 0).sum()} sums > 0)")
    print(win.pivot(index="task", columns="window", values="share").round(2).to_string())
    print(f"wrote {out_dir}/attribution_{name}_{{windows,window_diffs,interval_tasks}}.csv")


if __name__ == "__main__":
    main()
