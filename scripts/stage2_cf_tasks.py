#!/usr/bin/env python
"""Task-type counterfactuals vs the attribution scores (CPU).

For each checkpoint k with task-type conditions (384 random samples of one task type, logged in steps
k+1..k+10, trained from theta_k; stage2_counterfactual.py --conditions type_<task>), compare the
measured dF of each task type with the scores. A batch's first-order dF grows with its summed score
per response token (the loss is token-averaged per mini-batch), and AdamW makes the update size nearly
independent of the batch, so the scores are expected to order the batches' dF, not to give its size:
(dF_t - dF_mixed) should order like (mean score_t - mean score_all) of the pool of steps k+1..k+10.

Two tests per checkpoint: per task (pool mean score of the task vs the task's mean dF over seeds,
both minus the mixed-batch baseline) and per batch (each trained batch's own mean score vs its dF,
over the single-task and mixed random batches). Pooled per-task Spearman with a permutation p-value
(task labels permuted within each checkpoint) and with ranks taken within each checkpoint.

Writes outputs/stage2/analysis/cf_task_types_<run>.csv (one row per checkpoint and task) and
cf_task_types_<run>_checkpoints.csv (one row per checkpoint).

    python scripts/stage2_cf_tasks.py --run azr_coder7b_logged \
        --scores-dir outputs/stage2/attribution/azr_coder7b_logged_math7b
"""

import argparse
import glob
import json

import numpy as np
import pandas as pd
from scipy import stats

from stage1.config import STAGE1_OUTPUT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="azr_coder7b_logged", help="counterfactual run folder")
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--train-params", default="set")
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--n-perm", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = STAGE1_OUTPUT.parent / "stage2"
    r = pd.DataFrame([json.loads(l) for l in open(out / "counterfactual" / a.run / "results.jsonl")])
    r["seed"] = r.get("seed", pd.Series(0, index=r.index)).fillna(0).astype(int)
    r["score_col"] = r.get("score_col", pd.Series("score", index=r.index)).fillna("score")
    r = r[(r.train_params == a.train_params) & (r.n == a.n) & (r.optim == "adamw") & (r.score_col == "score")]
    r = r.drop_duplicates(["k", "condition", "seed"], keep="last")
    s = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.scores_dir}/scores_step*.parquet"))],
                  ignore_index=True)

    rows = []
    for k in sorted(r[r.condition.str.startswith("type_")].k.unique()):
        rk = r[r.k == k]
        mixed = rk[rk.condition.str.startswith("rand") & (rk.seed == 0)].dF
        pool = s[(s.step > k) & (s.step <= k + 10)]
        pool = pool[pool.score.notna() & (pool.score != 0)]
        for cond, g in rk[rk.condition.str.startswith("type_")].groupby("condition"):
            task = cond[len("type_"):]
            pt = pool[pool.data_source == task]
            if len(g) >= 2 and len(mixed) >= 2:
                welch = stats.ttest_ind(g.dF, mixed, equal_var=False)
                ci = welch.confidence_interval(0.95)
                w_lo, w_hi, w_p = ci.low, ci.high, welch.pvalue
            else:
                w_lo = w_hi = w_p = np.nan
            rows.append({"k": k, "task": task, "n_seeds": len(g), "dF_mean": g.dF.mean(),
                         "dF_sd": g.dF.std(ddof=1) if len(g) > 1 else np.nan,
                         "diff_vs_mixed_lo": w_lo, "diff_vs_mixed_hi": w_hi, "diff_vs_mixed_p": w_p,
                         "dF_seeds": " ".join(f"{v:+.4f}" for v in g.sort_values("seed").dF),
                         "mixed_mean": mixed.mean(), "mixed_min": mixed.min(), "mixed_max": mixed.max(),
                         "n_mixed": len(mixed), "above_mixed_max": int((g.dF > mixed.max()).sum()),
                         "below_mixed_min": int((g.dF < mixed.min()).sum()),
                         "pool_mean_score": pt.score.mean(), "pool_mean_score_all": pool.score.mean(),
                         "pool_n": len(pt)})
    t = pd.DataFrame(rows)
    t["dF_excess"] = t.dF_mean - t.mixed_mean
    t["score_excess"] = t.pool_mean_score - t.pool_mean_score_all
    path = out / "analysis" / f"cf_task_types_{a.run}.csv"
    t.to_csv(path, index=False)

    # seed noise of a task's mean dF: pooled within-cell SD over cells with 3 seeds
    full = t[t.n_seeds >= 3]
    sd_within = float(np.sqrt((full.dF_sd ** 2).mean()))
    se_diff3 = sd_within * np.sqrt(2 / 3)
    ck = []
    for k, g in t.groupby("k"):
        rho = stats.spearmanr(g.score_excess, g.dF_excess)[0] if len(g) > 2 else np.nan
        gs = g.sort_values("dF_mean", ascending=False)
        rk = r[(r.k == k) & (r.condition.str.startswith("type_") | (r.condition.str.startswith("rand") & (r.seed == 0)))]
        rho_b = stats.spearmanr(rk.mean_score, rk.dF)[0]
        mixed_rows = r[(r.k == k) & r.condition.str.startswith("rand") & (r.seed == 0)]
        ck.append({"k": k, "n_tasks": len(g), "seeds": max(g.n_seeds), "spearman_task": rho,
                   "top_by_score": g.loc[g.score_excess.idxmax(), "task"], "top_by_dF": gs.task.iloc[0],
                   "top_lead": gs.dF_mean.iloc[0] - gs.dF_mean.iloc[1], "second_by_dF": gs.task.iloc[1],
                   "n_batches": len(rk), "spearman_batch": rho_b,
                   "mixed_batch_mean_score": mixed_rows.mean_score.mean(),
                   "mixed_batch_mean_scores": " ".join(f"{v:+.1f}" for v in mixed_rows.sort_values("condition").mean_score),
                   "pool_mean_score": g.pool_mean_score_all.iloc[0]})
        print(f"k = {k}: per-task Spearman {rho:+.2f}; per-batch Spearman {rho_b:+.2f} over {len(rk)} batches; "
              f"top by score {ck[-1]['top_by_score']}, by dF {ck[-1]['top_by_dF']} (lead {ck[-1]['top_lead']:+.3f} "
              f"over {ck[-1]['second_by_dF']}); mixed batches' mean score {ck[-1]['mixed_batch_mean_score']:+.1f} "
              f"vs pool {ck[-1]['pool_mean_score']:+.1f}")
    pd.DataFrame(ck).to_csv(out / "analysis" / f"cf_task_types_{a.run}_checkpoints.csv", index=False)

    rho, _ = stats.spearmanr(full.score_excess, full.dF_excess)
    rng = np.random.default_rng(a.seed)
    groups = [g.index.values for _, g in full.groupby("k")]
    x, y = full.score_excess.copy(), full.dF_excess.values
    null = np.empty(a.n_perm)
    for i in range(a.n_perm):
        xp = x.values.copy()
        for idx in groups:
            pos = full.index.get_indexer(idx)
            xp[pos] = rng.permutation(xp[pos])
        null[i] = stats.spearmanr(xp, y)[0]
    p_perm = (1 + (null >= rho).sum()) / (1 + a.n_perm)
    within = full.groupby("k")[["score_excess", "dF_excess"]].rank()
    rho_within = stats.spearmanr(within.score_excess, within.dF_excess)[0]
    print(f"pooled over the {len(full)} three-seed cells: Spearman {rho:+.3f} (one-sided permutation p = {p_perm:.1e}, "
          f"task labels permuted within checkpoints, {a.n_perm} permutations); ranks within checkpoints: {rho_within:+.3f}")
    print(f"seed noise: pooled within-cell SD of dF {sd_within:.4f}; SE of a difference of two 3-seed means {se_diff3:.4f}")
    print(t[["k", "task", "dF_seeds", "dF_mean", "mixed_mean", "above_mixed_max", "below_mixed_min", "score_excess"]]
          .round(4).to_string(index=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
