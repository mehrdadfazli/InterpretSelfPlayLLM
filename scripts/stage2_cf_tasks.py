#!/usr/bin/env python
"""Task-type counterfactuals vs the attribution scores (CPU).

For each checkpoint k with task-type conditions (384 random samples of one task type, logged in steps
k+1..k+10, trained from theta_k; stage2_counterfactual.py --conditions type_<task>), compare the
measured dF of each task type with the first-order prediction from the scores: the mean score of that
task's samples in the same pool. Under the first-order model, a random batch of task t moves F in
proportion to the pool's mean score of t, and a mixed random batch in proportion to the overall mean,
so (dF_t - dF_mixed) should order like (mean score_t - mean score_all).

Writes outputs/stage2/analysis/cf_task_types_<run>.csv (one row per checkpoint and task) and prints
the Spearman correlations within each checkpoint and pooled.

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
            rows.append({"k": k, "task": task, "n_seeds": len(g), "dF_mean": g.dF.mean(),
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

    for k, g in t.groupby("k"):
        rho = stats.spearmanr(g.score_excess, g.dF_excess)[0] if len(g) > 2 else np.nan
        best_s, best_c = g.loc[g.score_excess.idxmax(), "task"], g.loc[g.dF_excess.idxmax(), "task"]
        print(f"k = {k}: {len(g)} tasks, seeds {sorted(set(g.n_seeds))}; Spearman(score excess, dF excess) = {rho:+.2f}; "
              f"highest by score {best_s}, by dF {best_c}")
    full = t[t.n_seeds >= 3]
    rho, p = stats.spearmanr(full.score_excess, full.dF_excess)
    print(f"pooled over checkpoints with 3 seeds ({len(full)} cells): Spearman {rho:+.2f} (p = {p:.3f})")
    print(t[["k", "task", "dF_seeds", "dF_mean", "mixed_mean", "above_mixed_max", "below_mixed_min", "score_excess"]]
          .round(4).to_string(index=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
