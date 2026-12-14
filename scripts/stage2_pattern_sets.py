#!/usr/bin/env python
"""Sample sets for the pattern counterfactuals (CPU): does a writing pattern of the solver's
responses, rather than their reward or task, move the math readout F?

From the per-sample features (stage2_sample_features.py), for one checkpoint k and a pool of logged
steps, writes a --select-file for stage2_counterfactual.py with these conditions (N per condition,
logged advantages unless stated):

  bt_hi / bt_lo     correct solver responses (pred_code_i / o / f, N/3 each) with the highest / lowest
                    rate of inline-code quoting (single backticks per token), chosen within task x
                    length-quintile cells so both sides have the same task and length mix
  list_hi / list_lo the same for list structure (numbered + bulleted lines per token)
  rand0..2          random correct solver responses, same strata (the null for the four above)
  bt_hi_strip       bt_hi with every inline backtick removed from the response text (re-tokenized)
  bt_hi_round       bt_hi decoded and re-encoded unchanged (control for re-tokenization)
  loops             the long malformed abduction responses (pred_code_i, reward -1, >= 2000 tokens),
                    with their logged negative advantages, minibatch N_loops/3 so they get 3 updates
  wrong_short       as many wrong pred_code_i responses (reward -0.5, < 2000 tokens), same minibatch

Output: outputs/stage2/sets/pattern_k<k>.json (+ a summary of each set's features).

    python scripts/stage2_pattern_sets.py --k 80 --pool 71 110
"""

import argparse
import json

import numpy as np
import pandas as pd

from stage1.config import STAGE1_OUTPUT

FEAT = STAGE1_OUTPUT.parent / "stage2" / "analysis" / "sample_features_azr_coder7b_logged.parquet"
SOLVER = ["pred_code_i", "pred_code_o", "pred_code_f"]


def strat_pick(x: pd.DataFrame, col: str, n_per_task: int, side: str, rng, step_bin: int = 0) -> pd.DataFrame:
    """Pick n_per_task per solver task, spread evenly over length quintiles (and, with step_bin > 0, over
    step bins of that width, so the sets come from the same policies), highest / lowest col or random."""
    out = []
    for ds, g in x.groupby("data_source"):
        g = g.copy()
        g["lq"] = pd.qcut(g.n_response.rank(method="first"), 5 if not step_bin else 3, labels=False)
        g["sb"] = (g.step // step_bin) if step_bin else 0
        cells = g.groupby(["lq", "sb"])
        per = int(np.ceil(n_per_task / cells.ngroups))
        for _, cell in cells:
            if side == "hi":
                out.append(cell.nlargest(per, col))
            elif side == "lo":
                out.append(cell.nsmallest(per, col))
            else:
                out.append(cell.sample(n=min(per, len(cell)), random_state=int(rng.integers(1 << 30))))
    o = pd.concat(out)
    return o.groupby("data_source").head(n_per_task)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--pool", type=int, nargs=2, required=True, help="logged steps to draw from (inclusive)")
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--max-len", type=int, default=1500, help="response length cap for the style sets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--step-bin", type=int, default=0, help="also stratify by steps in bins of this width (0: off)")
    ap.add_argument("--name", default="pattern", help="output file stem: sets/<name>_k<k>.json")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    f = pd.read_parquet(FEAT)
    f = f[f.c.notna() & f.step.between(*a.pool)].copy()
    f["bt_r"] = f.backtick / f.n_response.clip(lower=1) * 100
    f["list_r"] = (f.numbered_lines + f.bullet_lines) / f.n_response.clip(lower=1) * 100
    cor = f[f.data_source.isin(SOLVER) & (f.outcome == "correct") & f.n_response.between(50, a.max_len)]
    npt = a.n // 3
    sb = a.step_bin
    sets = {"bt_hi": strat_pick(cor, "bt_r", npt, "hi", rng, sb), "bt_lo": strat_pick(cor, "bt_r", npt, "lo", rng, sb),
            "list_hi": strat_pick(cor, "list_r", npt, "hi", rng, sb), "list_lo": strat_pick(cor, "list_r", npt, "lo", rng, sb)}
    for r in range(3):
        sets[f"rand{r}"] = strat_pick(cor, "bt_r", npt, "rand", rng, sb)
    if sb:  # which policy wrote the sample: correct answers logged at or before step k vs after it
        sets["rand_pre"] = strat_pick(cor[cor.step <= a.k], "bt_r", npt, "rand", rng)
        sets["rand_post"] = strat_pick(cor[cor.step > a.k], "bt_r", npt, "rand", rng)
    loops = f[(f.data_source == "pred_code_i") & (f.outcome == "format") & (f.n_response >= 2000)]
    loops = loops.sample(n=min(a.n, len(loops)), random_state=a.seed)
    wrong = f[(f.data_source == "pred_code_i") & (f.outcome == "wrong") & (f.n_response < 2000)]
    wrong = wrong.sample(n=len(loops), random_state=a.seed)
    mb_loop = max(1, int(np.ceil(len(loops) / 3)))
    spec = {k: {"rows": v[["step", "row"]].astype(int).values.tolist()} for k, v in sets.items()}
    spec["bt_hi_strip"] = {"rows": spec["bt_hi"]["rows"], "edit": "strip_backticks"}
    spec["bt_hi_round"] = {"rows": spec["bt_hi"]["rows"], "edit": "roundtrip"}
    if sb:
        spec["bt_hi_quotes"] = {"rows": spec["bt_hi"]["rows"], "edit": "backticks_to_quotes"}
        spec["list_hi_strip"] = {"rows": spec["list_hi"]["rows"], "edit": "strip_lists"}
    else:
        spec["loops"] = {"rows": loops[["step", "row"]].astype(int).values.tolist(), "minibatch": mb_loop}
        spec["wrong_short"] = {"rows": wrong[["step", "row"]].astype(int).values.tolist(), "minibatch": mb_loop}
    out = STAGE1_OUTPUT.parent / "stage2" / "sets" / f"{a.name}_k{a.k}.json"
    out.write_text(json.dumps(spec))
    rows = []
    allsets = {**sets, **({} if sb else {"loops": loops, "wrong_short": wrong})}
    for k, v in allsets.items():
        rows.append({"set": k, "n": len(v), "mean_step": v.step.mean(), "after_k": float((v.step > a.k).mean()),
                     "tokens": int(v.n_response.sum()), "len": v.n_response.mean(),
                     "bt_r": v.bt_r.mean(), "list_r": v.list_r.mean(), "adv": v.adv_mean.mean(),
                     "mean_c_z": float(((v.c - f.c.mean()) / f.c.std()).mean()), "score": v.score.mean(),
                     "mix": v.data_source.value_counts().to_dict()})
    summ = pd.DataFrame(rows)
    summ.to_csv(out.with_suffix(".summary.csv"), index=False)
    print(f"wrote {out}"); print(summ.round(2).to_string())


if __name__ == "__main__":
    main()
