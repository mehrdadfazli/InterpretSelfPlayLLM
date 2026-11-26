#!/usr/bin/env python
"""Step 3: do the components that carry AZR's math advantage also carry its code-task advantage? (CPU)

Recovery maps (812 components, AZR -> base, decisive tokens, share of each token set's own
all-component patch) for:
  math   Stage 1 decisive tokens (outputs/stage2/base_from_azr/decisive/{sanity,sweep})
  code   CRUXEval decisive tokens (outputs/stage2/base_from_azr_code/decisive/{sanity,sweep}),
         also split into output prediction (crux_o, deduction) and input prediction (crux_i, abduction)
Reports per-map top components, Spearman correlation between maps, and top-k overlap against a
permutation null that shuffles component labels within kind (MLPs among MLPs, heads among heads),
so the MLP-heavy rankings are not trivially overlapping. Writes outputs/stage2/analysis/maps_*.csv.
"""

import numpy as np
import pandas as pd

from stage1.step3 import DIVERGENCE_PATH
from stage2.analysis import component_table, deltas, load_run, recovery

ROOT = DIVERGENCE_PATH.parents[1] / "stage2"
CODE_DIV = ROOT / "code" / "code_divergence.parquet"


def recovery_map(run_dir, div_path, select=None, n_boot=2000) -> pd.DataFrame:
    sanity, sweep = load_run(run_dir / "sanity"), load_run(run_dir / "sweep")
    div = pd.read_parquet(div_path, columns=["problem_id", "t", "decisive"]).set_index(["problem_id", "t"])
    idx = div.index[div.decisive]
    if select is not None:
        idx = idx[[select(p) for p in idx.get_level_values("problem_id")]]
    d = deltas(sweep[sweep.patch != "source_clean"], "margin")
    d_all = deltas(sanity, "margin")["all"]
    idx = idx.intersection(d.index).intersection(d_all.index)
    rec = component_table(recovery(d.loc[idx], d_all.loc[idx], n_boot=n_boot))
    extra = {p: d_all.loc[idx].sum() and deltas(sanity, "margin")[p].loc[idx].sum() / d_all.loc[idx].sum()
             for p in ["heads", "mlps"]}
    rec.attrs.update(n_tokens=len(idx), n_problems=idx.get_level_values(0).nunique(),
                     mean_all_delta=float(d_all.loc[idx].mean()), **extra)
    return rec


def overlap_null(a: pd.Series, b: pd.Series, kinds: pd.Series, k: int, n: int = 10_000, seed: int = 0):
    top_a = set(a.nlargest(k).index)
    top_b = set(b.nlargest(k).index)
    obs = len(top_a & top_b)
    rng = np.random.default_rng(seed)
    names = b.index.to_numpy()
    groups = {g: np.flatnonzero(kinds.loc[names].to_numpy() == g) for g in kinds.unique()}
    vals = b.to_numpy()
    null = np.empty(n)
    for i in range(n):
        perm = vals.copy()
        for g, ix in groups.items():
            perm[ix] = vals[rng.permutation(ix)]
        top_perm = set(names[np.argsort(-perm)[:k]])
        null[i] = len(top_a & top_perm)
    return obs, null.mean(), (1 + (null >= obs).sum()) / (1 + n)


def main() -> None:
    maps = {
        "math": recovery_map(ROOT / "base_from_azr" / "decisive", DIVERGENCE_PATH),
        "code": recovery_map(ROOT / "base_from_azr_code" / "decisive", CODE_DIV),
        "code_o": recovery_map(ROOT / "base_from_azr_code" / "decisive", CODE_DIV, lambda p: p.startswith("crux_o")),
        "code_i": recovery_map(ROOT / "base_from_azr_code" / "decisive", CODE_DIV, lambda p: p.startswith("crux_i")),
    }
    out = ROOT / "analysis"
    rows = []
    for name, m in maps.items():
        m.assign(map=name).to_csv(out / f"maps_{name}.csv", index=False)
        print(f"[{name}] tokens={m.attrs['n_tokens']} problems={m.attrs['n_problems']} "
              f"mean all-patch dmargin={m.attrs['mean_all_delta']:.2f} heads={m.attrs['heads']:.2f} mlps={m.attrs['mlps']:.2f}")
        print("   top10:", ", ".join(f"{p} {r:.2f}" for p, r in m.head(10)[["patch", "recovery"]].values))
    base = maps["math"].set_index("patch")
    kinds = base["kind"]
    for name in ["code", "code_o", "code_i"]:
        other = maps[name].set_index("patch").recovery.loc[base.index]
        row = {"map": name, "spearman_vs_math": base.recovery.corr(other, method="spearman"),
               "spearman_mlps": base.recovery[kinds == "mlp"].corr(other[kinds == "mlp"], method="spearman"),
               "spearman_heads": base.recovery[kinds == "head"].corr(other[kinds == "head"], method="spearman")}
        for k in (8, 16, 32):
            obs, exp, p = overlap_null(base.recovery, other, kinds, k)
            row.update({f"top{k}_overlap": obs, f"top{k}_null_mean": exp, f"top{k}_p": p})
        rows.append(row)
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "maps_comparison.csv", index=False)
    print(comp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
