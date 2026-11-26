#!/usr/bin/env python
"""Summarize Stage 2 patching runs (CPU).

For a target/source pair and scope, reads the sanity run (sets: none / all / heads / mlps / layer
blocks) and, if present, the single-component sweep, and writes to outputs/stage2/analysis/:

  <pair>_<scope>_checks.csv      unpatched target vs Stage 1 m_base, clean source vs Stage 1 m_<source>
  <pair>_<scope>_sanity.csv      recovery of each sanity set (margin and logit diff), token sets below
  <pair>_<scope>_sweep.csv       per-component recovery with 95% problem-bootstrap CIs (decisive tokens)
  <pair>_<scope>_heatmap.png     layer x head recovery heatmap (+ MLP column)

Token sets: decisive (primary), all candidates read in scope, and -- once the sampled-effect run
exists -- decisive tokens whose sampled effect is >= 0.25 ("decisive_sampled").
Recovery (proposal Eq. 2) = sum over tokens of (m_patched - m_none) / sum of (m_all - m_none).

    python scripts/stage2_analyze.py --source azr
    python scripts/stage2_analyze.py --source acecoder
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from stage1.step3 import DIVERGENCE_PATH  # noqa: E402
from stage2.analysis import component_table, deltas, load_run, recovery, sampled_effects  # noqa: E402

ROOT = DIVERGENCE_PATH.parents[1] / "stage2"
EFFECT_MIN = 0.25


def token_sets(index: pd.MultiIndex, div_path: Path = DIVERGENCE_PATH) -> dict[str, pd.MultiIndex]:
    div = pd.read_parquet(div_path, columns=["problem_id", "t", "decisive"]).set_index(["problem_id", "t"])
    div = div.loc[div.index.intersection(index)]
    sets = {"decisive": div.index[div.decisive], "candidates": div.index}
    eff_path = ROOT / "sampled_effect" / "results.jsonl"
    if eff_path.exists() and Path(div_path) == DIVERGENCE_PATH:  # the sampled effect exists for the 7B math tokens only
        eff = sampled_effects(eff_path).set_index(["problem_id", "t"])
        keep = eff.index[(eff.effect >= EFFECT_MIN)]
        sets["decisive_sampled"] = div.index[div.decisive].intersection(keep)
        sets["sampled_any"] = div.index.intersection(keep)
    return sets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="base")
    parser.add_argument("--source", default="azr")
    parser.add_argument("--scope", default="decisive")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--div", default=str(DIVERGENCE_PATH), help="divergence-token parquet the runs used")
    parser.add_argument("--tag", default="", help="patch output folder suffix, as given to stage2_patch.py")
    parser.add_argument("--check-cols", help="margin columns of --div for the unpatched target and clean source "
                                             "(default m_<target>,m_<source>), e.g. m_base,m_azr")
    parser.add_argument("--main-tokens", default="decisive", help="token set for the printed ranking and heatmap")
    args = parser.parse_args()
    div_path = Path(args.div)

    pair = f"{args.target}_from_{args.source}{args.tag}"
    run_root = ROOT / pair / args.scope
    out = ROOT / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{pair}_{args.scope}"

    sanity = load_run(run_root / "sanity")
    div = pd.read_parquet(div_path).set_index(["problem_id", "t"])

    # 1. agreement with Stage 1 margins
    checks = []
    cols = args.check_cols.split(",") if args.check_cols else [f"m_{args.target}", f"m_{args.source}"]
    for patch, col in zip(("none", "source_clean"), cols):
        s = sanity[sanity.patch == patch].set_index(["problem_id", "t"]).margin
        ref = div.loc[s.index, col]
        checks.append({"readout": patch, "stage1_column": col, "n": len(s),
                       "max_abs_diff": float((s - ref).abs().max()),
                       "mean_abs_diff": float((s - ref).abs().mean()),
                       "corr": float(np.corrcoef(s, ref)[0, 1]),
                       "sign_agreement": float((np.sign(s) == np.sign(ref)).mean())})
    pd.DataFrame(checks).to_csv(f"{stem}_checks.csv", index=False)
    print(pd.DataFrame(checks).to_string(index=False))

    # 2. sanity sets
    rows = []
    for metric in ("margin", "logit_diff"):
        d = deltas(sanity, metric)
        for set_name, idx in token_sets(d.index, div_path).items():
            if len(idx) == 0:
                continue
            sub = d.loc[idx]
            rec = recovery(sub, sub["all"], n_boot=args.n_boot,
                           patches=[c for c in sub.columns if c != "all"] + ["all"])
            patched = sanity.set_index(["problem_id", "t"])
            for patch in rec.patch:
                vals = patched[patched.patch == patch].loc[idx, "margin"]
                rec.loc[rec.patch == patch, "frac_azr_token_argmax"] = float((vals > 0).mean())
            rec.insert(0, "metric", metric)
            rec.insert(1, "tokens", set_name)
            rows.append(rec)
    sanity_tab = pd.concat(rows, ignore_index=True)
    sanity_tab.to_csv(f"{stem}_sanity.csv", index=False)
    show = sanity_tab[(sanity_tab.metric == "margin") & sanity_tab.patch.isin(
        ["all", "heads", "mlps", "source_clean"])]
    print(show[["tokens", "patch", "recovery", "ci_low", "ci_high", "mean_delta",
                "frac_azr_token_argmax", "n_tokens", "n_problems"]].to_string(index=False))

    # 3. single-component sweep
    sweep_dir = run_root / "sweep"
    if not sweep_dir.exists() or not any(sweep_dir.glob("*.parquet")):
        print("no sweep yet")
        return
    sweep = load_run(sweep_dir)
    tabs = []
    for metric in ("margin", "logit_diff"):
        d_sweep = deltas(sweep[sweep.patch != "source_clean"], metric)
        d_all = deltas(sanity, metric)["all"]
        for set_name, idx in token_sets(d_sweep.index, div_path).items():
            idx = idx.intersection(d_all.index)
            if len(idx) == 0:
                continue
            rec = component_table(recovery(d_sweep.loc[idx], d_all.loc[idx], n_boot=args.n_boot))
            rec.insert(0, "metric", metric)
            rec.insert(1, "tokens", set_name)
            tabs.append(rec)
    sweep_tab = pd.concat(tabs, ignore_index=True)
    sweep_tab.to_csv(f"{stem}_sweep.csv", index=False)
    main_tab = sweep_tab[(sweep_tab.metric == "margin") & (sweep_tab.tokens == args.main_tokens)]
    print(main_tab.head(25)[["patch", "recovery", "ci_low", "ci_high", "frac_tokens_delta_pos"]].to_string(index=False))

    n_layers = int(main_tab.layer.max()) + 1
    n_heads = int(main_tab["head"].max()) + 1
    grid = np.full((n_layers, n_heads + 1), np.nan)
    for _, r in main_tab.iterrows():
        grid[int(r.layer), n_heads if r["head"] < 0 else int(r["head"])] = r.recovery
    lim = np.nanmax(np.abs(grid))
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xlabel(f"head (column {n_heads} = MLP)")
    ax.set_ylabel("layer")
    ax.set_title(f"Recovery r(c), {args.source}{args.tag} -> {args.target}, {args.main_tokens} tokens "
                 f"(n={int(main_tab.n_tokens.iloc[0])})")
    fig.colorbar(im, ax=ax, label="recovery (share of all-component patch)")
    fig.tight_layout()
    fig.savefig(f"{stem}_heatmap.png", dpi=150)
    print(f"wrote {stem}_*.csv / .png")


if __name__ == "__main__":
    main()
