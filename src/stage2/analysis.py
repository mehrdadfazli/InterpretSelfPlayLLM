"""Aggregation of Stage 2 patching runs: recovery scores with problem-level bootstrap intervals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_run(run_dir: Path) -> pd.DataFrame:
    files = sorted(Path(run_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files in {run_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def deltas(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Wide table (problem_id, t) x patch of metric(patch) - metric(none). Drops 'none' itself."""
    wide = df.pivot_table(index=["problem_id", "t"], columns="patch", values=metric, aggfunc="first")
    out = wide.sub(wide["none"], axis=0).drop(columns="none")
    return out


def recovery(delta: pd.DataFrame, denom: pd.Series, n_boot: int = 10_000, seed: int = 0,
             patches: list[str] | None = None) -> pd.DataFrame:
    """r(c) = sum_tokens delta_c / sum_tokens denom, with a 95% bootstrap CI over problems.

    delta: (problem_id, t) x patch; denom: Series on the same index (e.g. delta of the all-component
    patch). Only rows present in both are used.
    """
    patches = patches or [c for c in delta.columns if c != denom.name]
    idx = delta.index.intersection(denom.index)
    d = delta.loc[idx, patches]
    den = denom.loc[idx]
    by_problem = d.groupby(level="problem_id").sum()            # P x C
    den_p = den.groupby(level="problem_id").sum()                # P
    problems = by_problem.index
    S, D = by_problem.to_numpy(), den_p.loc[problems].to_numpy()
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(problems), np.full(len(problems), 1 / len(problems)), size=n_boot)  # B x P
    boot = (W @ S) / (W @ D)[:, None]                           # B x C
    point = S.sum(0) / D.sum()
    tok = d.to_numpy()
    return pd.DataFrame({
        "patch": patches,
        "recovery": point,
        "ci_low": np.quantile(boot, 0.025, axis=0),
        "ci_high": np.quantile(boot, 0.975, axis=0),
        "sum_delta": S.sum(0),
        "mean_delta": tok.mean(0),
        "frac_tokens_delta_pos": (tok > 0).mean(0),
        "n_tokens": len(idx),
        "n_problems": len(problems),
        "denominator_sum": D.sum(),
    })


def component_table(rec: pd.DataFrame) -> pd.DataFrame:
    """Add layer / head columns to a recovery table of single components (names like L3.H7, L3.MLP)."""
    parts = rec.patch.str.extract(r"L(?P<layer>\d+)\.(?P<part>H\d+|MLP)")
    rec = rec.assign(layer=parts.layer.astype(int),
                     head=parts.part.str.replace("H", "").replace("MLP", "-1").astype(int))
    rec["kind"] = np.where(rec["head"] < 0, "mlp", "head")
    return rec.sort_values("recovery", ascending=False).reset_index(drop=True)


def sampled_effects(results_path: Path) -> pd.DataFrame:
    """Per-token sampled effect from stage2_sampled_effect.py output."""
    res = pd.read_json(results_path, lines=True)
    res["correct"] = res.label == "correct"
    p = res.pivot_table(index=["problem_id", "t", "set"], columns="branch", values="correct", aggfunc="mean")
    n = res.pivot_table(index=["problem_id", "t", "set"], columns="branch", values="correct", aggfunc="size")
    out = p.rename(columns={"azr": "p_azr_branch", "base": "p_base_branch"}).reset_index()
    out["k_azr"] = n["azr"].to_numpy()
    out["k_base"] = n["base"].to_numpy()
    out["effect"] = out.p_azr_branch - out.p_base_branch
    return out
