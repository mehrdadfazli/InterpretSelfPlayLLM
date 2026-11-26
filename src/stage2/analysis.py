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


def control_diagnostics(sets: dict[str, list[str]], n_layers: int, band: int = 2) -> pd.DataFrame:
    """Is each random control of a top-k set file (stage2_make_sets.py) a real control?

    Per k and control (randkind: same numbers of MLPs and heads from any layer; randband: each
    replacement within +-band layers), from the draws themselves: distinct sets and distinct MLP
    subsets drawn, draws containing the last layer's MLP, whether the band had to widen (a drawn MLP
    farther than +-band from every top-set MLP), and the floor of an empirical p-value over distinct
    sets, 1 / (1 + distinct sets). valid: randkind needs a pool of other MLPs at least twice the
    number drawn (else the draw is nearly forced); randband needs no widening and more than one
    distinct MLP subset.
    """
    last_mlp = f"L{n_layers - 1}.MLP"
    rows = []
    ks = sorted(int(n[3:]) for n in sets if n.startswith("top") and n[3:].isdigit())
    for k in ks:
        top = sets[f"top{k}"]
        top_mlp_layers = [int(c.split(".")[0][1:]) for c in top if c.endswith(".MLP")]
        for control in ("randkind", "randband"):
            draws = [v for n, v in sets.items() if n.startswith(f"{control}{k}_")]
            if not draws:
                continue
            mlp_subsets = {tuple(sorted(c for c in v if c.endswith(".MLP"))) for v in draws}
            drawn_layers = {int(c.split(".")[0][1:]) for v in draws for c in v if c.endswith(".MLP")}
            widened = any(min((abs(l - t) for t in top_mlp_layers), default=0) > band for l in drawn_layers)
            n_mlp, pool = len(top_mlp_layers), n_layers - len(top_mlp_layers)
            n_sets = len({tuple(sorted(v)) for v in draws})
            valid = (pool >= 2 * n_mlp) if control == "randkind" else (not widened and len(mlp_subsets) > 1)
            rows.append({"k": k, "control": control, "n_draws": len(draws), "n_distinct_sets": n_sets,
                         "n_distinct_mlp_subsets": len(mlp_subsets), "n_mlp_top": n_mlp, "mlp_pool": pool,
                         "draws_with_last_mlp": sum(last_mlp in v for v in draws),
                         "band_widened": widened if control == "randband" else None,
                         "p_floor_distinct": 1 / (1 + n_sets), "valid": bool(valid)})
    return pd.DataFrame(rows)
