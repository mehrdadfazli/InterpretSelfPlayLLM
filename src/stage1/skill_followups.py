"""Follow-ups to the skill analysis (CPU only, discovery split only).

1. GSM8K step counts in finer bins, raw vs log-odds (headroom check).
2. Per-subject gains for all three contrasts on one scale, a joint three-model logistic fit, and
   between-subject heterogeneity (tau) with a confidence interval.
3. Leave-one-out / drop-top-3 robustness for MATH Precalculus, Number Theory, Counting & Probability.
4. OlympiadBench subfield x length table and a model with both.

Reuses stage1.skill for the tables and the clustered GLM; writes to outputs/stage1/skill/followups/.
"""

import warnings

import numpy as np
import pandas as pd

from stage1 import skill as S

FOLLOWUP_DIR = S.SKILL_DIR / "followups"
MODEL_LABELS = {"base": "base", "acecoder": "AceCoder", "azr": "AZR"}
COLORS = {"AZR − base": "C0", "AZR − AceCoder": "C3", "AceCoder − base": "C2"}


def _logit(p):
    return np.log(p / (1 - p))


def _fit(formula, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return S._fit_cluster(formula, data)


def _three_model_samples(table: pd.DataFrame, benchmark: str, columns: list[str]) -> pd.DataFrame:
    samples = S.sample_table()
    data = samples[samples.benchmark == benchmark].merge(table[["problem_id"] + columns], on="problem_id")
    data["correct"] = data.correct.astype(int)
    return data


# ---------------------------------------------------------------------------
# 1. GSM8K steps
# ---------------------------------------------------------------------------

STEP_BINS = ["0", "1", "2", "3", "4", "5", "6", "7", "8+"]


def step_bin(steps: pd.Series) -> pd.Series:
    return steps.map(lambda s: None if pd.isna(s) else ("8+" if s >= 8 else str(int(s))))


def gsm8k_step_accuracy(table: pd.DataFrame) -> pd.DataFrame:
    """Per step bin: n, each model's mean p-hat with a bootstrap CI, and the three mean deltas."""
    gsm = table[table.benchmark == "gsm8k"].assign(step_bin=lambda t: step_bin(t.n_calc_steps))
    rows = []
    for value in STEP_BINS:
        group = gsm[gsm.step_bin == value]
        row = {"step_bin": value, "n": len(group)}
        for model in S.MODELS:
            mean, lo, hi = S.bootstrap_mean(group[f"phat_{model}"])
            row.update({f"acc_{model}": mean, f"acc_{model}_lo": lo, f"acc_{model}_hi": hi})
        for contrast, (_, _, delta) in S.CONTRASTS.items():
            row[f"delta {contrast}"] = group[delta].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def gsm8k_short_vs_long(table: pd.DataFrame, include_zero: bool = False) -> pd.DataFrame:
    """1-3 vs 4+ steps. Raw: mean delta per group and the difference (bootstrap within groups).
    Log-odds: per-group gain and the difference from correct ~ long * treat, clustered by problem.
    Also the 'aggregate' log-odds gain logit(mean p_winner) - logit(mean p_loser) per group."""
    gsm = table[table.benchmark == "gsm8k"]
    low = 0 if include_zero else 1
    gsm = gsm[gsm.n_calc_steps >= low].assign(long=lambda t: (t.n_calc_steps >= 4).astype(int))
    rng = np.random.default_rng(S.SEED)
    rows = []
    for contrast, (winner, loser, delta) in S.CONTRASTS.items():
        short, long_ = gsm[gsm.long == 0], gsm[gsm.long == 1]
        boot_s = rng.integers(0, len(short), (S.N_BOOT, len(short)))
        boot_l = rng.integers(0, len(long_), (S.N_BOOT, len(long_)))
        diffs = long_[delta].to_numpy()[boot_l].mean(1) - short[delta].to_numpy()[boot_s].mean(1)
        data = S._pair_samples(gsm, "gsm8k", winner, loser, ["long"])
        fit = _fit("correct ~ long * treat", data)
        cov = fit.cov_params()
        gain_long = fit.params["treat"] + fit.params["long:treat"]
        se_long = np.sqrt(cov.loc["treat", "treat"] + cov.loc["long:treat", "long:treat"]
                          + 2 * cov.loc["treat", "long:treat"])
        ci_int = fit.conf_int().loc["long:treat"]
        ci_short = fit.conf_int().loc["treat"]
        rows.append({
            "contrast": contrast, "short_bins": f"{low}–3", "n_short": len(short), "n_long": len(long_),
            f"acc_{loser}_short": short[f"phat_{loser}"].mean(), f"acc_{loser}_long": long_[f"phat_{loser}"].mean(),
            "raw_gain_short": short[delta].mean(), "raw_gain_long": long_[delta].mean(),
            "raw_diff": long_[delta].mean() - short[delta].mean(),
            "raw_diff_lo": np.quantile(diffs, 0.025), "raw_diff_hi": np.quantile(diffs, 0.975),
            "lo_gain_short": fit.params["treat"], "lo_gain_short_lo": ci_short[0], "lo_gain_short_hi": ci_short[1],
            "lo_gain_long": gain_long, "lo_gain_long_lo": gain_long - 1.96 * se_long,
            "lo_gain_long_hi": gain_long + 1.96 * se_long,
            "lo_diff": fit.params["long:treat"], "lo_diff_lo": ci_int[0], "lo_diff_hi": ci_int[1],
            "lo_diff_p": fit.pvalues["long:treat"],
        })
    return pd.DataFrame(rows)


def plot_gsm8k_steps(acc: pd.DataFrame, path) -> str:
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(acc))
    for k, model in enumerate(S.MODELS):
        y = acc[f"acc_{model}"]
        ax1.errorbar(x + (k - 1) * 0.12, y, yerr=[y - acc[f"acc_{model}_lo"], acc[f"acc_{model}_hi"] - y],
                     fmt="o-", ms=4, capsize=2, label=MODEL_LABELS[model])
        ax2.plot(x, _logit(y.clip(1e-3, 1 - 1e-3)), "o-", ms=4, label=MODEL_LABELS[model])
    for ax, label in [(ax1, "mean p̂ (95% bootstrap CI)"), (ax2, "logit(mean p̂)")]:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(acc.step_bin, acc.n)], fontsize=8)
        ax.set_xlabel("GSM8K calculator steps in reference solution")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax1.set_title("Accuracy per step count (raw)", fontsize=10)
    ax2.set_title("Same, log-odds scale", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


# ---------------------------------------------------------------------------
# 2. Per-subject gains, joint model, heterogeneity
# ---------------------------------------------------------------------------

SUBJECT_SPECS = {"math500": "math_subject", "olympiadbench": "olympiad_subfield"}


def joint_subject_model(table: pd.DataFrame, benchmark: str):
    """correct ~ C(cat) * C(model, base reference) [+ C(math_level)], all three models, clustered by
    problem. Returns (per-subject log-odds gains for each contrast, Wald tests)."""
    cat = SUBJECT_SPECS[benchmark]
    level = benchmark == "math500"
    data = _three_model_samples(table, benchmark, [cat] + (["math_level"] if level else []))
    data = data.rename(columns={cat: "cat"})
    data["ace"] = (data.model == "acecoder").astype(int)
    data["azr"] = (data.model == "azr").astype(int)
    formula = "correct ~ C(cat) + C(cat):ace + C(cat):azr" + (" + C(math_level)" if level else "")
    fit = _fit(formula, data)
    values = sorted(data.cat.unique())
    params, cov = fit.params, fit.cov_params()

    def term(v, m):
        return f"C(cat)[{v}]:{m}"

    rows = []
    gains = {}
    for contrast, weights in {"AZR − base": {"azr": 1}, "AceCoder − base": {"ace": 1},
                              "AZR − AceCoder": {"azr": 1, "ace": -1}}.items():
        est, var = [], []
        for v in values:
            names = [term(v, m) for m in weights]
            w = np.array(list(weights.values()), dtype=float)
            e = float(w @ params[names])
            s2 = float(w @ cov.loc[names, names].to_numpy() @ w)
            est.append(e)
            var.append(s2)
            rows.append({"benchmark": benchmark, "contrast": contrast, "value": v,
                         "n_problems": int(table[(table.benchmark == benchmark) & (table[cat] == v)].shape[0]),
                         "log_odds_gain": e, "ci_low": e - 1.96 * np.sqrt(s2), "ci_high": e + 1.96 * np.sqrt(s2)})
        gains[contrast] = (np.array(est), np.array(var))
    gains_frame = pd.DataFrame(rows)

    # Wald tests on the joint fit: each contrast's gains equal across subjects; and AZR vs AceCoder
    # profiles parallel (= AZR - AceCoder gains equal across subjects).
    tests = []
    restr = {
        "AZR − base": [f"{term(values[0], 'azr')} = {term(v, 'azr')}" for v in values[1:]],
        "AceCoder − base": [f"{term(values[0], 'ace')} = {term(v, 'ace')}" for v in values[1:]],
        "AZR − AceCoder": [f"{term(values[0], 'azr')} - {term(values[0], 'ace')} = {term(v, 'azr')} - {term(v, 'ace')}"
                           for v in values[1:]],
    }
    for contrast, r in restr.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wald = fit.wald_test(", ".join(r), scalar=True)
        est, var = gains[contrast]
        tau, tau_lo, tau_hi, q, i2 = tau_q_profile(est, var)
        tests.append({"benchmark": benchmark, "contrast": contrast, "k": len(values),
                      "wald_chi2": float(wald.statistic), "df": len(values) - 1, "p_equal_gains": float(wald.pvalue),
                      "cochran_Q": q, "I2": i2, "tau": tau, "tau_ci_low": tau_lo, "tau_ci_high": tau_hi,
                      "mean_se": float(np.sqrt(var).mean())})
    return gains_frame, pd.DataFrame(tests)


def tau_q_profile(est: np.ndarray, var: np.ndarray) -> tuple[float, float, float, float, float]:
    """Between-subject SD of the gains (DerSimonian-Laird point estimate, Q-profile 95% CI).
    Treats per-subject gains as independent (disjoint problem sets)."""
    from scipy.optimize import brentq
    from scipy.stats import chi2

    k = len(est)
    w = 1 / var
    mu = (w * est).sum() / w.sum()
    q = float((w * (est - mu) ** 2).sum())
    tau2_dl = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))

    def q_gen(t2):
        wt = 1 / (var + t2)
        m = (wt * est).sum() / wt.sum()
        return float((wt * (est - m) ** 2).sum())

    def solve(target):
        if q_gen(0.0) < target:
            return 0.0
        return brentq(lambda t2: q_gen(t2) - target, 0.0, 100.0)

    lo = solve(chi2.ppf(0.975, k - 1))
    hi = solve(chi2.ppf(0.025, k - 1))
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return float(np.sqrt(tau2_dl)), float(np.sqrt(lo)), float(np.sqrt(hi)), q, i2


def raw_subject_heterogeneity(table: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    """Same tau / Q-profile on the raw scale: per-subject mean delta with its sampling variance."""
    from scipy.stats import chi2

    cat = SUBJECT_SPECS[benchmark]
    sub = table[table.benchmark == benchmark]
    rows = []
    for contrast, (_, _, delta) in S.CONTRASTS.items():
        g = sub.groupby(cat)[delta]
        est, var = g.mean().to_numpy(), (g.var(ddof=1) / g.size()).to_numpy()
        tau, lo, hi, q, i2 = tau_q_profile(est, var)
        rows.append({"benchmark": benchmark, "contrast": contrast, "k": len(est), "cochran_Q": q,
                     "p_Q": float(chi2.sf(q, len(est) - 1)),
                     "I2": i2, "tau": tau, "tau_ci_low": lo, "tau_ci_high": hi,
                     "mean_se": float(np.sqrt(var).mean()), "range_of_means": float(est.max() - est.min())})
    return pd.DataFrame(rows)


def plot_subject_gains(raw: pd.DataFrame, logodds: pd.DataFrame, benchmark: str, path) -> str:
    import matplotlib.pyplot as plt

    raw = raw[(raw.benchmark == benchmark) & (raw.category == SUBJECT_SPECS[benchmark])]
    lo = logodds[logodds.benchmark == benchmark]
    order = (raw[raw.contrast == "AZR − base"].sort_values("mean_delta", ascending=False).value.tolist())
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.9 + 0.5 * len(order) * 1.2), sharey=True)
    for ax, frame, col, xlabel in [(axes[0], raw, "mean_delta", "mean Δ p̂ (95% bootstrap CI)"),
                                   (axes[1], lo, "log_odds_gain", "log-odds gain, joint 3-model fit (95% CI)")]:
        for k, (contrast, color) in enumerate(COLORS.items()):
            rows = frame[frame.contrast == contrast].set_index("value").loc[order]
            y = np.arange(len(order)) + (k - 1) * 0.25
            ax.errorbar(rows[col], y, xerr=[rows[col] - rows.ci_low, rows.ci_high - rows[col]],
                        fmt="o", color=color, ms=4, capsize=2, label=contrast)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=0.3)
    n = raw.drop_duplicates("value").set_index("value").n
    axes[0].set_yticks(np.arange(len(order)))
    axes[0].set_yticklabels([f"{v} (n={int(n[v])})" for v in order], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"{benchmark}: per-subject gains, all three contrasts on one scale", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


# ---------------------------------------------------------------------------
# 3. Leave-one-out robustness
# ---------------------------------------------------------------------------

ROBUST_SUBJECTS = ["Precalculus", "Number Theory", "Counting & Probability"]


def _logodds_gain(sub: pd.DataFrame, winner: str, loser: str) -> float:
    """Aggregate log-odds gain: logit(mean p_winner) - logit(mean p_loser) (no level FE)."""
    pw, pl = sub[f"phat_{winner}"].mean(), sub[f"phat_{loser}"].mean()
    return float(_logit(np.clip(pw, 1e-3, 1 - 1e-3)) - _logit(np.clip(pl, 1e-3, 1 - 1e-3)))


def subject_robustness(table: pd.DataFrame, subjects=ROBUST_SUBJECTS, n_drop: int = 3) -> pd.DataFrame:
    math = table[table.benchmark == "math500"]
    rows = []
    for subject in subjects:
        sub = math[math.math_subject == subject]
        rest = math[math.math_subject != subject]
        for contrast, (winner, loser, delta) in S.CONTRASTS.items():
            full = sub[delta].mean()
            loo = np.array([sub[delta].drop(i).mean() for i in sub.index])
            top = sub[delta].nlargest(n_drop)
            dropped = sub.drop(top.index)
            means_all = math.groupby("math_subject")[delta].mean()
            # rank among the 7 subjects after dropping this subject's top wins
            means_drop = means_all.copy()
            means_drop[subject] = dropped[delta].mean()
            # fairer comparison: every subject loses its own top n_drop wins
            all_dropped = math.groupby("math_subject")[delta].apply(lambda d: d.drop(d.nlargest(n_drop).index).mean())
            mean, lo, hi = S.bootstrap_mean(dropped[delta])
            rows.append({
                "subject": subject, "contrast": contrast, "n": len(sub),
                "full_mean": full, "rank_full": int(means_all.rank(ascending=False)[subject]),
                "loo_min": loo.min(), "loo_max": loo.max(),
                "loo_min_drops": sub.loc[sub.index[loo.argmax()], "problem_id"],
                "top_wins": ", ".join(f"{v:.2f}" for v in top),
                f"drop_top{n_drop}_mean": mean, f"drop_top{n_drop}_ci_low": lo, f"drop_top{n_drop}_ci_high": hi,
                f"rank_drop_top{n_drop}": int(means_drop.rank(ascending=False)[subject]),
                "other_subjects_mean": rest[delta].mean(),
                f"other_subjects_drop_top{n_drop}_mean": float(all_dropped.drop(subject).mean()),
                f"rank_all_drop_top{n_drop}": int(all_dropped.rank(ascending=False)[subject]),
                "logodds_full": _logodds_gain(sub, winner, loser),
                f"logodds_drop_top{n_drop}": _logodds_gain(dropped, winner, loser),
            })
    return pd.DataFrame(rows)


def h2_drop_top(table: pd.DataFrame, n_drop: int = 3) -> pd.DataFrame:
    """H2 MATH contrast ((NT + C&P) - Geometry) after dropping the n_drop biggest wins from each of
    NT and C&P (per contrast)."""
    math = table[table.benchmark == "math500"]
    rng = np.random.default_rng(S.SEED)
    rows = []
    for contrast, (_, _, delta) in S.CONTRASTS.items():
        high = []
        for subject in ["Number Theory", "Counting & Probability"]:
            sub = math[math.math_subject == subject]
            high.append(sub.drop(sub[delta].nlargest(n_drop).index))
        hi = pd.concat(high)[delta].to_numpy()
        lo = math[math.math_subject == "Geometry"][delta].to_numpy()
        boots = (hi[rng.integers(0, len(hi), (S.N_BOOT, len(hi)))].mean(1)
                 - lo[rng.integers(0, len(lo), (S.N_BOOT, len(lo)))].mean(1))
        rows.append({"contrast": contrast, "n_high": len(hi), "n_low": len(lo), "diff": hi.mean() - lo.mean(),
                     "ci_low": np.quantile(boots, 0.025), "ci_high": np.quantile(boots, 0.975)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. OlympiadBench subfield x length
# ---------------------------------------------------------------------------

LEN_ORDER = ["short", "medium", "long"]


def olympiad_subfield_by_length(table: pd.DataFrame) -> pd.DataFrame:
    oly = table[table.benchmark == "olympiadbench"]
    out = []
    for contrast, (_, _, delta) in S.CONTRASTS.items():
        mean = oly.pivot_table(index="olympiad_subfield", columns="problem_len_tertile", values=delta,
                               aggfunc="mean")[LEN_ORDER]
        n = oly.pivot_table(index="olympiad_subfield", columns="problem_len_tertile", values=delta,
                            aggfunc="size")[LEN_ORDER]
        cells = mean.round(3).astype(str) + " (" + n.fillna(0).astype(int).astype(str) + ")"
        cells["all"] = oly.groupby("olympiad_subfield")[delta].mean().round(3).astype(str)
        out.append(cells.assign(contrast=contrast).reset_index())
    lengths = oly.groupby("olympiad_subfield").problem_len_tokens.describe()[["count", "25%", "50%", "75%"]]
    lengths = lengths.assign(contrast="problem length (tokens): n / q25 / median / q75").reset_index()
    return pd.concat(out, ignore_index=True), lengths


def olympiad_accuracy(table: pd.DataFrame) -> pd.DataFrame:
    """Mean p-hat per model by subfield and by length tertile (headroom context)."""
    oly = table[table.benchmark == "olympiadbench"]
    cols = [f"phat_{m}" for m in S.MODELS]
    by_sub = oly.groupby("olympiad_subfield")[cols].mean().assign(n=oly.groupby("olympiad_subfield").size())
    by_len = oly.groupby("problem_len_tertile")[cols].mean().loc[LEN_ORDER].assign(
        n=oly.groupby("problem_len_tertile").size())
    return pd.concat([by_sub.assign(group="subfield"), by_len.assign(group="length")]).reset_index(names="value")


def olympiad_joint_model(table: pd.DataFrame) -> pd.DataFrame:
    """Gain (treat) modelled as additive in Algebra and length, compared with each alone.
    Length enters as a short-tertile indicator and, separately, as log2 tokens (centred)."""
    oly = table[table.benchmark == "olympiadbench"].copy()
    oly["algebra"] = (oly.olympiad_subfield == "Algebra").astype(int)
    oly["short"] = (oly.problem_len_tertile == "short").astype(int)
    oly["log2_len"] = np.log2(oly.problem_len_tokens) - np.log2(oly.problem_len_tokens).mean()
    rows = []
    specs = {
        "algebra only": ["algebra"],
        "short only": ["short"],
        "algebra + short": ["algebra", "short"],
        "log2 length only": ["log2_len"],
        "algebra + log2 length": ["algebra", "log2_len"],
        "subfield (4) + short": ["C(olympiad_subfield)", "short"],
    }
    for contrast, (winner, loser, _) in S.CONTRASTS.items():
        data = S._pair_samples(oly, "olympiadbench", winner, loser,
                               ["algebra", "short", "log2_len", "olympiad_subfield"])
        for name, terms in specs.items():
            main = " + ".join(terms)
            inter = " + ".join(f"{t}:treat" for t in terms)
            fit = _fit(f"correct ~ {main} + treat + {inter}", data)
            ci = fit.conf_int()
            for pname in [p for p in fit.params.index if p.endswith(":treat")]:
                rows.append({"contrast": contrast, "model": name, "term": pname.replace(":treat", " × treat"),
                             "log_odds": fit.params[pname], "ci_low": ci.loc[pname, 0],
                             "ci_high": ci.loc[pname, 1], "p": fit.pvalues[pname]})
    return pd.DataFrame(rows)
