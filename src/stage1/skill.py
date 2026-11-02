"""Skill analysis: which discovery problems AZR gains on (CPU only, discovery split only).

Pre-registered hypotheses: reports/skill_hypotheses.md. Everything reads existing Stage 1 outputs
(the discovery split and the qwen-boxed samples with their stored harness grades) and writes to
outputs/stage1/skill/.
"""

import json
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from stage1.config import STAGE1_OUTPUT

SKILL_DIR = STAGE1_OUTPUT / "skill"
MODELS = ["base", "acecoder", "azr"]
BENCHMARKS = ["gsm8k", "math500", "minerva_math", "olympiadbench"]
# name -> (winner, loser, column)
CONTRASTS = {
    "AZR − base": ("azr", "base", "delta_base"),
    "AZR − AceCoder": ("azr", "acecoder", "delta_ace"),
    "AceCoder − base": ("acecoder", "base", "delta_acebase"),
}
WIN_CUTOFF = 0.375
N_BOOT = 10_000
SEED = 0

# ---------------------------------------------------------------------------
# Code-like reasoning detector (spec Step 1)
# ---------------------------------------------------------------------------

_CODE_PATTERNS = [
    re.compile(r"```"),
    re.compile(r"\bdef "),
    re.compile(r"\bprint\("),
    re.compile(r"\breturn "),
    re.compile(r"\bfor\b[^\n]*\bin range"),
    re.compile(r"\bwhile "),
]
_ASSIGNMENT = re.compile(r"^\s*[A-Za-z_]\w*\s*=\s*.+$", re.MULTILINE)


def has_code_keyword(text: str) -> bool:
    """Post-hoc strict variant: fenced block or code keyword only (no assignment-line rule)."""
    return any(p.search(text) for p in _CODE_PATTERNS)


def is_code_like(text: str) -> bool:
    """Fenced block, a code keyword, or >= 3 program-style assignment lines."""
    if any(p.search(text) for p in _CODE_PATTERNS):
        return True
    return len(_ASSIGNMENT.findall(text)) >= 3


# ---------------------------------------------------------------------------
# Answer type and other computed metadata
# ---------------------------------------------------------------------------

_INT = re.compile(r"^[-+]?(\d+|\d{1,3}(,\d{3})+)$")
_DEC = re.compile(r"^[-+]?(\d+\.\d*|\.\d+|\d+(\.\d+)?e[-+]?\d+)$", re.IGNORECASE)
_FRAC = re.compile(r"^[-+]?(\\d?frac\{\d+\}\{\d+\}|\d+/\d+)$")


def _top_level_comma(s: str) -> bool:
    depth = 0
    for c in s:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth <= 1:
            return True
    return False


def answer_type(gold: str) -> str:
    s = gold.strip().replace(" ", "").replace("$", "")
    s = re.sub(r"\\(left|right)", "", s)
    if _INT.match(s):
        return "integer"
    if _DEC.match(s):
        return "decimal"
    if _FRAC.match(s):
        return "fraction"
    # Drop LaTeX environments, \text{...} and \commands before looking for words or variables.
    bare = re.sub(r"\\(begin|end)\{[A-Za-z*]*\}", "", s)
    bare = re.sub(r"\\text\{([^}]*)\}", r"\1", bare)  # keep the words inside \text{}
    bare = re.sub(r"\\[A-Za-z]+", "", bare)
    if re.search(r"[A-Za-z]{3,}", bare):
        return "text"
    if "\\cup" in s or (
        len(s) > 2 and s[0] in "([" and s[-1] in ")]" and ("\\infty" in s or s[0] + s[-1] in {"(]", "[)"})
    ):
        return "interval"
    if "pmatrix" in s or s.startswith("\\{") or _top_level_comma(s):
        return "tuple_or_set"
    return "expression"  # contains a variable, a LaTeX operator, or anything else


_UNIT_WORDS = (
    r"cm|mm|km|m|nm|pc|kpc|Mpc|s|sec|seconds?|K|eV|keV|MeV|J|kJ|erg|ergs|Hz|W|N|Pa|kg|g|mol|"
    r"radians?|degrees?|arcsec(onds)?|angstroms?|magnitudes?|years?|yr|days?|hours?|bits?(/s)?|"
    r"kcal|cal|L|ml|M|atm|V|A|C|T|percent|dollars?"
)
_UNIT_AFTER = re.compile(
    r"^\s*(\\quad|\\,|\\;|~|\s)*(\\mathrm|\\text|\\AA|\\rm|\\mu|(" + _UNIT_WORDS + r")\b)"
)


def _last_boxed(solution: str) -> tuple[str, str] | None:
    """(content, text after) for the last \\boxed{...} in a reference solution."""
    start = solution.rfind("\\boxed{")
    if start == -1:
        return None
    i, depth = start + len("\\boxed{"), 1
    while i < len(solution) and depth:
        depth += {"{": 1, "}": -1}.get(solution[i], 0)
        i += 1
    return solution[start + 7:i - 1], solution[i:i + 60]


def minerva_has_units(solution: str) -> bool:
    """The reference answer carries a unit, inside the final box or right after it."""
    found = _last_boxed(solution)
    if found is None:
        return False
    content, after = found
    if re.search(r"\\mathrm|\\text|\\AA", content):
        return True
    after = re.sub(r"^\s*\$?\s*", "", after)
    return bool(_UNIT_AFTER.match(after))


_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def gsm8k_features(question: str, reference: str) -> dict:
    numbers = [float(n.replace(",", "")) for n in _NUMBER.findall(question)]
    return {
        "n_calc_steps": len(re.findall(r"<<[^>]*>>", reference)),
        "max_number": max(numbers) if numbers else np.nan,
        "n_numbers": len(numbers),
    }


def minerva_course(kind: str) -> str:
    return re.sub(r"\s*\(.*$", "", kind).strip()


# ---------------------------------------------------------------------------
# Per-problem table
# ---------------------------------------------------------------------------


def load_discovery() -> list[dict]:
    path = STAGE1_OUTPUT / "splits" / "discovery.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert all(r["split"] == "discovery" for r in rows)
    return rows


def metadata_inventory() -> pd.DataFrame:
    """Which source fields exist per benchmark, with their number of distinct values."""
    rows = []
    for benchmark, group in pd.DataFrame(load_discovery()).groupby("benchmark"):
        sources = group.source.tolist()
        for key in sorted({k for s in sources for k in s}):
            values = [str(s.get(key)) for s in sources]
            rows.append({"benchmark": benchmark, "field": key, "present": sum(key in s for s in sources),
                         "distinct": len(set(values)),
                         "examples": ", ".join(sorted(set(values))[:6])[:120] if len(set(values)) <= 12 else ""})
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def sample_table() -> pd.DataFrame:
    """One row per (model, problem, sample): correct, label, length, code flag."""
    keep = []
    for model in MODELS:
        with (STAGE1_OUTPUT / "samples_qwenboxed" / model / "results.jsonl").open() as handle:
            for line in handle:
                r = json.loads(line)
                keep.append((model, r["problem_id"], r["benchmark"], r["sample_idx"], bool(r["correct"]),
                             r["failure_label"], r["num_output_tokens"], is_code_like(r["text"]),
                             has_code_keyword(r["text"])))
    frame = pd.DataFrame(keep, columns=["model", "problem_id", "benchmark", "sample_idx", "correct",
                                        "failure_label", "num_output_tokens", "code_like",
                                        "code_keyword"])
    counts = frame.groupby(["model", "problem_id"]).size()
    assert (counts == 16).all() and frame.problem_id.nunique() == 1383
    return frame


def build_problem_features(tokenizer) -> pd.DataFrame:
    discovery = load_discovery()
    rows = []
    for r in discovery:
        src, b = r["source"], r["benchmark"]
        row = {"problem_id": r["problem_id"], "benchmark": b, "gold_answer": r["gold_answer"],
               "answer_type": answer_type(r["gold_answer"]),
               "problem_len_tokens": len(tokenizer.encode(r["question"], add_special_tokens=False))}
        if b == "math500":
            row.update(math_subject=src["subject"], math_level=int(src["level"]))
        elif b == "olympiadbench":
            row.update(olympiad_subfield=src["subfield"], olympiad_answer_type=src["answer_type"],
                       olympiad_multiple_answer=src["is_multiple_answer"] in (True, "True"))
        elif b == "minerva_math":
            row.update(minerva_course=minerva_course(src["type"]),
                       answer_has_units=minerva_has_units(src["solution"]))
        elif b == "gsm8k":
            row.update(gsm8k_features(src["question"], src["answer"]))
        rows.append(row)
    table = pd.DataFrame(rows)

    samples = sample_table()
    behaviour = samples.groupby(["problem_id", "model"]).agg(
        phat=("correct", "mean"), code_use_rate=("code_like", "mean"),
        mean_len=("num_output_tokens", "mean"),
        trunc_rate=("failure_label", lambda x: (x == "truncated").mean()),
        noans_rate=("failure_label", lambda x: (x == "no_answer").mean()),
    ).unstack("model")
    behaviour.columns = [f"{metric}_{model}" for metric, model in behaviour.columns]
    table = table.merge(behaviour.reset_index(), on="problem_id", how="left")
    table["delta_base"] = table.phat_azr - table.phat_base
    table["delta_ace"] = table.phat_azr - table.phat_acecoder
    table["delta_acebase"] = table.phat_acecoder - table.phat_base

    # Cross-check against the Step 2 p-hat table.
    phat = pd.read_csv(STAGE1_OUTPUT / "phat_qwenboxed.csv").set_index("problem_id")
    joined = table.set_index("problem_id")
    for model in MODELS:
        assert np.allclose(joined[f"phat_{model}"], phat.loc[joined.index, f"phat_{model}"])
    table["problem_len_tertile"] = table.groupby("benchmark").problem_len_tokens.transform(
        lambda x: pd.qcut(x, 3, labels=["short", "medium", "long"]).astype(str))
    return table


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------


def bootstrap_mean(values, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def category_means(table: pd.DataFrame, benchmark: str, column: str) -> pd.DataFrame:
    subset = table[(table.benchmark == benchmark) & table[column].notna()]
    rows = []
    for contrast, (_, _, delta) in CONTRASTS.items():
        for value, group in subset.groupby(column):
            mean, lo, hi = bootstrap_mean(group[delta])
            rows.append({"benchmark": benchmark, "category": column, "value": str(value),
                         "contrast": contrast, "n": len(group), "mean_delta": mean,
                         "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


# ---------------------------------------------------------------------------
# Analyses (spec Step 2)
# ---------------------------------------------------------------------------

CATEGORIES = {
    "gsm8k": ["n_calc_steps_bin", "max_number_tertile", "n_numbers_bin", "problem_len_tertile"],
    "math500": ["math_subject", "math_level", "answer_type", "problem_len_tertile"],
    "minerva_math": ["minerva_course", "answer_has_units", "answer_type", "problem_len_tertile"],
    "olympiadbench": ["olympiad_subfield", "olympiad_multiple_answer", "answer_type", "problem_len_tertile"],
}
MIN_PROBLEMS_FOR_REGRESSION = 5


def add_bins(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table["math_level"] = table.math_level.map(lambda v: None if pd.isna(v) else str(int(v)))
    steps = table.n_calc_steps
    table["n_calc_steps_bin"] = np.where(
        steps.isna(), None, np.where(steps >= 5, "5+", steps.fillna(-1).astype(int).astype(str)))
    gsm = (table.benchmark == "gsm8k") & table.max_number.notna()  # 11 questions spell all numbers out
    table["max_number_tertile"] = None
    table.loc[gsm, "max_number_tertile"] = pd.qcut(
        table.loc[gsm, "max_number"].rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)
    n = table.n_numbers
    table["n_numbers_bin"] = np.where(n.isna(), None, np.where(n >= 6, "6+", np.where(n <= 2, "≤2", n.fillna(-1).astype(int).astype(str))))
    return table


def analysis_a(table: pd.DataFrame) -> pd.DataFrame:
    parts = [category_means(table, b, c) for b, cols in CATEGORIES.items() for c in cols]
    return pd.concat(parts, ignore_index=True)


def forest_plots(means: pd.DataFrame, path_prefix) -> list:
    import matplotlib.pyplot as plt

    paths = []
    colors = {"AZR − base": "C0", "AZR − AceCoder": "C3", "AceCoder − base": "C2"}
    for benchmark, sub in means.groupby("benchmark"):
        cats = CATEGORIES[benchmark]
        heights = [sub[sub.category == c].value.nunique() for c in cats]
        fig, axes = plt.subplots(len(cats), 1, figsize=(7, 1.0 + 0.55 * sum(heights)),
                                 gridspec_kw={"height_ratios": heights}, sharex=True)
        for ax, cat in zip(np.atleast_1d(axes), cats):
            part = sub[sub.category == cat]
            values = list(dict.fromkeys(part.sort_values("value").value))
            for k, (contrast, color) in enumerate(colors.items()):
                rows = part[part.contrast == contrast].set_index("value").loc[values]
                y = np.arange(len(values)) + (k - 1) * 0.25
                ax.errorbar(rows.mean_delta, y, xerr=[rows.mean_delta - rows.ci_low, rows.ci_high - rows.mean_delta],
                            fmt="o", color=color, ms=4, capsize=2, label=contrast)
            ax.set_yticks(np.arange(len(values)))
            ax.set_yticklabels([f"{v} (n={int(part[part.value == v].n.iloc[0])})" for v in values], fontsize=8)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_title(cat, fontsize=9, loc="left")
            ax.invert_yaxis()
        np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower right")
        np.atleast_1d(axes)[-1].set_xlabel("mean Δ p̂ (95% bootstrap CI)")
        fig.suptitle(benchmark)
        fig.tight_layout()
        path = f"{path_prefix}_{benchmark}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def _pair_samples(table: pd.DataFrame, benchmark: str, winner: str, loser: str, columns: list[str]) -> pd.DataFrame:
    samples = sample_table()
    samples = samples[(samples.benchmark == benchmark) & samples.model.isin([winner, loser])]
    data = samples.merge(table[["problem_id"] + columns], on="problem_id")
    data["treat"] = (data.model == winner).astype(int)
    data["correct"] = data.correct.astype(int)
    return data


def _fit_cluster(formula: str, data: pd.DataFrame):
    import statsmodels.formula.api as smf
    import statsmodels.api as sm

    groups = pd.factorize(data.problem_id)[0]
    return smf.glm(formula, data, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups})


def analysis_b(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-category log-odds gain (C(cat):treat), clustered by problem; level FE where available."""
    import warnings

    rows, tests = [], []
    for benchmark, cols in CATEGORIES.items():
        for cat in cols:
            sub = table[(table.benchmark == benchmark) & table[cat].notna()]
            sizes = sub[cat].astype(str).value_counts()
            keep = sizes[sizes >= MIN_PROBLEMS_FOR_REGRESSION].index
            sub = sub[sub[cat].astype(str).isin(keep)]
            if len(keep) < 2:
                continue
            level = benchmark == "math500" and cat != "math_level"
            for contrast, (winner, loser, _) in CONTRASTS.items():
                data = _pair_samples(sub.assign(cat=sub[cat].astype(str)), benchmark, winner, loser,
                                     ["cat"] + (["math_level"] if level else []))
                formula = "correct ~ C(cat) + C(cat):treat" + (" + C(math_level)" if level else "")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = _fit_cluster(formula, data)
                names = [n for n in fit.params.index if n.endswith(":treat")]
                ci = fit.conf_int()
                for name in names:
                    rows.append({"benchmark": benchmark, "category": cat, "contrast": contrast,
                                 "value": name.split("[")[1].split("]")[0],
                                 "n_problems": int(sizes[name.split("[")[1].split("]")[0]]),
                                 "log_odds_gain": fit.params[name], "ci_low": ci.loc[name, 0],
                                 "ci_high": ci.loc[name, 1], "p": fit.pvalues[name]})
                # Wald test: all per-category gains equal (heterogeneity).
                if len(names) >= 2:
                    restriction = " , ".join(f"{names[0]} = {n}" for n in names[1:])
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        wald = fit.wald_test(restriction, scalar=True)
                    tests.append({"benchmark": benchmark, "category": cat, "contrast": contrast,
                                  "k": len(names), "chi2": float(wald.statistic), "df": len(names) - 1,
                                  "p_equal_gains": float(wald.pvalue)})
    return pd.DataFrame(rows), pd.DataFrame(tests)


def subject_by_level(table: pd.DataFrame) -> pd.DataFrame:
    math = table[table.benchmark == "math500"]
    out = []
    for contrast, (_, _, delta) in CONTRASTS.items():
        pivot = math.pivot_table(index="math_subject", columns="math_level", values=delta,
                                 aggfunc="mean").round(3)
        counts = math.pivot_table(index="math_subject", columns="math_level", values=delta, aggfunc="size")
        cells = pivot.astype(str) + " (" + counts.fillna(0).astype(int).astype(str) + ")"
        cells = cells.where(counts.notna(), "–")
        out.append(cells.assign(contrast=contrast).reset_index())
    return pd.concat(out, ignore_index=True)


def analysis_c(table: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import fisher_exact

    rows = []
    for contrast, (_, _, delta) in CONTRASTS.items():
        for benchmark, cols in CATEGORIES.items():
            sub = table[table.benchmark == benchmark]
            win = sub[delta] >= WIN_CUTOFF
            for cat in cols:
                values = sub[cat].astype(str)
                for value in sorted(values[sub[cat].notna()].unique()):
                    inside = values == value
                    a, b = int((inside & win).sum()), int((inside & ~win).sum())
                    c, d = int((~inside & win).sum()), int((~inside & ~win).sum())
                    odds, p = fisher_exact([[a, b], [c, d]])
                    rows.append({"contrast": contrast, "benchmark": benchmark, "category": cat,
                                 "value": value, "n": a + b, "wins": a, "win_share": a / (a + b),
                                 "rest_win_share": c / (c + d) if c + d else np.nan,
                                 "odds_ratio": odds, "p": p, "underpowered": a < 5})
    frame = pd.DataFrame(rows)
    frame["q"] = frame.groupby("contrast").p.transform(lambda p: benjamini_hochberg(p.to_numpy()))
    return frame


def analysis_d(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """GSM8K: mean Δ by bins, Spearman, and correct ~ treat * x clustered by problem."""
    import warnings
    from scipy.stats import spearmanr

    gsm = table[table.benchmark == "gsm8k"].copy()
    gsm["log10_max_number"] = np.log10(gsm.max_number.clip(lower=1))
    bins = pd.concat([category_means(gsm, "gsm8k", c)
                      for c in ["n_calc_steps_bin", "max_number_tertile", "n_numbers_bin"]])
    rows = []
    for variable in ["n_calc_steps", "log10_max_number", "n_numbers"]:
        for contrast, (winner, loser, delta) in CONTRASTS.items():
            valid = gsm[gsm[variable].notna()]
            rho, p_rho = spearmanr(valid[variable], valid[delta])
            boot = []
            rng = np.random.default_rng(SEED)
            x, y = valid[variable].to_numpy(), valid[delta].to_numpy()
            for _ in range(2000):
                idx = rng.integers(0, len(x), len(x))
                boot.append(spearmanr(x[idx], y[idx])[0])
            data = _pair_samples(gsm, "gsm8k", winner, loser, [variable]).dropna(subset=[variable])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = _fit_cluster(f"correct ~ treat * {variable}", data)
            term = f"treat:{variable}"
            ci = fit.conf_int().loc[term]
            rows.append({"variable": variable, "contrast": contrast, "spearman_rho": rho,
                         "rho_ci_low": np.quantile(boot, 0.025), "rho_ci_high": np.quantile(boot, 0.975),
                         "spearman_p": p_rho, "interaction_log_odds": fit.params[term],
                         "int_ci_low": ci[0], "int_ci_high": ci[1], "int_p": fit.pvalues[term]})
    return bins.reset_index(drop=True), pd.DataFrame(rows)


def analysis_e(table: pd.DataFrame, flag: str = "code_like") -> dict:
    """flag: "code_like" (the spec's detector) or "code_keyword" (post-hoc strict variant)."""
    from scipy.stats import mannwhitneyu, wilcoxon

    samples = sample_table().copy()
    samples["code_like"] = samples[flag]
    if flag != "code_like":
        rate = samples.groupby(["problem_id", "model"]).code_like.mean().unstack("model")
        table = table.drop(columns=[f"code_use_rate_{m}" for m in MODELS]).merge(
            rate.add_prefix("code_use_rate_").reset_index(), on="problem_id")
    rates = []
    for (benchmark, model), group in samples.groupby(["benchmark", "model"]):
        per_problem = group.groupby("problem_id").code_like.mean()
        mean, lo, hi = bootstrap_mean(per_problem)
        rates.append({"benchmark": benchmark, "model": model, "code_use_rate": mean, "ci_low": lo, "ci_high": hi})
    for model, group in samples.groupby("model"):
        mean, lo, hi = bootstrap_mean(group.groupby("problem_id").code_like.mean())
        rates.append({"benchmark": "pooled", "model": model, "code_use_rate": mean, "ci_low": lo, "ci_high": hi})
    rates = pd.DataFrame(rates)

    paired = []
    for benchmark in BENCHMARKS + ["pooled"]:
        sub = table if benchmark == "pooled" else table[table.benchmark == benchmark]
        for other in ["base", "acecoder"]:
            diff = sub.code_use_rate_azr - sub[f"code_use_rate_{other}"]
            mean, lo, hi = bootstrap_mean(diff)
            paired.append({"benchmark": benchmark, "comparison": f"AZR − {other}", "mean_rate_diff": mean,
                           "ci_low": lo, "ci_high": hi})
    paired = pd.DataFrame(paired)

    azr = samples[samples.model == "azr"]
    within = []
    for benchmark in BENCHMARKS + ["pooled"]:
        sub = azr if benchmark == "pooled" else azr[azr.benchmark == benchmark]
        acc = sub.groupby(["problem_id", "code_like"]).correct.mean().unstack()
        both = acc.dropna()
        diff = both[True] - both[False]
        mean, lo, hi = bootstrap_mean(diff)
        p = wilcoxon(diff).pvalue if len(diff) > 0 and (diff != 0).any() else np.nan
        within.append({"benchmark": benchmark, "problems_with_both": len(both),
                       "acc_flagged": both[True].mean(), "acc_unflagged": both[False].mean(),
                       "mean_diff": mean, "ci_low": lo, "ci_high": hi, "wilcoxon_p": p})
    within = pd.DataFrame(within)

    enrichment = []
    rng = np.random.default_rng(SEED)
    for set_name, delta in [("AZR beats base", "delta_base"), ("AZR beats AceCoder", "delta_ace")]:
        for benchmark in BENCHMARKS + ["pooled"]:
            sub = table if benchmark == "pooled" else table[table.benchmark == benchmark]
            win = sub[sub[delta] >= WIN_CUTOFF].code_use_rate_azr.to_numpy()
            rest = sub[sub[delta] < WIN_CUTOFF].code_use_rate_azr.to_numpy()
            boots = [rng.choice(win, len(win)).mean() - rng.choice(rest, len(rest)).mean() for _ in range(N_BOOT)] if len(win) else [np.nan]
            enrichment.append({"win_set": set_name, "benchmark": benchmark, "n_win": len(win),
                               "azr_code_rate_win": win.mean() if len(win) else np.nan,
                               "azr_code_rate_rest": rest.mean(), "diff": (win.mean() - rest.mean()) if len(win) else np.nan,
                               "ci_low": np.nanquantile(boots, 0.025), "ci_high": np.nanquantile(boots, 0.975),
                               "mannwhitney_p": mannwhitneyu(win, rest).pvalue if len(win) else np.nan})
    return {"rates": rates, "paired": paired, "within_azr": within, "enrichment": pd.DataFrame(enrichment)}


def analysis_f(table: pd.DataFrame) -> pd.DataFrame:
    samples = sample_table()
    rows = []
    for set_name, delta, loser in [("AZR beats base", "delta_base", "base"),
                                   ("AZR beats AceCoder", "delta_ace", "acecoder")]:
        for benchmark in BENCHMARKS + ["pooled"]:
            sub = table if benchmark == "pooled" else table[table.benchmark == benchmark]
            ids = set(sub[sub[delta] >= WIN_CUTOFF].problem_id)
            lose = samples[(samples.model == loser) & samples.problem_id.isin(ids)]
            win = samples[(samples.model == "azr") & samples.problem_id.isin(ids)]
            failures = lose[lose.failure_label != "correct"].failure_label.value_counts(normalize=True)
            rows.append({"win_set": set_name, "benchmark": benchmark, "problems": len(ids), "loser": loser,
                         "loser_fail_wrong": failures.get("wrong", 0.0),
                         "loser_fail_truncated": failures.get("truncated", 0.0),
                         "loser_fail_no_answer": failures.get("no_answer", 0.0),
                         "loser_mean_len": lose.num_output_tokens.mean(), "azr_mean_len": win.num_output_tokens.mean()})
    return pd.DataFrame(rows)


def flatness(table: pd.DataFrame) -> pd.DataFrame:
    """H3: SD across categories of mean Δ, AZR − base vs AceCoder − base, stratified bootstrap."""
    specs = [("math500", "math_subject"), ("math500", "math_level"), ("olympiadbench", "olympiad_subfield"),
             ("gsm8k", "n_calc_steps_bin")]
    rows = []
    rng = np.random.default_rng(SEED)
    for benchmark, cat in specs:
        sub = table[(table.benchmark == benchmark) & table[cat].notna()]
        groups = [g for _, g in sub.groupby(cat) if len(g) >= MIN_PROBLEMS_FOR_REGRESSION]
        def spread(gs, col):
            return float(np.std([g[col].mean() for g in gs], ddof=1))
        observed = {c: spread(groups, c) for c in ["delta_base", "delta_acebase", "delta_ace"]}
        diffs = []
        for _ in range(2000):
            resampled = [g.iloc[rng.integers(0, len(g), len(g))] for g in groups]
            diffs.append(spread(resampled, "delta_base") - spread(resampled, "delta_acebase"))
        rows.append({"benchmark": benchmark, "category": cat, "k": len(groups),
                     "sd_azr_base": observed["delta_base"], "sd_ace_base": observed["delta_acebase"],
                     "sd_azr_ace": observed["delta_ace"],
                     "sd_diff_azrbase_minus_acebase": observed["delta_base"] - observed["delta_acebase"],
                     "ci_low": np.quantile(diffs, 0.025), "ci_high": np.quantile(diffs, 0.975)})
    return pd.DataFrame(rows)


def detector_examples(n: int = 10, seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """n random flagged and n unflagged AZR outputs (for checking the detector by eye)."""
    rows = []
    with (STAGE1_OUTPUT / "samples_qwenboxed" / "azr" / "results.jsonl").open() as handle:
        for line in handle:
            r = json.loads(line)
            rows.append((r["problem_id"], r["sample_idx"], r["text"]))
    rng = np.random.default_rng(seed)
    flagged = [r for r in rows if is_code_like(r[2])]
    unflagged = [r for r in rows if not is_code_like(r[2])]
    pick = lambda pool: [dict(zip(["problem_id", "sample_idx", "text"], pool[i]))  # noqa: E731
                         for i in rng.choice(len(pool), n, replace=False)]
    return pick(flagged), pick(unflagged)


H2_GROUPS = {
    "math500": ("math_subject", ["Number Theory", "Counting & Probability"], ["Geometry"]),
    "olympiadbench": ("olympiad_subfield", ["Number Theory", "Combinatorics"], ["Geometry"]),
}


def h2_contrasts(table: pd.DataFrame) -> pd.DataFrame:
    """H2: mean Δ in the predicted subjects minus Geometry, with a bootstrap CI (problems resampled
    within each group), plus the same difference in log-odds gain from a clustered logistic model."""
    import warnings

    rows = []
    rng = np.random.default_rng(SEED)
    for benchmark, (cat, high, low) in H2_GROUPS.items():
        sub = table[table.benchmark == benchmark]
        group = np.where(sub[cat].isin(high), "high", np.where(sub[cat].isin(low), "low", None))
        sub = sub.assign(h2_group=group).dropna(subset=["h2_group"])
        for contrast, (winner, loser, delta) in CONTRASTS.items():
            hi, lo = sub[sub.h2_group == "high"][delta].to_numpy(), sub[sub.h2_group == "low"][delta].to_numpy()
            boots = (hi[rng.integers(0, len(hi), (N_BOOT, len(hi)))].mean(1)
                     - lo[rng.integers(0, len(lo), (N_BOOT, len(lo)))].mean(1))
            data = _pair_samples(sub, benchmark, winner, loser, ["h2_group"])
            data["high"] = (data.h2_group == "high").astype(int)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = _fit_cluster("correct ~ high * treat", data)
            ci = fit.conf_int().loc["high:treat"]
            rows.append({"benchmark": benchmark, "contrast": contrast, "high": " + ".join(high),
                         "n_high": len(hi), "n_low": len(lo), "mean_delta_high": hi.mean(),
                         "mean_delta_low": lo.mean(), "diff": hi.mean() - lo.mean(),
                         "ci_low": np.quantile(boots, 0.025), "ci_high": np.quantile(boots, 0.975),
                         "log_odds_diff": fit.params["high:treat"], "lo_ci_low": ci[0],
                         "lo_ci_high": ci[1], "lo_p": fit.pvalues["high:treat"]})
    return pd.DataFrame(rows)
