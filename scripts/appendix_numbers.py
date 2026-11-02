#!/usr/bin/env python
"""Recompute every number quoted in the paper appendix and write paper/appendix_numbers.csv.

Columns: id, value, source_file, how_computed. Values are recomputed from data files (committed
files where possible; ignored run outputs are named in how_computed). A row whose recomputed value
differs from the claim starts how_computed with "MISMATCH: claimed X"; an unclear claim with "AMBIGUOUS:".
"""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage1.config import STAGE1_OUTPUT
from stage1.step3 import DIVERGENCE_PATH, MARGINS_DIR, TRACES_PATH, file_key

OUT = Path("paper") / "appendix_numbers.csv"
SKILL = STAGE1_OUTPUT / "skill"
FOLLOW = SKILL / "followups"
STEP3 = STAGE1_OUTPUT / "step3"
MODELS = {"base": "base", "acecoder": "AceCoder", "azr": "AZR"}
BENCH = {"gsm8k": "GSM8K", "math500": "MATH-500", "minerva_math": "Minerva", "olympiadbench": "OlympiadBench"}
rows: list[dict] = []
# Flagged rows whose claim was corrected in the Overleaf text afterwards (the note is kept for the record).
RESOLVED = {
    "gsm8k_steps_logodds": "text now says +0.035",
    "candidates_per_problem_median": "text now says median 6.5",
    "decisive_token_types": "text now adds punctuation/whitespace 4%",
}


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(Path.cwd().resolve()))


def add(id_: str, value: str, source, how: str, claimed: str | None = None) -> None:
    if claimed is not None and claimed != value:
        how = f"MISMATCH: claimed {claimed}. " + how
    sources = source if isinstance(source, list) else [source]
    rows.append({"id": id_, "value": value, "source_file": "; ".join(rel(s) for s in sources), "how_computed": how})


def ci(est: float, lo: float, hi: float, fmt: str, sign: bool = True) -> str:
    f = (lambda v: format(v, "+" + fmt)) if sign else (lambda v: format(v, fmt))
    g = lambda v: format(v, fmt).replace("-", "−")
    return f"{f(est).replace('-', '−')} [{g(lo)}, {g(hi)}]"


def paper_values() -> dict:
    tree = ast.parse(Path("scripts/report_qwenboxed.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "PAPER":
            return ast.literal_eval(node.value)
    raise RuntimeError("PAPER not found")


def reproduction() -> None:
    paper = paper_values()
    claimed = {("base", "math500"): "54.6", ("base", "olympiadbench"): "21.6",
               ("acecoder", "math500"): "61.8", ("acecoder", "olympiadbench"): "28.6",
               ("azr", "math500"): "72.4", ("azr", "olympiadbench"): "34.1"}
    claimed_paper = {("base", "math500"): "54.0", ("base", "olympiadbench"): "21.9",
                     ("acecoder", "math500"): "62.8", ("acecoder", "olympiadbench"): "27.4",
                     ("azr", "math500"): "72.6", ("azr", "olympiadbench"): "38.2"}
    for model, name in MODELS.items():
        math_path = STAGE1_OUTPUT / "prompt_elicitation" / model / "grades_harness.jsonl"
        math = pd.read_json(math_path, lines=True)
        oly_path = STAGE1_OUTPUT / "repro_qwenboxed" / model / "results.jsonl"
        oly = pd.read_json(oly_path, lines=True)
        for bench, frame, path, col in [("math500", math, math_path, "correct_harness"),
                                        ("olympiadbench", oly, oly_path, "correct")]:
            add(f"B1_ours_{model}_{bench}", f"{100 * frame[col].mean():.1f}", path,
                f"greedy accuracy = 100 * mean({col}) over {len(frame)} problems (file is git-ignored run output), "
                "as in scripts/report_qwenboxed.py repro_section", claimed[(model, bench)])
            add(f"B1_paper_{model}_{bench}", f"{paper[(model, bench)]:.1f}", Path("scripts/report_qwenboxed.py"),
                "published AZR-paper value, PAPER dict in report_qwenboxed.py (not recomputable from data)",
                claimed_paper[(model, bench)])
        gate_path = STAGE1_OUTPUT / "gsm8k_gate_qwenboxed" / model / "results.jsonl"
        gate = pd.read_json(gate_path, lines=True)
        add(f"B1_gsm8k_gate_{model}", f"{100 * gate.correct.mean():.1f}", gate_path,
            f"greedy accuracy on {len(gate)} GSM8K discovery problems = 100 * mean(correct) (git-ignored run output)",
            {"base": "83.2", "acecoder": "86.5", "azr": "88.8"}[model])


def sampling() -> None:
    path = STAGE1_OUTPUT / "sampling_performance_qwenboxed.csv"
    perf = pd.read_csv(path).set_index(["benchmark", "model"])
    claimed = {"gsm8k": (0.799, 0.853, 0.875), "math500": (0.538, 0.610, 0.710),
               "minerva_math": (0.171, 0.269, 0.301), "olympiadbench": (0.193, 0.245, 0.323)}
    for bench in BENCH:
        for model, c in zip(MODELS, claimed[bench]):
            add(f"B2_sampled_{model}_{bench}", f"{perf.loc[(bench, model), 'sampled_accuracy']:.3f}", path,
                "sampled_accuracy column (16 samples/problem, T=0.6, discovery split; claim from reports/qwenboxed_results.md)",
                f"{c:.3f}")
    acc = perf.sampled_accuracy.unstack()
    gap_base = 100 * (acc.azr - acc.base)
    gap_ace = 100 * (acc.azr - acc.acecoder)
    add("gap_azr_base_range", f"{gap_base.min():.1f}–{gap_base.max():.1f}", path,
        "min–max over the 4 benchmarks of 100 * (sampled_accuracy AZR − base); "
        + ", ".join(f"{BENCH[b]} {v:.1f}" for b, v in gap_base.items()), "7.6–17.2")
    add("gap_azr_acecoder_range", f"{gap_ace.min():.1f}–{gap_ace.max():.1f}", path,
        "min–max over the 4 benchmarks of 100 * (sampled_accuracy AZR − AceCoder); "
        + ", ".join(f"{BENCH[b]} {v:.1f}" for b, v in gap_ace.items()), "2.2–10.0")
    trunc = perf.loc[("minerva_math", "base"), "truncation_share"]
    add("minerva_base_truncation", f"{100 * trunc:.1f}%", [path, STAGE1_OUTPUT / "truncation_flags_qwenboxed.csv"],
        "truncation_share for minerva_math/base (share of base's 16x136 Minerva samples hitting the 8,192-token cap); "
        "same value in truncation_flags_qwenboxed.csv", "14.2%")


def skill() -> None:
    het_path = FOLLOW / "subject_heterogeneity_logodds.csv"
    het = pd.read_csv(het_path).set_index(["benchmark", "contrast"])
    for contrast, key, claim in [("AceCoder − base", "acecoder", "0.00 [0.00, 0.08]"),
                                 ("AZR − base", "azr", "0.29 [0.10, 0.74]")]:
        r = het.loc[("math500", contrast)]
        add(f"tau_math500_{key}", ci(r.tau, r.tau_ci_low, r.tau_ci_high, ".2f", sign=False), het_path,
            f"MATH-500 row '{contrast}': tau (DerSimonian–Laird) [tau_ci_low, tau_ci_high] (Q-profile), "
            "per-subject log-odds gains from the joint three-model fit", claim)
    joint_path = FOLLOW / "subject_logodds_joint.csv"
    joint = pd.read_csv(joint_path)
    ace = joint[(joint.benchmark == "math500") & (joint.contrast == "AceCoder − base")].log_odds_gain
    add("acecoder_subject_gain_range", f"{ace.min():.2f}–{ace.max():.2f}", joint_path,
        f"min–max of log_odds_gain over the 7 MATH-500 subjects, contrast AceCoder − base "
        f"(exact {ace.min():.4f}–{ace.max():.4f}; reports/skill_analysis.md writes 0.34–0.57 in one place, 0.34–0.58 in another)",
        "0.34–0.58")

    rob_path = FOLLOW / "subject_robustness.csv"
    rob = pd.read_csv(rob_path).set_index(["subject", "contrast"]).loc[("Number Theory", "AZR − AceCoder")]
    add("number_theory_drop_top3", f"{rob.drop_top3_mean:.3f} vs {rob.other_subjects_drop_top3_mean:.3f}", rob_path,
        "Number Theory, AZR − AceCoder: drop_top3_mean (NT mean Δp̂ after removing its 3 largest wins) vs "
        "other_subjects_drop_top3_mean (other 6 subjects, each trimmed the same way)", "0.140 vs 0.059")

    h2_path = FOLLOW / "h2_drop_top3.csv"
    h2 = pd.read_csv(h2_path).set_index("contrast").loc["AZR − AceCoder"]
    add("h2_harsh_vs_acecoder", ci(h2["diff"], h2.ci_low, h2.ci_high, ".3f"), [h2_path, SKILL / "H2_subject_contrasts.csv"],
        "h2_drop_top3.csv row AZR − AceCoder: (NT + C&P) − Geometry mean Δp̂ after dropping the top 3 wins of NT and "
        "of C&P, bootstrap 95% CI (untrimmed version in H2_subject_contrasts.csv: +0.122)", "+0.072 [0.019, 0.126]")

    g_path = FOLLOW / "gsm8k_short_vs_long.csv"
    g = pd.read_csv(g_path)
    g0 = g[(g.contrast == "AZR − base") & (g.short_bins == "0–3")].iloc[0]
    g = g[(g.contrast == "AZR − base") & (g.short_bins == "1–3")].iloc[0]
    add("gsm8k_steps_raw", ci(g.raw_diff, g.raw_diff_lo, g.raw_diff_hi, ".3f"), g_path,
        "row AZR − base, short_bins 1–3: raw_diff = raw gain (long, ≥4 steps) − raw gain (short, 1–3 steps) "
        "[raw_diff_lo, raw_diff_hi]", "+0.029 [0.008, 0.050]")
    add("gsm8k_steps_logodds", ci(g.lo_diff, g.lo_diff_lo, g.lo_diff_hi, ".2f"), [g_path, SKILL / "D_gsm8k_trend_tests.csv"],
        f"same row, lo_diff [lo_diff_lo, lo_diff_hi] (log-odds; p = {g.lo_diff_p:.2f}); exact lo_diff = {g.lo_diff:.4f}, "
        f"which rounds to 0.03 (likely a rounding slip; the 0–3-step row gives {g0.lo_diff:+.3f} and p = {g0.lo_diff_p:.2f}, "
        "but the report's p = 0.70 and n = 394 identify the 1–3 row). D_gsm8k_trend_tests.csv holds "
        "the continuous-trend version (n_calc_steps interaction −0.03 [−0.08, 0.02]), not this number",
        "+0.04 [−0.14, 0.21]")

    o_path = FOLLOW / "olympiad_algebra_length_model.csv"
    o = pd.read_csv(o_path)
    o = o[(o.contrast == "AZR − base") & (o.model == "algebra + short") & (o.term == "algebra × treat")].iloc[0]
    add("olympiad_algebra", ci(o.log_odds, o.ci_low, o.ci_high, ".2f"), [o_path, FOLLOW / "olympiad_accuracy.csv"],
        "AZR − base, model 'algebra + short', term algebra × treat (extra log-odds gain on Algebra controlling "
        "for short length); algebra-only model gives +0.24 [0.03, 0.45]", "+0.26 [0.04, 0.48]")

    e_path = SKILL / "E_rates_strict.csv"
    e = pd.read_csv(e_path).set_index(["benchmark", "model"])
    add("code_use_strict", f"AZR {100 * e.loc[('pooled', 'azr'), 'code_use_rate']:.1f}% vs base "
        f"{100 * e.loc[('pooled', 'base'), 'code_use_rate']:.1f}%", e_path,
        "pooled code_use_rate, strict detector (fence or code keyword), AZR and base", "AZR 2.6% vs base 4.5%")

    f_path = SKILL / "F_failure_profile.csv"
    f = pd.read_csv(f_path).set_index(["win_set", "benchmark"])
    a = f.loc[("AZR beats AceCoder", "pooled")]
    add("failure_acecoder_wrong", f"{100 * a.loser_fail_wrong:.0f}% wrong ({a.loser_mean_len:.0f} vs {a.azr_mean_len:.0f} tokens)",
        f_path, "AZR beats AceCoder, pooled: loser_fail_wrong (share of AceCoder failures that are wrong answers); "
        "loser_mean_len (AceCoder) vs azr_mean_len", "95% wrong (811 vs 833 tokens)")
    for bench, claim in [("pooled", "21%"), ("minerva_math", "61%")]:
        b = f.loc[("AZR beats base", bench)]
        add(f"failure_base_format_{bench}", f"{100 * (b.loser_fail_truncated + b.loser_fail_no_answer):.0f}%", f_path,
            f"AZR beats base, {bench}: loser_fail_truncated + loser_fail_no_answer (share of base failures that are "
            "format failures)", claim)


def divergence() -> None:
    table = pd.read_parquet(DIVERGENCE_PATH)
    traces = [json.loads(line) for line in TRACES_PATH.read_text().splitlines() if line.strip()]
    positions = sum(t["T"] for t in traces)
    add("step3_positions", f"{positions:,}", TRACES_PATH, f"sum of T over the {len(traces)} AZR traces", "105,180")
    fracs, n_check = {}, 0
    for model in MODELS:
        pos = tot = 0
        for t in traces:
            with np.load(MARGINS_DIR / model / f"{file_key(t['problem_id'])}.npz") as data:
                pos += int((data["margin"] > 0).sum())
                tot += len(data["margin"])
        fracs[model], n_check = pos / tot, tot
    lo, hi = min(fracs.values()), max(fracs.values())
    add("step3_agreement", f"{100 * lo:.0f}–{100 * hi:.0f}%", MARGINS_DIR,
        "share of trace positions with margin m > 0 (model prefers AZR's token), from git-ignored "
        f"outputs/stage1/margins/<model>/*.npz over {n_check:,} positions: "
        + ", ".join(f"{MODELS[m]} {v:.3f}" for m, v in fracs.items())
        + "; 97.4% rounds to 97, 98.0% to 98", "97–98%")

    confirmed, decisive = table[table.confirmed], table[table.decisive]
    reverse = (table.azr_branch_label == "wrong") & (table.continuation_label == "correct")
    for id_, v, claim, how in [
        ("candidates", len(table), "1,044", "rows of divergence_tokens.parquet (m_azr > 0 > m_base)"),
        ("confirmed", len(confirmed), "258", "confirmed == True (base branch ends wrong)"),
        ("decisive", len(decisive), "126", "decisive == True (AZR branch correct and base branch wrong)"),
        ("decisive_problems", decisive.problem_id.nunique(), "95", "distinct problem_id with a decisive token (of 152)"),
        ("reverse", int(reverse.sum()), "56", "azr_branch_label == 'wrong' & continuation_label == 'correct' "
         "(definition in scripts/step3f_analyze.py; matches step3f_reverse.csv pooled)"),
    ]:
        add(id_, f"{v:,}", DIVERGENCE_PATH, how, claim)

    per = pd.read_csv(STEP3 / "step3f_per_problem.csv")
    med_all, med_pos = per.candidates.median(), per[per.candidates > 0].candidates.median()
    add("candidates_per_problem_median", f"{med_all:g}", [STEP3 / "step3f_per_problem.csv", STEP3 / "counts_per_problem.csv"],
        f"AMBIGUOUS: median candidates per problem over all {len(per)} problems (incl. 2 with none) = {med_all:g}; "
        f"over the {int((per.candidates > 0).sum())} problems with candidates = {med_pos:g}. counts_per_problem.csv "
        "also gives 6.5; reports/step3_divergence_tokens.md says 'median 6' (claim 6 matches neither unless rounded down)")

    add("decisive_median_rel_pos", f"{decisive.rel_pos.median():.3f}", [DIVERGENCE_PATH, STEP3 / "step3f_profile.csv"],
        f"median t/T over decisive tokens (all candidates: {table.rel_pos.median():.3f})", "0.086")
    shares = decisive.token_type_azr.value_counts(normalize=True)
    add("decisive_token_types", " / ".join(f"{100 * shares.get(k, 0):.0f}" for k in ["word", "format", "operator_math", "number"]) + "%",
        [DIVERGENCE_PATH, STEP3 / "step3f_profile.csv"],
        "AMBIGUOUS (order assumed): token_type_azr shares among decisive tokens, word / format / operator_math / "
        f"number. The fifth type, punct_space, is {100 * shares.get('punct_space', 0):.0f}% and is not in the claim "
        f"(exact: " + ", ".join(f"{k} {v:.3f}" for k, v in shares.items()) + ")", "49 / 33 / 12 / 2%")
    add("decisive_margins", f"m_AZR {decisive.m_azr.median():.2f} / m_base {decisive.m_base.median():.2f}".replace("-", "−"),
        [DIVERGENCE_PATH, STEP3 / "step3f_profile.csv"], "medians of m_azr and m_base over decisive tokens",
        "m_AZR 0.49 / m_base −0.37")

    pair = (table.y_t_str == " \\(") & (table.base_token_str == " $")
    dollar = table[pair & table.decisive]
    add("dollar_decisive", f"{len(dollar)}/{int((pair & table.confirmed).sum())}", [DIVERGENCE_PATH, STEP3 / "step3f_pair_decisive_rates.csv"],
        "AZR token ' \\(' with base token ' $': decisive / confirmed", "20/28")
    ratio = (dollar.continuation_tokens / dollar.azr_branch_tokens).median()
    add("dollar_length_ratio", f"{ratio:.2f}", [DIVERGENCE_PATH, STEP3 / "step3f_branch_lengths.csv"],
        "median over those decisive tokens of base-branch tokens / AZR-branch tokens", "0.73")
    add("acecoder_agreement_decisive", f"{100 * (decisive.m_acecoder > 0).mean():.0f}%",
        [DIVERGENCE_PATH, STEP3 / "step3f_profile.csv", STEP3 / "acecoder_side.csv"],
        f"share of decisive tokens with m_acecoder > 0 (AceCoder prefers AZR's token); on confirmed tokens "
        f"(acecoder_side.csv) it is {100 * (confirmed.m_acecoder > 0).mean():.0f}%", "27%")
    add("continuation_accuracy", f"{100 * (table.continuation_label == 'correct').mean():.1f}% → "
        f"{100 * (table.azr_branch_label == 'correct').mean():.1f}%", [DIVERGENCE_PATH, STEP3 / "step3f_reverse.csv"],
        "share of 1,044 candidates whose base branch (continuation_label) vs AZR branch (azr_branch_label) ends correct",
        "73.0% → 80.0%")


def main() -> None:
    reproduction()
    sampling()
    skill()
    divergence()
    OUT.parent.mkdir(exist_ok=True)
    frame = pd.DataFrame(rows)
    for id_, note in RESOLVED.items():
        frame.loc[frame.id == id_, "how_computed"] += f" Resolved in Overleaf text ({note})."
    frame.to_csv(OUT, index=False)
    flagged = frame[frame.how_computed.str.startswith(("MISMATCH", "AMBIGUOUS"))]
    print(f"wrote {OUT}: {len(frame)} rows, {len(flagged)} flagged")
    for row in flagged.itertuples():
        print(f"  {row.id}: {row.value} | {row.how_computed[:160]}")


if __name__ == "__main__":
    main()
