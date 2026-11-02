#!/usr/bin/env python
"""Compare v1 and v2 grades, write the regrade audit, and add the v2 section to the summary.

Run after `scripts/regrade_v2.py` and the three analysis scripts with `--grades v2`.
"""

import json
from pathlib import Path

import pandas as pd

from stage1.config import STAGE1_OUTPUT
from extract_v2 import RULES, find_answer_blocks, has_words, load_graded

RUNS = {"repro": "step1_azr_boxed", "prompt_elicitation": "step1_qwen_boxed",
        "samples": "step2_samples"}
MODELS = ["base", "acecoder", "azr"]
ANCHORS = [  # (model, run, benchmark, v1 accuracy in points)
    ("base", "step1_qwen_boxed", "math500", 54.0),
    ("azr", "step1_azr_boxed", "math500", 74.4),
    ("azr", "step1_azr_boxed", "olympiadbench", 36.3),
]
SECTION = "## Re-grade (v2 extractor)"
KEYS = ["model", "benchmark", "run"]
SEED = 0


def load_all() -> pd.DataFrame:
    frames = []
    for run_dir, run in RUNS.items():
        for model in MODELS:
            frame = load_graded(STAGE1_OUTPUT / run_dir / model / "results.jsonl", "v2")
            frames.append(frame.assign(run=run).drop(
                columns=["prompt_token_ids", "output_token_ids"], errors="ignore"))
    data = pd.concat(frames, ignore_index=True)
    data["flip"] = data.failure_label_v1 + "→" + data.failure_label
    data["changed"] = data.failure_label_v1 != data.failure_label
    return data


def accuracy_table(data: pd.DataFrame) -> pd.DataFrame:
    table = data.groupby(KEYS).agg(
        n=("correct", "size"), acc_v1=("correct_v1", "mean"), acc_v2=("correct", "mean"),
        n_changed=("changed", "sum"),
    ).reset_index()
    table["acc_v1"] *= 100
    table["acc_v2"] *= 100
    table["delta_points"] = table.acc_v2 - table.acc_v1
    return table


def flip_table(data: pd.DataFrame) -> pd.DataFrame:
    flips = (data[data.changed].groupby(KEYS).flip.value_counts().unstack(fill_value=0)
             .reset_index())
    flips.columns.name = None
    return accuracy_table(data).merge(flips, on=KEYS, how="left").fillna(0)


def rule_shares(data: pd.DataFrame) -> pd.DataFrame:
    shares = (data.groupby(KEYS).extract_rule.value_counts(normalize=True).unstack(fill_value=0)
              .reindex(columns=RULES, fill_value=0).reset_index())
    shares.columns.name = None
    return shares


def flag_counts(data: pd.DataFrame) -> pd.DataFrame:
    return data.groupby(KEYS).agg(
        n=("correct", "size"),
        answer_number_multi=("answer_number_multi", "sum"),
        answer_number_multi_correct=(
            "correct", lambda s: int((s & data.loc[s.index, "answer_number_multi"]).sum())),
        think_box_disagrees=("think_box_disagrees", "sum"),
    ).reset_index()


def prompt_start(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, group in data.groupby(KEYS):
        starts = group[group.starts_with_assistant]
        direct = group[~group.starts_with_assistant]
        rows.append({
            **dict(zip(KEYS, key)), "n": len(group),
            "starts_with_assistant": group.starts_with_assistant.mean(),
            "acc_v2_if_assistant": starts.correct.mean() if len(starts) else float("nan"),
            "acc_v2_otherwise": direct.correct.mean() if len(direct) else float("nan"),
        })
    return pd.DataFrame(rows)


def text_gold_table(data: pd.DataFrame) -> pd.DataFrame:
    texty = data[data.gold_answer.map(has_words)]
    table = texty.groupby(KEYS).agg(
        problems=("problem_id", "nunique"), rows=("correct", "size"),
        acc_v1=("correct_v1", "mean"), acc_v2=("correct", "mean"),
    ).reset_index()
    golds = texty.drop_duplicates("problem_id")[["problem_id", "gold_answer"]]
    return table, golds


def anchor_table(accuracy: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, run, benchmark, expected in ANCHORS:
        row = accuracy[(accuracy.model == model) & (accuracy.run == run)
                       & (accuracy.benchmark == benchmark)].iloc[0]
        rows.append({
            "model": model, "run": run, "benchmark": benchmark, "reported_v1": expected,
            "acc_v1": row.acc_v1, "acc_v2": row.acc_v2, "delta_points": row.delta_points,
            "within_1pt": abs(row.delta_points) <= 1.0,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- audit

def answer_excerpt(text: str) -> str:
    blocks = find_answer_blocks(text)
    if blocks:
        start, end, inner = blocks[-1]
        excerpt = text[start:min(len(text), end + len("</answer>") + 200)]
        return excerpt if len(excerpt) <= 1200 else excerpt[:1200] + " …"
    return "…" + text[-300:]


def audit_entry(row: pd.Series, index: int) -> list[str]:
    return [
        f"### {index}. `{row.problem_id}` · {row.model} · {row.run} · sample {row.sample_idx}",
        "",
        f"- gold: `{row.gold_answer}`",
        f"- v1: `{row.extracted_answer_v1}` → **{row.failure_label_v1}**",
        f"- v2: `{row.extracted_answer}` → **{row.failure_label}** (rule `{row.extract_rule}`"
        f"{', answer_number_multi' if row.answer_number_multi else ''}"
        f"{', think_box_disagrees' if row.think_box_disagrees else ''})",
        f"- finish_reason: `{row.finish_reason}`",
        "",
        "```text",
        answer_excerpt(row.text).replace("```", "'''"),
        "```",
        "",
    ]


def sample(frame: pd.DataFrame, n: int, taken: set) -> pd.DataFrame:
    frame = frame[~frame.index.isin(taken)]
    picked = frame.sample(n=min(n, len(frame)), random_state=SEED)
    taken.update(picked.index)
    return picked


def write_audit(data: pd.DataFrame, path: Path) -> dict:
    flips = data[data.changed]
    taken: set = set()
    regressions = data[data.correct_v1 & ~data.correct]
    sections = []

    regress = regressions if len(regressions) < 20 else regressions.sample(20, random_state=SEED)
    taken.update(regress.index)
    sections.append((
        f"Correct → not correct ({len(regressions)} total; "
        f"{'all shown' if len(regressions) < 20 else '20 sampled'})", regress))

    stratified = [sample(flips[flips.model == model], 10, taken) for model in MODELS]
    stratified.append(sample(flips[flips.benchmark == "gsm8k"], 10, taken))
    stratified = pd.concat(stratified)
    sections.append(("40 random flips (10 per model + 10 more GSM8K)", stratified))

    multi = sample(flips[flips.answer_number_multi], 8, taken)
    sections.append(("Flips via `answer_number` with several numbers in the block", multi))
    risky = sample(flips[(flips.extract_rule == "answer_number") & (flips.benchmark != "gsm8k")],
                   8, taken)
    sections.append(("Flips via `answer_number` on MATH-500 / Minerva / OlympiadBench", risky))

    still_bad = data[(data.run == "step2_samples") & (data.model == "base")
                     & data.failure_label.isin(["wrong", "no_answer"])]
    remaining = pd.concat([
        sample(still_bad[still_bad.benchmark == "gsm8k"], 5, taken),
        sample(still_bad[still_bad.benchmark == "math500"], 5, taken),
    ])
    sections.append(("Still wrong / no_answer under v2 (base, Step 2, GSM8K + MATH-500)",
                     remaining))

    lines = [
        "# Re-grade audit (v2 extractor)",
        "",
        f"Seeded (seed={SEED}) samples of rows whose label changed between v1 and v2, plus "
        "rows still graded wrong under v2. A flip is any change of failure label.",
        f"Flips in total: **{len(flips)}** of {len(data)} rows. "
        f"Correct → not correct: **{len(regressions)}**.",
        "",
        "Stratified-sample composition: "
        + ", ".join(f"{m}={int((stratified.model == m).sum())}" for m in MODELS)
        + f", gsm8k={int((stratified.benchmark == 'gsm8k').sum())}.",
        "",
    ]
    counter = 1
    for title, frame in sections:
        lines += [f"## {title}", ""]
        if frame.empty:
            lines += ["None.", ""]
        for _, row in frame.iterrows():
            lines += audit_entry(row, counter)
            counter += 1
    path.write_text("\n".join(lines) + "\n")
    return {"flips": len(flips), "regressions": len(regressions), "entries": counter - 1}


# --------------------------------------------------------------------------- summary

def md(frame: pd.DataFrame, floatfmt: str = ".2f") -> str:
    return frame.to_markdown(index=False, floatfmt=floatfmt)


def summary_section(data, accuracy, flips, rules, flags, starts, anchors, text_gold,
                    audit_stats) -> list[str]:
    out = STAGE1_OUTPUT
    gains = pd.read_csv(out / "repro_gains_v2.csv")
    gains_v1 = pd.read_csv(out / "repro_gains.csv")
    gains = gains.merge(gains_v1[["model", "benchmark", "observed_gain"]],
                        on=["model", "benchmark"], suffixes=("_v2", "_v1"))
    labels = pd.read_csv(out / "repro_failure_labels_v2.csv").pivot_table(
        index=["model", "benchmark"], columns="failure_label", values="share",
        fill_value=0).reset_index()
    labels.columns.name = None
    elicitation = pd.read_csv(out / "prompt_elicitation_v2.csv")
    meta = json.loads((out / "prompt_elicitation_meta_v2.json").read_text())
    meta_v1 = json.loads((out / "prompt_elicitation_meta.json").read_text())
    perf = pd.read_csv(out / "sampling_performance_v2.csv")
    perf_v1 = pd.read_csv(out / "sampling_performance.csv")
    phat = perf.pivot(index="benchmark", columns="model", values="sampled_accuracy")
    phat_v1 = perf_v1.pivot(index="benchmark", columns="model", values="sampled_accuracy")
    phat_table = pd.concat(
        {"v1": phat_v1[MODELS], "v2": phat[MODELS]}, axis=1).reset_index()
    phat_table.columns = ["benchmark"] + [f"{m}_{v}" for v, m in phat_table.columns[1:]]
    thresholds = pd.read_csv(out / "delta_threshold_counts_v2.csv")
    cutoffs = thresholds.pivot_table(
        index=["pool", "comparison", "benchmark", "n"], columns="cutoff", values="count"
    ).reset_index()
    cutoffs.columns = [c if isinstance(c, str) else f"c={c:g}" for c in cutoffs.columns]
    cutoffs = cutoffs.astype({c: int for c in cutoffs.columns if c.startswith("c=")})
    clean = pd.read_csv(out / "clean_filter_counts_v2.csv")
    phat_rows = pd.read_csv(out / "phat_v2.csv")
    mean_delta = phat_rows.groupby("benchmark")[["delta_base", "delta_ace"]].mean().reset_index()

    flip_cols = [c for c in flips.columns if "→" in c]
    known_errors = Path("reports/regrade_known_errors.md")

    lines = [
        SECTION,
        "",
        "All saved outputs (Step 1 greedy under both prompts, Step 2 discovery samples) were "
        "re-graded on CPU with `src/stage1/extract_v2.py`; no new generation. v1 grades are "
        "untouched in `results.jsonl`; v2 grades sit beside them in `grades_v2.jsonl`.",
        "",
        "Extraction order (first that yields an answer wins): `boxed_answer` (last box in or "
        "after the last `<answer>` block) → `answer_math` (whole block, if math and no words) → "
        "`answer_inline_math` (last `$…$` / `\\(…\\)` / `\\[…\\]` in the block; a list of "
        "segments separated only by commas/and/or is joined) → `answer_rhs` (right-hand side "
        "of the last `=`, if math, else the number right after it) → "
        "`answer_number` (last number in the block) → `boxed_any` (last box anywhere, only if "
        "the block yields nothing) → `tail_number` (only with no box, no block, and not "
        "truncated) → `none`. Grading is math_verify; GSM8K also accepts comma-free numeric "
        "equality. `truncated` labels are unchanged.",
        "",
        "### Accuracy v1 → v2 and label flips",
        "",
        f"{int(data.changed.sum())} of {len(data)} rows changed label; "
        f"{audit_stats['regressions']} went from correct to not correct.",
        "",
        md(flips[KEYS + ["n", "acc_v1", "acc_v2", "delta_points"] + flip_cols]
           .astype({c: int for c in flip_cols})),
        "",
        "### Anchor checks (should move ≤ 1 point)",
        "",
        md(anchors),
        "",
        "### Share of rows graded by each rule",
        "",
        md(rules, ".3f"),
        "",
        "### Ambiguity flags",
        "",
        "`answer_number_multi`: the answer block held several distinct numbers and the last "
        "one was taken. `think_box_disagrees`: a box inside `<think>` differs from the "
        "answer-block result (the answer block wins).",
        "",
        md(flags),
        "",
        "### Gold answers that are words",
        "",
        "Problems whose gold has 3+ consecutive letters outside LaTeX commands; the letter "
        "check in `answer_math` could hurt them. Not special-cased.",
        "",
        md(text_gold[0], ".3f"),
        "",
        "Golds: " + ", ".join(f"`{p}`: `{g}`" for p, g in text_gold[1].values),
        "",
        "### Step 1 (v2): gains over base vs. paper",
        "",
        md(gains, ".2f"),
        "",
        "Failure-label shares (v2, azr_boxed):",
        "",
        md(labels, ".4f"),
        "",
        "### Prompt elicitation on MATH-500 (v2)",
        "",
        md(elicitation, ".4f"),
        "",
        f"- Elicitation share: **{meta['elicitation_share']:.3f}** "
        f"(v1 {meta_v1['elicitation_share']:.3f}).",
        f"- Base change under qwen-boxed: **{100 * meta['base_accuracy_change']:+.2f}** points "
        f"(v1 {100 * meta_v1['base_accuracy_change']:+.2f}).",
        f"- AZR change under qwen-boxed: **{100 * meta['azr_accuracy_change']:+.2f}** points "
        f"(v1 {100 * meta_v1['azr_accuracy_change']:+.2f}).",
        "",
        "### Step 2 (v2): sampled accuracy p̂",
        "",
        md(phat_table, ".3f"),
        "",
        "Mean Δ per benchmark (v2):",
        "",
        md(mean_delta, ".3f"),
        "",
        "Counts with Δ ≥ cutoff (v2):",
        "",
        md(cutoffs),
        "",
        "Clean-filter removals (v2):",
        "",
        md(clean),
        "",
        "Figures: `reports/figures/{all,clean}_delta_{base,ace}_histograms_v2.png`, "
        "`reports/figures/phat_base_vs_azr_v2.png`.",
        "",
        "### Outputs that restart the turn with `Assistant:`",
        "",
        "Share of outputs whose text starts with `Assistant:` (after leading whitespace), "
        "and v2 accuracy split by it.",
        "",
        md(starts, ".3f"),
        "",
        "### Remaining extraction errors (from the audit)",
        "",
        known_errors.read_text().strip() if known_errors.exists()
        else "_Pending manual review of `reports/regrade_audit.md`._",
        "",
        "Tables: `outputs/stage1/regrade_flips.csv`, `regrade_rule_shares.csv`, "
        "`regrade_flags.csv`, `prompt_start_v2.csv`, `regrade_anchors.csv`, and the `*_v2` "
        "files. Audit: `reports/regrade_audit.md`.",
        "",
        "**STOP:** the prompt, cutoff and pool are still to be chosen; "
        "`scripts/select_discovery.py` has not been run.",
    ]
    return lines


def main() -> None:
    data = load_all()
    accuracy = accuracy_table(data)
    flips = flip_table(data)
    rules = rule_shares(data)
    flags = flag_counts(data)
    starts = prompt_start(data)
    anchors = anchor_table(accuracy)
    text_gold = text_gold_table(data)

    out = STAGE1_OUTPUT
    flips.to_csv(out / "regrade_flips.csv", index=False)
    rules.to_csv(out / "regrade_rule_shares.csv", index=False)
    flags.to_csv(out / "regrade_flags.csv", index=False)
    starts.to_csv(out / "prompt_start_v2.csv", index=False)
    anchors.to_csv(out / "regrade_anchors.csv", index=False)
    text_gold[0].to_csv(out / "regrade_text_golds.csv", index=False)

    audit_stats = write_audit(data, Path("reports/regrade_audit.md"))

    summary_path = Path("reports/stage1_summary.md")
    existing = summary_path.read_text()
    prefix = existing.split("\n" + SECTION, 1)[0].rstrip()
    section = summary_section(data, accuracy, flips, rules, flags, starts, anchors, text_gold,
                              audit_stats)
    summary_path.write_text(prefix + "\n\n" + "\n".join(section) + "\n")

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(accuracy.to_string(index=False))
        print(anchors.to_string(index=False))
        print(audit_stats)


if __name__ == "__main__":
    main()
