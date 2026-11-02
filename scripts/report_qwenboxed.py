#!/usr/bin/env python
"""Write the "Switch to qwen-boxed + harness grader" section of reports/stage1_summary.md.

Re-runnable: parts whose runs have not finished are marked pending. Inputs:
- outputs/stage1/prompt_elicitation/<model>/{results,grades_harness}.jsonl  (MATH-500, greedy)
- outputs/stage1/repro_qwenboxed/<model>/results.jsonl                      (OlympiadBench, greedy)
- outputs/stage1/gsm8k_gate_qwenboxed/<model>/results.jsonl                 (GSM8K discovery, greedy)
- outputs/stage1/*_qwenboxed.csv from `analyze_sampling.py --samples_dir samples_qwenboxed`
"""

import json
import random
from pathlib import Path

import pandas as pd

from stage1.config import QWEN_BOXED_TEMPLATE, STAGE1_OUTPUT
from stage1.harness import STOP_TOKEN_IDS, STOP_WORDS

MODELS = ["base", "acecoder", "azr"]
LABELS = ["correct", "wrong", "no_answer", "truncated"]
PAPER = {  # AZR paper Table: MATH-500 / OlympiadBench
    ("base", "math500"): 54.0, ("base", "olympiadbench"): 21.9,
    ("acecoder", "math500"): 62.8, ("acecoder", "olympiadbench"): 27.4,
    ("azr", "math500"): 72.6, ("azr", "olympiadbench"): 38.2,
}
EXPECTED = {"math500": 500, "olympiadbench": 675, "gsm8k": 659}
SECTION = "## Switch to qwen-boxed + harness grader"
PENDING = "_Pending: run not finished._"
SEED = 0


def md(frame: pd.DataFrame, floatfmt: str = ".2f") -> str:
    return frame.to_markdown(index=False, floatfmt=floatfmt)


def read_rows(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    frame = pd.read_json(path, lines=True)
    return frame.drop(columns=["prompt_token_ids", "output_token_ids"], errors="ignore")


def complete(frame: pd.DataFrame | None, benchmark: str) -> bool:
    if frame is None:
        return False
    sub = frame[frame.benchmark == benchmark]
    return sub.problem_id.nunique() == EXPECTED[benchmark] and len(sub) == EXPECTED[benchmark]


def tokenization_section() -> list[str]:
    rows = []
    for model in MODELS:
        for run in ["gsm8k_gate_qwenboxed", "repro_qwenboxed", "samples_qwenboxed"]:
            meta_path = STAGE1_OUTPUT / run / model / "run_meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
                if "special_token_ids" in meta:
                    ids = meta["special_token_ids"]
                    rows.append({"model": model, "checked_in": run,
                                 **{k: v[0] if len(v) == 1 else v for k, v in ids.items()},
                                 "stop_token_ids": meta["sampling_parameters"]["stop_token_ids"],
                                 "stop": meta["sampling_parameters"].get("stop")})
                    break
    elicitation = []
    for model in MODELS:
        frame = pd.read_json(STAGE1_OUTPUT / "prompt_elicitation" / model / "results.jsonl",
                             lines=True)
        elicitation.append({
            "model": model, "n": len(frame),
            "emitted_im_end": int(frame.output_token_ids.map(lambda ids: 151645 in ids).sum()),
            "ended_on_endoftext": int(frame.output_token_ids.map(lambda ids: ids[-1] == 151643).sum()),
            "truncated": int((frame.finish_reason == "length").sum()),
        })
    lines = [
        "### Tokenization and stop tokens",
        "",
        "The prompt is `PROMPT_TEMPLATES[\"qwen-boxed\"]` from the AZR repo, byte-for-byte, fed as a "
        "raw string (no tokenizer chat template):",
        "",
        "```text",
        repr(QWEN_BOXED_TEMPLATE),
        "```",
        "",
        "`<|im_start|>`, `<|im_end|>` and `<|endoftext|>` each encode to a single special-token "
        "id, identical in all three tokenizers (checked offline, and asserted at load time in every "
        "new run): **151644**, **151645**, **151643**. All three models configure EOS as "
        "`<|endoftext|>` (151643) only, so every new run sets "
        f"`stop_token_ids={list(STOP_TOKEN_IDS)}` explicitly.",
        "",
        md(pd.DataFrame(rows)) if rows else PENDING,
        "",
        "**The earlier prompt-elicitation run set no `stop_token_ids`**, so it stopped only at "
        "`<|endoftext|>`. In practice no output in that run ever emitted `<|im_end|>`, so the "
        "difference did not matter there:",
        "",
        md(pd.DataFrame(elicitation)),
        "",
        "**Stop strings.** A 20-problem pilot with the two stop ids only showed that the base "
        "never emits `<|im_end|>` (or `<|im_start|>`): after answering it writes the next turn as "
        "plain text (\"You are a helpful assistant…\", \"user\\nWhat is…\") until the token limit "
        "(24 of 320 base samples truncated, 13 of them by this run-on after a boxed answer). "
        "`math_eval.py` stops these with stop strings, so every new run also passes its exact "
        f"list `stop={STOP_WORDS}` to vLLM, as the harness does. Grading cuts the text at the same "
        "words before extraction (`harness_trimmed` counts rows where that changed the text). "
        "The plain words `assistant` and `user` can also end a legitimate trace early; that is the "
        "harness's behaviour and is kept. In the greedy GSM8K gate, nearly all string stops come "
        "right after a boxed answer, when the model starts a new turn (AZR 82 of 84, base 54 of "
        "56); a few cut a trace early, including one inside the word \"tro*user*s\". "
        "The id-only pilots are kept in "
        "`outputs/stage1/pilot_qwenboxed_idstops/`. The MATH-500 rows below come from the earlier "
        "elicitation run (ids/EOS only); for grading, the harness cut gives the same extraction as "
        "stopping would.",
        "",
    ]
    return lines


def repro_section() -> tuple[list[str], bool | None]:
    rows = []
    for model in MODELS:
        results = read_rows(STAGE1_OUTPUT / "prompt_elicitation" / model / "results.jsonl")
        grades = read_rows(STAGE1_OUTPUT / "prompt_elicitation" / model / "grades_harness.jsonl")
        rows.append({
            "model": model, "benchmark": "math500", "n": len(results),
            "paper": PAPER[(model, "math500")],
            "ours_harness": 100 * grades.correct_harness.mean(),
            "earlier_grading": 100 * results.correct.mean(),
            "source": "prompt_elicitation (re-graded)",
        })
        olympiad = read_rows(STAGE1_OUTPUT / "repro_qwenboxed" / model / "results.jsonl")
        if complete(olympiad, "olympiadbench"):
            rows.append({
                "model": model, "benchmark": "olympiadbench", "n": len(olympiad),
                "paper": PAPER[(model, "olympiadbench")],
                "ours_harness": 100 * olympiad.correct.mean(),
                "earlier_grading": float("nan"), "source": "repro_qwenboxed (new)",
            })
    table = pd.DataFrame(rows)
    table["difference"] = table.ours_harness - table.paper
    table["criterion"] = [
        ("PASS" if abs(d) <= 3 else "FAIL") if m != "azr" else "info only"
        for m, d in zip(table.model, table.difference)
    ]
    checked = table[table.model != "azr"]
    have_olympiad = (table.benchmark == "olympiadbench").sum() == 3
    passed = None if not have_olympiad else bool((checked.criterion == "PASS").all())
    labels = []
    for model in MODELS:
        olympiad = read_rows(STAGE1_OUTPUT / "repro_qwenboxed" / model / "results.jsonl")
        if complete(olympiad, "olympiadbench"):
            shares = olympiad.failure_label.value_counts(normalize=True)
            labels.append({"model": model, "benchmark": "olympiadbench",
                           **{label: shares.get(label, 0.0) for label in LABELS},
                           "mean_output_tokens": olympiad.num_output_tokens.mean(),
                           "harness_trimmed": int(olympiad.harness_trimmed.sum()),
                           "stopped_by_string": int(olympiad.stop_reason.map(
                               lambda r: isinstance(r, str)).sum())})
    lines = [
        "### Reproduction check (greedy, max 16,000 new tokens)",
        "",
        "Pass criterion: base and AceCoder within 3 points of the paper on both benchmarks. "
        "AZR's paper numbers are under its native prompt and are shown for information only. "
        "`earlier_grading` is the AZR-style extractor + math_verify used in the first "
        "prompt-elicitation analysis; `ours_harness` is the pure vendored harness.",
        "",
        md(table[["model", "benchmark", "n", "paper", "ours_harness", "difference", "criterion",
                  "earlier_grading", "source"]]),
        "",
    ]
    if labels:
        lines += ["OlympiadBench failure labels (qwen-boxed):", "", md(pd.DataFrame(labels), ".3f"), ""]
    if passed is None:
        lines += ["**OlympiadBench:** " + PENDING, ""]
    else:
        lines += [f"- Reproduction criterion: **{'PASS' if passed else 'FAIL — STOP'}**.", ""]
    return lines, passed


def gate_section() -> tuple[list[str], str | None]:
    rows, frames = [], {}
    for model in MODELS:
        frame = read_rows(STAGE1_OUTPUT / "gsm8k_gate_qwenboxed" / model / "results.jsonl")
        if not complete(frame, "gsm8k"):
            continue
        frames[model] = frame
        shares = frame.failure_label.value_counts(normalize=True)
        rows.append({"model": model, "n": len(frame), "accuracy": 100 * frame.correct.mean(),
                     **{f"{label}_share": shares.get(label, 0.0) for label in LABELS},
                     "mean_output_tokens": frame.num_output_tokens.mean(),
                     "harness_trimmed": int(frame.harness_trimmed.sum()),
                     "stopped_by_string": int(frame.stop_reason.map(
                         lambda r: isinstance(r, str)).sum())})
    lines = ["### GSM8K gate (659 discovery problems, greedy, max 16,000 new tokens)", ""]
    if "base" not in frames:
        return lines + [PENDING, ""], None
    base = frames["base"].correct.mean() * 100
    verdict = "proceed" if base >= 70 else ("STOP" if base < 60 else "proceed (flagged)")
    lines += [md(pd.DataFrame(rows), ".3f"), "",
              f"- Base accuracy **{base:.1f}%** → gate: **{verdict}**.", ""]
    if verdict != "proceed":
        failures = frames["base"][~frames["base"].correct]
        picked = failures.sample(n=min(10, len(failures)), random_state=SEED)
        examples = ["# GSM8K gate: 10 random base failures (qwen-boxed, harness grader)", ""]
        for i, (_, row) in enumerate(picked.iterrows(), 1):
            prompt = QWEN_BOXED_TEMPLATE.format(input=row.question) if "question" in row else ""
            examples += [f"## {i}. `{row.problem_id}`", "",
                         f"- gold: `{row.gold_answer}`  · extracted: `{row.extracted_answer}`  · "
                         f"label: {row.failure_label}  · finish: {row.finish_reason}", "",
                         "Prompt (`repr`):", "", "```text", repr(prompt), "```", "",
                         "Output:", "", "```text", row.text.replace("```", "'''"), "```", ""]
        Path("reports/gsm8k_gate_examples.md").write_text("\n".join(examples) + "\n")
        lines += ["10 random base failures: `reports/gsm8k_gate_examples.md`.", ""]
    return lines, verdict


def sampling_section() -> list[str]:
    out = STAGE1_OUTPUT
    perf_path = out / "sampling_performance_qwenboxed.csv"
    lines = ["### Step 5: discovery resampling under qwen-boxed", "",
             "1,383 discovery problems, 16 samples each, T=0.6, top-p=0.95, top-k=-1, max 8,192 "
             "tokens, seed 0, stop ids as above. Samples: `outputs/stage1/samples_qwenboxed/`.", ""]
    if not perf_path.exists():
        return lines + [PENDING, ""]
    perf = pd.read_csv(perf_path)
    phat = perf.pivot(index="benchmark", columns="model", values="sampled_accuracy")[MODELS]
    thresholds = pd.read_csv(out / "delta_threshold_counts_qwenboxed.csv")
    cutoffs = thresholds.pivot_table(index=["pool", "comparison", "benchmark", "n"],
                                     columns="cutoff", values="count").reset_index()
    cutoffs.columns = [c if isinstance(c, str) else f"c={c:g}" for c in cutoffs.columns]
    cutoffs = cutoffs.astype({c: int for c in cutoffs.columns if c.startswith("c=")})
    clean = pd.read_csv(out / "clean_filter_counts_qwenboxed.csv")
    flags = pd.read_csv(out / "truncation_flags_qwenboxed.csv")
    base_flags = flags[flags.model == "base"]
    old = pd.read_csv(out / "sampling_performance.csv").pivot(
        index="benchmark", columns="model", values="sampled_accuracy")[MODELS]
    comparison = pd.concat({"azr_boxed": old, "qwen-boxed": phat}, axis=1)
    comparison.columns = [f"{m}_{p}" for p, m in comparison.columns]
    comparison = comparison[[f"{m}_{p}" for m in MODELS for p in ["azr_boxed", "qwen-boxed"]]]
    phat_rows = pd.read_csv(out / "phat_qwenboxed.csv")
    mean_delta = phat_rows.groupby("benchmark")[["delta_base", "delta_ace"]].mean().reset_index()
    lines += [
        "Sampled accuracy p̂ (qwen-boxed):", "", md(phat.reset_index(), ".3f"), "",
        "Mean Δ per benchmark:", "", md(mean_delta, ".3f"), "",
        "Truncation, no-answer and length per model × benchmark:", "",
        md(perf[["benchmark", "model", "sampled_accuracy", "truncation_share", "no_answer_share",
                 "wrong_share", "mean_output_tokens"]], ".4f"), "",
        "- Base truncation > 10%: " + (
            ", ".join(f"**{b}** ({s:.1%})" for b, s in zip(base_flags.benchmark,
                                                         base_flags.truncation_share))
            if len(base_flags) else "none."), "",
        "Counts with Δ ≥ cutoff:", "", md(cutoffs), "",
        "Clean-filter removals:", "", md(clean), "",
        "Figures: `reports/figures/{all,clean}_delta_{base,ace}_histograms_qwenboxed.png`, "
        "`reports/figures/phat_base_vs_azr_qwenboxed.png`.", "",
        "#### azr_boxed vs. qwen-boxed p̂", "",
        "`azr_boxed` uses the original grades of the first Step 2 run.", "",
        md(comparison.reset_index(), ".3f"), "",
    ]
    return lines


def main() -> None:
    lines = [SECTION, "",
             "All remaining Stage 1 work uses one prompt for all three models, `qwen-boxed`, graded "
             "with the vendored Qwen2.5-Math harness (`src/stage1/harness.py`, which calls "
             "`parser.extract_answer`, `parser.strip_string` and `evaluate.new_math_equal_process` "
             "directly). The harness's own scorer is math_verify; `grader.math_equal` is not used by "
             "the vendored `evaluate.py`. `data_name` is the harness data directory "
             "(`math500`, `olympiadbench`, `minerva_math`, `gsm8k`); `parse_ground_truth` and "
             "`extract_answer` treat `math500` and `math` identically. The v2 extractor is unused. "
             "All `azr_boxed` outputs are untouched.", ""]
    lines += tokenization_section()
    repro_lines, passed = repro_section()
    lines += repro_lines
    gate_lines, verdict = gate_section()
    lines += gate_lines
    lines += sampling_section()
    lines += ["**STOP:** the cutoff and pool are still to be chosen; `scripts/select_discovery.py` "
              "has not been run (use `--samples_dir samples_qwenboxed` when it is)."]

    summary_path = Path("reports/stage1_summary.md")
    prefix = summary_path.read_text().split("\n" + SECTION, 1)[0].rstrip()
    summary_path.write_text(prefix + "\n\n" + "\n".join(lines) + "\n")
    print(f"reproduction passed: {passed}; gate: {verdict}")


if __name__ == "__main__":
    main()
