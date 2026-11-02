#!/usr/bin/env python
"""Compare azr_boxed and qwen-boxed prompting on MATH-500."""

import argparse
import json
from pathlib import Path

import pandas as pd

from stage1.config import STAGE1_OUTPUT
from extract_v2 import load_graded

LABELS = ["correct", "wrong", "no_answer", "truncated"]


def summarize(path: Path, prompt: str, grades: str = "v1") -> list[dict]:
    rows = []
    for model_dir in sorted(path.iterdir()):
        result = model_dir / "results.jsonl"
        if not result.exists():
            continue
        frame = load_graded(result, grades)
        frame = frame[frame.benchmark == "math500"]
        if len(frame) != 500 or frame.problem_id.nunique() != 500:
            raise RuntimeError(f"Incomplete {result}: {len(frame)} rows")
        shares = frame.failure_label.value_counts(normalize=True)
        row = {
            "model": model_dir.name,
            "prompt": prompt,
            "accuracy": frame.correct.mean(),
            "mean_output_tokens": frame.num_output_tokens.mean(),
        }
        row.update({f"{label}_share": shares.get(label, 0.0) for label in LABELS})
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grades", choices=["v1", "v2"], default="v1")
    args = parser.parse_args()
    suffix = "" if args.grades == "v1" else "_v2"
    rows = summarize(STAGE1_OUTPUT / "repro", "azr_boxed", args.grades)
    rows += summarize(STAGE1_OUTPUT / "prompt_elicitation", "qwen-boxed", args.grades)
    table = pd.DataFrame(rows).sort_values(["model", "prompt"])
    if len(table) != 6:
        raise RuntimeError(f"Expected 6 model/prompt rows, found {len(table)}")
    table.to_csv(STAGE1_OUTPUT / f"prompt_elicitation{suffix}.csv", index=False)

    pivot = table.pivot(index="model", columns="prompt", values="accuracy")
    numerator = pivot.loc["base", "qwen-boxed"] - pivot.loc["base", "azr_boxed"]
    denominator = pivot.loc["azr", "azr_boxed"] - pivot.loc["base", "azr_boxed"]
    elicitation_share = numerator / denominator
    azr_drop = pivot.loc["azr", "qwen-boxed"] - pivot.loc["azr", "azr_boxed"]
    stats = {
        "elicitation_share": float(elicitation_share),
        "base_accuracy_change": float(numerator),
        "azr_accuracy_change": float(azr_drop),
        "azr_drops_under_qwen_prompt": bool(azr_drop < 0),
        "qwen_prompt_source": 'official AZR PROMPT_TEMPLATES["qwen-boxed"]',
    }
    (STAGE1_OUTPUT / f"prompt_elicitation_meta{suffix}.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    if args.grades == "v2":
        # v2 tables go into the summary via scripts/regrade_report.py.
        print(table.to_string(index=False))
        print(json.dumps(stats, indent=2))
        return

    summary = Path("reports/stage1_summary.md")
    existing = summary.read_text()
    section = [
        "",
        "## Prompt elicitation on MATH-500",
        "",
        "The second prompt is copied byte-for-byte from the official AZR evaluation "
        '`PROMPT_TEMPLATES["qwen-boxed"]`. The shared prompt for later stages remains `azr_boxed`.',
        "",
        table.to_markdown(index=False, floatfmt=".4f"),
        "",
        f"- Elicitation share: **{elicitation_share:.3f}**.",
        f"- Base accuracy change: **{100 * numerator:+.2f} points**.",
        f"- AZR accuracy change: **{100 * azr_drop:+.2f} points** "
        f"({'drops' if azr_drop < 0 else 'does not drop'} under the Qwen prompt).",
    ]
    summary.write_text(existing.rstrip() + "\n" + "\n".join(section) + "\n")
    print(table.to_string(index=False))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
