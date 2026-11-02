#!/usr/bin/env python
"""Re-grade saved generations with the pure vendored Qwen harness (CPU only, no generation).

Writes `grades_harness.jsonl` next to each `results.jsonl`, row-aligned with it. The original
results files and their grades are left untouched.
"""

import argparse
import json
from pathlib import Path

from stage1.config import STAGE1_OUTPUT
from stage1.grading import failure_label
from stage1.harness import harness_prediction, harness_score_batch

MODELS = ["base", "acecoder", "azr"]


def regrade(path: Path, workers: int) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    predictions = [harness_prediction(r["text"], r["gold_answer"], r["benchmark"]) for r in rows]
    scores = harness_score_batch(
        [(p, r["gold_answer"]) for p, r in zip(predictions, rows)], workers=workers
    )
    out = path.with_name("grades_harness.jsonl")
    with out.open("w") as handle:
        for row, prediction, correct in zip(rows, predictions, scores):
            handle.write(json.dumps({
                "problem_id": row["problem_id"],
                "sample_idx": row["sample_idx"],
                "extracted_answer_harness": prediction,
                "correct_harness": correct,
                "failure_label_harness": failure_label(correct, prediction, row["finish_reason"]),
            }) + "\n")
    print(f"{out}: {len(rows)} rows, accuracy {sum(scores) / len(rows):.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="prompt_elicitation")
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for model in args.models:
        regrade(STAGE1_OUTPUT / args.run / model / "results.jsonl", args.workers)


if __name__ == "__main__":
    main()
