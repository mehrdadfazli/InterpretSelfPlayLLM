#!/usr/bin/env python
"""Re-grade saved Stage 1 generations with the v2 extractor (CPU only, no generation).

Writes `grades_v2.jsonl` next to each `results.jsonl`, row-aligned with it. The original
results files and their v1 grades are left untouched.
"""

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

from stage1.config import STAGE1_OUTPUT
from extract_v2 import grade_v2, starts_with_assistant

RUNS = ["repro", "prompt_elicitation", "samples"]
MODELS = ["base", "acecoder", "azr"]


def grade_row(line: str) -> dict:
    row = json.loads(line)
    result = grade_v2(row["text"], row["gold_answer"], row["benchmark"], row["finish_reason"])
    return {
        "problem_id": row["problem_id"],
        "sample_idx": row["sample_idx"],
        "extracted_answer_v2": result["answer"],
        "extract_rule": result["rule"],
        "answer_number_multi": result["answer_number_multi"],
        "think_box_disagrees": result["think_box_disagrees"],
        "correct_v2": bool(result["correct"]),
        "failure_label_v2": result["failure_label"],
        "starts_with_assistant": starts_with_assistant(row["text"]),
    }


def regrade(path: Path, pool: Pool) -> None:
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    started = time.time()
    grades = pool.map(grade_row, lines, chunksize=32)
    if len(grades) != len(lines):
        raise RuntimeError(f"{path}: {len(grades)} grades for {len(lines)} rows")
    out = path.with_name("grades_v2.jsonl")
    temp = out.with_suffix(".jsonl.tmp")
    with temp.open("w") as handle:
        for grade in grades:
            handle.write(json.dumps(grade) + "\n")
    temp.replace(out)
    print(f"{out}: {len(grades)} rows, {time.time() - started:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=RUNS, choices=RUNS)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    with Pool(args.workers) as pool:
        for run in args.runs:
            for model in args.models:
                regrade(STAGE1_OUTPUT / run / model / "results.jsonl", pool)


if __name__ == "__main__":
    main()
