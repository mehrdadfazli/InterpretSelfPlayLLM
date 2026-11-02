#!/usr/bin/env python
"""Retroactively add Stage 1 failure labels to existing generation JSONL files."""

import argparse
import json
from pathlib import Path

from stage1.config import STAGE1_OUTPUT
from stage1.grading import failure_label


def label_file(path: Path) -> None:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["failure_label"] = failure_label(
            bool(row["correct"]), row.get("extracted_answer", ""), row["finish_reason"]
        )
        rows.append(row)
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    temp.replace(path)
    print(path, len(rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    paths = args.paths or sorted((STAGE1_OUTPUT / "repro").glob("*/results.jsonl"))
    for path in paths:
        label_file(path)


if __name__ == "__main__":
    main()
