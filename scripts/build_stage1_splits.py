#!/usr/bin/env python
"""Build the fixed benchmark-stratified discovery/held-out split."""

import json
import random
from pathlib import Path

from datasets import load_dataset

from stage1.config import STAGE1_OUTPUT
from stage1.grading import load_azr_benchmark, prepare_example

COUNTS = {
    "math500": (500, 250),
    "minerva_math": (272, 136),
    "olympiadbench": (675, 337),
    "gsm8k": (1319, 660),
}


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def main() -> None:
    pools = {
        name: [prepare_example(row, name, i) for i, row in enumerate(load_azr_benchmark(name))]
        for name in ["math500", "minerva_math", "olympiadbench"]
    }
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    pools["gsm8k"] = [prepare_example(dict(row), "gsm8k", i) for i, row in enumerate(gsm)]

    discovery, heldout = [], []
    counts = {}
    for benchmark, pool in pools.items():
        expected, heldout_n = COUNTS[benchmark]
        if len(pool) != expected:
            raise RuntimeError(f"{benchmark}: expected {expected}, found {len(pool)}")
        indices = list(range(len(pool)))
        random.Random(0).shuffle(indices)
        heldout_indices = set(indices[:heldout_n])
        for i, problem in enumerate(pool):
            problem = {**problem, "split": "held-out" if i in heldout_indices else "discovery"}
            (heldout if i in heldout_indices else discovery).append(problem)
        counts[benchmark] = {
            "total": len(pool),
            "held-out": heldout_n,
            "discovery": len(pool) - heldout_n,
        }

    if len(discovery) != 1383 or len(heldout) != 1383:
        raise RuntimeError(f"Unexpected split totals: discovery={len(discovery)}, heldout={len(heldout)}")
    output = STAGE1_OUTPUT / "splits"
    dump_jsonl(output / "discovery.jsonl", discovery)
    dump_jsonl(output / "heldout.jsonl", heldout)
    (output / "split_meta.json").write_text(json.dumps({
        "seed": 0, "stratified_by": "benchmark", "counts": counts,
        "discovery_total": len(discovery), "heldout_total": len(heldout),
    }, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
