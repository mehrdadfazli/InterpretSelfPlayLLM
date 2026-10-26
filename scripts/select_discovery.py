#!/usr/bin/env python
"""Select discovery problems after the user chooses a delta cutoff."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage1.config import STAGE1_OUTPUT


def proportional_counts(groups: pd.Series, total: int) -> dict[str, int]:
    exact = groups / groups.sum() * total
    allocation = np.floor(exact).astype(int)
    remaining = total - int(allocation.sum())
    for name in (exact - allocation).sort_values(ascending=False).index[:remaining]:
        allocation[name] += 1
    return allocation.to_dict()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", type=float, required=True)
    parser.add_argument("--pool", choices=["all", "clean"], required=True)
    parser.add_argument("--max_n", type=int, default=200)
    args = parser.parse_args()

    phat = pd.read_csv(STAGE1_OUTPUT / "phat.csv")
    if args.pool == "clean":
        phat = phat[phat.clean]
    eligible = phat[phat.delta_base >= args.cutoff].copy()
    if len(eligible) > args.max_n:
        allocations = proportional_counts(eligible.benchmark.value_counts(), args.max_n)
        eligible = pd.concat([
            group.sample(n=allocations[benchmark], random_state=0)
            for benchmark, group in eligible.groupby("benchmark")
        ], ignore_index=True)
    eligible = eligible.sort_values(["benchmark", "problem_id"])

    discovery = {
        row["problem_id"]: row
        for row in (
            json.loads(line)
            for line in (STAGE1_OUTPUT / "splits" / "discovery.jsonl").read_text().splitlines()
        )
    }
    path = STAGE1_OUTPUT / "selected_problems.jsonl"
    with path.open("w") as handle:
        for row in eligible.to_dict("records"):
            record = {
                **discovery[row["problem_id"]], **row,
                "selection_cutoff": args.cutoff, "selection_pool": args.pool,
            }
            handle.write(json.dumps(record) + "\n")
    print(
        f"Selected {len(eligible)} problems from {args.pool} pool "
        f"at delta_base >= {args.cutoff}"
    )
    print(eligible.benchmark.value_counts().to_string())


if __name__ == "__main__":
    main()
