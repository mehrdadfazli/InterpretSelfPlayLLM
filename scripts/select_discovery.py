#!/usr/bin/env python
"""Select discovery problems after the user chooses a delta cutoff."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage1.config import STAGE1_OUTPUT

REVERSE_CUTOFF = -0.25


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
    parser.add_argument(
        "--samples_dir", default="samples_qwenboxed",
        help="samples_qwenboxed reads phat_qwenboxed.csv (from analyze_sampling.py --samples_dir)",
    )
    args = parser.parse_args()

    suffix = "" if args.samples_dir == "samples" else "_" + args.samples_dir.removeprefix("samples_")
    phat = phat_all = pd.read_csv(STAGE1_OUTPUT / f"phat{suffix}.csv")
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
    path = STAGE1_OUTPUT / f"selected_problems{suffix}.jsonl"
    with path.open("w") as handle:
        for row in eligible.to_dict("records"):
            record = {
                **discovery[row["problem_id"]], **row,
                "selection_cutoff": args.cutoff, "selection_pool": args.pool,
                "selection_samples_dir": args.samples_dir,
            }
            handle.write(json.dumps(record) + "\n")
    # Problems where base beats AZR, from the full pool; kept for later controls only.
    reverse = phat_all[phat_all.delta_base <= REVERSE_CUTOFF].sort_values(["benchmark", "problem_id"])
    reverse_path = STAGE1_OUTPUT / "reverse_problems.jsonl"
    with reverse_path.open("w") as handle:
        for row in reverse.to_dict("records"):
            record = {
                **discovery[row["problem_id"]], **row,
                "reverse_cutoff": REVERSE_CUTOFF, "selection_samples_dir": args.samples_dir,
            }
            handle.write(json.dumps(record) + "\n")
    print(f"Saved {len(reverse)} reverse problems (delta_base <= {REVERSE_CUTOFF}) to {reverse_path}")
    print(
        f"Selected {len(eligible)} problems from {args.pool} pool "
        f"at delta_base >= {args.cutoff}"
    )
    print(eligible.benchmark.value_counts().to_string())


if __name__ == "__main__":
    main()
