#!/usr/bin/env python
"""Remove byte-equivalent duplicate (problem_id, sample_idx) generation rows."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.paths:
        unique = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["problem_id"], row["sample_idx"])
            if key in unique and row != unique[key]:
                raise RuntimeError(f"{path}: conflicting duplicate for {key}")
            unique.setdefault(key, row)
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("w") as handle:
            for row in unique.values():
                handle.write(json.dumps(row) + "\n")
        temp.replace(path)
        print(f"{path}: retained {len(unique)} unique rows")


if __name__ == "__main__":
    main()
