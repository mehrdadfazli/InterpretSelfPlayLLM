"""No-GPU check of a fresh clone, using only committed files. Run after `source env.sh`.

Needs the AZR repo clone ($AZR_REPO_DIR) for the harness; no model weights, no OneDrive files.
  1. loads outputs/stage1/step3_traces.jsonl and divergence_tokens.parquet and checks they agree;
  2. re-grades a few saved AZR traces with the harness (all should be correct);
  3. re-scores a few stored continuation answers against the gold (labels should match).
"""
import argparse
import json
import random

import pandas as pd

from stage1.config import STAGE1_OUTPUT
from stage1.harness import harness_correct, harness_grade


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=8, help="traces and continuations to re-grade")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    traces = [json.loads(line) for line in open(STAGE1_OUTPUT / "step3_traces.jsonl")]
    div = pd.read_parquet(STAGE1_OUTPUT / "divergence_tokens.parquet")
    selected = [json.loads(line) for line in open(STAGE1_OUTPUT / "selected_problems_qwenboxed.jsonl")]
    by_id = {trace["problem_id"]: trace for trace in traces}
    print(f"{len(selected)} selected problems, {len(traces)} traces, {len(div)} candidate tokens, "
          f"{int(div.confirmed.sum())} confirmed, {int(div.decisive.sum())} decisive "
          f"in {div[div.decisive].problem_id.nunique()} problems")

    assert {row["problem_id"] for row in selected} == set(by_id), "traces != selected problems"
    assert all(len(trace["output_token_ids"]) == trace["T"] for trace in traces)
    assert set(div.problem_id) <= set(by_id), "candidate from an unknown problem"
    assert (div["T"] == div.problem_id.map(lambda pid: by_id[pid]["T"])).all(), "T differs from trace"
    assert ((div.t >= 0) & (div.t < div["T"])).all()
    assert (div.y_t == [by_id[pid]["output_token_ids"][t] for pid, t in zip(div.problem_id, div.t)]).all()
    assert ((div.m_azr > 0) & (div.m_base < 0)).all(), "candidate rule m_azr > 0 > m_base"
    assert (div.confirmed == (div.continuation_label == "wrong")).all()
    assert (div.decisive == (div.confirmed & (div.azr_branch_label == "correct"))).all()
    print("traces and parquet agree")

    for trace in rng.sample(traces, args.n):
        graded = harness_grade(trace["text"], trace["gold_answer"], trace["benchmark"],
                               trace["finish_reason"])
        print(f"  trace {trace['problem_id']:<22} gold={trace['gold_answer']!r:<14} "
              f"extracted={graded['extracted_answer']!r:<14} {graded['failure_label']}")
        assert graded["failure_label"] == "correct", "AZR trace should be correct"

    scored = div[div.continuation_label.isin(["correct", "wrong"])]
    for _, row in scored.sample(args.n, random_state=args.seed).iterrows():
        correct = harness_correct(row.continuation_answer, by_id[row.problem_id]["gold_answer"])
        print(f"  continuation {row.problem_id:<15} t={row.t:<5} "
              f"answer={row.continuation_answer!r:<14} stored={row.continuation_label:<8} rescored={correct}")
        assert correct == (row.continuation_label == "correct")
    print("smoke check passed")


if __name__ == "__main__":
    main()
