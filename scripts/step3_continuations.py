#!/usr/bin/env python
"""Steps 3c-3d: candidate divergence positions and the base-model continuation filter.

Candidates: output positions t with m_azr > 0 > m_base. For each, the base continues greedily from
prompt + y_<t + base_argmax_t (vLLM, prefix caching, harness stop ids and strings, total output
capped at 8,192 tokens including the forced prefix), and the result is graded with the harness.
If the forced token is itself a stop token id or contains a stop string, the base would have
stopped there, so nothing is generated and the prefix is graded as is.

One JSON line per candidate in outputs/stage1/step3_continuations/results.jsonl; resumable per
problem. --pilot runs the 20 seed-0 pilot problems; --cap N samples N candidates per problem.

Step 3f (matched control): --branch azr forces AZR's own token y_t instead of the base argmax, with
otherwise identical settings, and writes to outputs/stage1/step3_continuations_azr/.
"""

import argparse
import json
import time

import numpy as np
import vllm
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from stage1.config import SAMPLING, VLLM
from stage1.harness import STOP_TOKEN_IDS, STOP_WORDS, harness_code, harness_grade
from stage1.step3 import (
    CONTINUATIONS_AZR_DIR, CONTINUATIONS_DIR, TOTAL_OUTPUT_CAP, load_margins, load_traces, pilot_ids, resolve_model,
    stops_generation, update_run_meta,
)

SEED = 0


def candidates(trace: dict, cap: int | None) -> tuple[list[int], int]:
    azr, base = load_margins("azr", trace["problem_id"]), load_margins("base", trace["problem_id"])
    positions = np.flatnonzero((azr["margin"] > 0) & (base["margin"] < 0))
    total = len(positions)
    if cap is not None and total > cap:
        positions = np.sort(np.random.default_rng(SEED).choice(positions, size=cap, replace=False))
    return positions.tolist(), total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--cap", type=int)
    parser.add_argument("--branch", choices=["base", "azr"], default="base",
                        help="forced token at t: base argmax (3d) or AZR's own y_t (3f)")
    args = parser.parse_args()
    out_dir = CONTINUATIONS_DIR if args.branch == "base" else CONTINUATIONS_AZR_DIR

    traces = load_traces()
    if args.pilot:
        keep = set(pilot_ids(traces))
        traces = [t for t in traces if t["problem_id"] in keep]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.jsonl"
    timing_path = out_dir / "timings.json"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["problem_id"] for line in out_path.read_text().splitlines()}
    timings = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    pending = [t for t in traces if t["problem_id"] not in done]
    print(f"{len(pending)} of {len(traces)} problems pending", flush=True)

    parameters = {k: v for k, v in SAMPLING["continuation"].items() if k != "total_output_cap"}
    parameters.update(stop=list(STOP_WORDS), stop_token_ids=list(STOP_TOKEN_IDS))
    update_run_meta("continuation" if args.branch == "base" else "continuation_azr_branch", {
        "forced_token": "base argmax" if args.branch == "base" else "AZR trace token y_t",
        "model": "base", "model_path": resolve_model("base"), "vllm_version": vllm.__version__,
        "sampling_parameters": parameters, "total_output_cap": TOTAL_OUTPUT_CAP,
        "enable_prefix_caching": True, "generation_config": None,
        "candidate_cap": args.cap, "candidate_cap_seed": SEED if args.cap else None,
    })
    if not pending:
        return
    llm = LLM(
        model=resolve_model("base"), dtype=VLLM["dtype"], trust_remote_code=True,
        max_model_len=VLLM["max_model_len_continuation"],
        gpu_memory_utilization=VLLM["gpu_memory_utilization"], generation_config=None,
        enable_prefix_caching=True, seed=SEED,
    )
    tokenizer = llm.get_tokenizer()

    with out_path.open("a", buffering=1) as handle:
        for trace in pending:
            start = time.time()
            prompt, y = trace["prompt_token_ids"], trace["output_token_ids"]
            base = load_margins("base", trace["problem_id"])
            positions, total = candidates(trace, args.cap)
            rows, requests, params, slots = [], [], [], []
            for t in positions:
                forced = int(base["top5_ids"][t, 0]) if args.branch == "base" else int(y[t])
                prefix_ids = y[:t] + [forced]
                row = {
                    "problem_id": trace["problem_id"], "benchmark": trace["benchmark"],
                    "t": t, "T": trace["T"], "y_t": int(y[t]), "base_token": forced,
                    "n_candidates_total": total, "capped": args.cap is not None and total > args.cap,
                    "prefix_text": tokenizer.decode(prefix_ids, skip_special_tokens=True),
                }
                stop = stops_generation(forced, tokenizer.decode([forced]))
                remaining = TOTAL_OUTPUT_CAP - len(prefix_ids)
                if stop is not None:
                    row.update(continuation_ids=[], continuation_text="", finish_reason="stop",
                               stop_reason=stop, generated=False)
                elif remaining < 1:
                    row.update(continuation_ids=[], continuation_text="", finish_reason="length",
                               stop_reason=None, generated=False)
                else:
                    slots.append(len(rows))
                    requests.append(TokensPrompt(prompt_token_ids=prompt + prefix_ids))
                    params.append(SamplingParams(max_tokens=remaining, **parameters))
                rows.append(row)
            if requests:
                outputs = llm.generate(requests, params, use_tqdm=False)
                for slot, output in zip(slots, outputs):
                    completion = output.outputs[0]
                    rows[slot].update(
                        continuation_ids=list(completion.token_ids),
                        continuation_text=completion.text,
                        finish_reason=completion.finish_reason,
                        stop_reason=completion.stop_reason, generated=True,
                    )
            for row in rows:
                full = row["prefix_text"] + row["continuation_text"]
                graded = harness_grade(full, trace["gold_answer"], trace["benchmark"],
                                       row["finish_reason"])
                row.update(
                    continuation_label=graded["failure_label"],
                    continuation_answer=graded["extracted_answer"],
                    continuation_tokens=len(row["continuation_ids"]),
                    harness_trimmed=harness_code(full) != full.rstrip().strip(),
                )
                handle.write(json.dumps(row) + "\n")
            timings[trace["problem_id"]] = {"seconds": time.time() - start,
                                            "candidates": len(rows), "generated": len(requests)}
            timing_path.write_text(json.dumps(timings, indent=1) + "\n")
            print(f"{trace['problem_id']}: {len(rows)} candidates, "
                  f"{timings[trace['problem_id']]['seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
