#!/usr/bin/env python
"""Sampled token effect (decisions.md D5): is a divergence token a real flip or greedy noise?

For each Stage 1 candidate that is confirmed (base branch wrong) or reverse (AZR branch wrong, base
branch correct) -- 258 + 56 = 314 tokens -- the base continues k = 8 times at T = 0.6 / top-p 0.95
from prompt + y_<t + forced token, once with forced = AZR's y_t ("azr" branch) and once with forced =
the base argmax ("base" branch). Token effect = p_correct(azr branch) - p_correct(base branch).

Otherwise identical to the Stage 1 continuations: vLLM, prefix caching, harness stop strings and ids,
total output (prefix + continuation) capped at 8,192 tokens, harness grading. A forced token that is
itself a stop token or contains a stop string is graded as is, for all k samples.

Output: outputs/stage2/sampled_effect/results.jsonl, one line per (token, branch, sample);
resumable per problem.
"""

import argparse
import json
import time

import pandas as pd
import vllm
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from stage1.config import SAMPLING, STAGE1_OUTPUT, VLLM
from stage1.harness import STOP_TOKEN_IDS, STOP_WORDS, harness_grade
from stage1.step3 import DIVERGENCE_PATH, TOTAL_OUTPUT_CAP, load_traces, resolve_model, stops_generation

OUT_DIR = STAGE1_OUTPUT.parent / "stage2" / "sampled_effect"
SEED = 0


def selected_tokens() -> pd.DataFrame:
    div = pd.read_parquet(DIVERGENCE_PATH)
    confirmed = div.continuation_label == "wrong"
    reverse = (div.azr_branch_label == "wrong") & (div.continuation_label == "correct")
    sel = div[confirmed | reverse].copy()
    sel["set"] = ["confirmed" if c else "reverse" for c in confirmed[confirmed | reverse]]
    return sel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--limit", type=int, help="first N problems (pilot)")
    args = parser.parse_args()

    sel = selected_tokens()
    traces = {t["problem_id"]: t for t in load_traces()}
    problems = sorted(sel.problem_id.unique())[:args.limit] if args.limit else sorted(sel.problem_id.unique())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "results.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["problem_id"] for line in out_path.read_text().splitlines() if line.strip()}
    pending = [p for p in problems if p not in done]
    print(f"{len(sel)} tokens in {len(problems)} problems; {len(pending)} problems pending", flush=True)

    s = SAMPLING["sample"]
    base_params = dict(n=args.k, temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"],
                       repetition_penalty=s["repetition_penalty"],
                       stop=list(STOP_WORDS), stop_token_ids=list(STOP_TOKEN_IDS))
    (OUT_DIR / "run_meta.json").write_text(json.dumps({
        "model": "base", "model_path": resolve_model("base"), "vllm_version": vllm.__version__,
        "sampling_parameters": base_params, "llm_seed": SEED, "total_output_cap": TOTAL_OUTPUT_CAP,
        "enable_prefix_caching": True, "generation_config": None, "n_tokens": len(sel),
    }, indent=1) + "\n")
    if not pending:
        return
    llm = LLM(model=resolve_model("base"), dtype=VLLM["dtype"], trust_remote_code=True,
              max_model_len=VLLM["max_model_len_continuation"],
              gpu_memory_utilization=VLLM["gpu_memory_utilization"], generation_config=None,
              enable_prefix_caching=True, seed=SEED)
    tokenizer = llm.get_tokenizer()

    with out_path.open("a", buffering=1) as handle:
        for pid in pending:
            start = time.time()
            trace = traces[pid]
            prompt, y = trace["prompt_token_ids"], trace["output_token_ids"]
            jobs, requests, params = [], [], []
            for _, row in sel[sel.problem_id == pid].iterrows():
                t = int(row.t)
                for branch, forced in (("azr", int(row.y_t)), ("base", int(row.base_token))):
                    prefix_ids = y[:t] + [forced]
                    job = {"problem_id": pid, "benchmark": trace["benchmark"], "t": t, "set": row.set,
                           "branch": branch, "forced": forced,
                           "prefix_text": tokenizer.decode(prefix_ids, skip_special_tokens=True)}
                    stop = stops_generation(forced, tokenizer.decode([forced]))
                    remaining = TOTAL_OUTPUT_CAP - len(prefix_ids)
                    if stop is not None or remaining < 1:
                        job["fixed"] = ("stop", "") if stop is not None else ("length", "")
                    else:
                        job["slot"] = len(requests)
                        requests.append(TokensPrompt(prompt_token_ids=prompt + prefix_ids))
                        params.append(SamplingParams(max_tokens=remaining, **base_params))
                    jobs.append(job)
            outputs = llm.generate(requests, params, use_tqdm=False) if requests else []
            for job in jobs:
                if "fixed" in job:
                    samples = [job["fixed"]] * args.k
                else:
                    samples = [(c.finish_reason, c.text) for c in outputs[job["slot"]].outputs]
                for i, (finish, text) in enumerate(samples):
                    graded = harness_grade(job["prefix_text"] + text, trace["gold_answer"],
                                           trace["benchmark"], finish)
                    handle.write(json.dumps({
                        "problem_id": pid, "benchmark": job["benchmark"], "t": job["t"],
                        "set": job["set"], "branch": job["branch"], "sample": i,
                        "label": graded["failure_label"], "answer": graded["extracted_answer"],
                        "finish_reason": finish, "n_chars": len(text),
                    }) + "\n")
            print(f"{pid}: {len(jobs)} branches, {time.time() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
