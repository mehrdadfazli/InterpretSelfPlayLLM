#!/usr/bin/env python
"""Step 3a: sample base / AZR / AceCoder on CRUXEval deduction (o) and abduction (i) tasks.

Same settings as Stage 1 discovery sampling: qwen-boxed chat prompt, 16 samples, T = 0.6,
top-p = 0.95, 8,192 tokens, seed 0, harness stop strings and stop ids, vLLM bf16, no
generation_config. CRUXEval functions are split 50/50 by id with a fixed seed (both task types of a
function go to the same half); only the discovery half is sampled here.

Output: outputs/stage2/code/samples/<model>.jsonl, one line per sample (token ids, text, answer,
label). Resumable per prompt chunk.

    python scripts/stage2_code_sample.py --model azr
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import vllm
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from stage1.config import SAMPLING, STAGE1_OUTPUT, VLLM
from stage1.harness import STOP_TOKEN_IDS, STOP_WORDS
from stage1.step3 import resolve_model
from stage2.code_tasks import build_prompt, grade

CODE_DIR = STAGE1_OUTPUT.parent / "stage2" / "code"
CRUX_PATH = Path(os.environ.get("CRUXEVAL_PATH", "/scratch/bwei2/data/cruxeval/test.jsonl"))
SPLIT_SEED = 0


def load_split() -> dict[str, list[dict]]:
    recs = [json.loads(x) for x in CRUX_PATH.read_text().splitlines() if x.strip()]
    ids = sorted(r["id"] for r in recs)
    rng = np.random.default_rng(SPLIT_SEED)
    disc = set(rng.choice(ids, size=len(ids) // 2, replace=False).tolist())
    split_path = CODE_DIR / "split.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps({"seed": SPLIT_SEED, "source": str(CRUX_PATH),
                                      "discovery": sorted(disc), "heldout": sorted(set(ids) - disc)}) + "\n")
    return {"discovery": [r for r in recs if r["id"] in disc], "heldout": [r for r in recs if r["id"] not in disc]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="registered name (base, azr, base3b, ...) or checkpoint path")
    parser.add_argument("--role", help="output name, e.g. base / azr (default: --model)")
    parser.add_argument("--tag", default="", help="output folder suffix: outputs/stage2/code<tag>")
    parser.add_argument("--split", default="discovery")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--chunk", type=int, default=100)
    args = parser.parse_args()
    global CODE_DIR
    CODE_DIR = CODE_DIR.parent / (CODE_DIR.name + args.tag)
    role = args.role or args.model

    recs = load_split()[args.split][:args.limit] if args.limit else load_split()[args.split]
    jobs = [(task, r) for r in recs for task in ("o", "i")]
    out_dir = CODE_DIR / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{role}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(x)["problem_id"] for x in out_path.read_text().splitlines() if x.strip()}
    pending = [(t, r) for t, r in jobs if f"crux_{t}/{r['id']}" not in done]
    print(f"{role} ({args.model}): {len(pending)} of {len(jobs)} prompts pending", flush=True)

    s = SAMPLING["sample"]
    params = SamplingParams(n=s["n"], temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"],
                            max_tokens=s["max_tokens"], repetition_penalty=s["repetition_penalty"],
                            seed=s["seed"], stop=list(STOP_WORDS), stop_token_ids=list(STOP_TOKEN_IDS))
    (out_dir / f"{role}_run_meta.json").write_text(json.dumps({
        "model_path": resolve_model(args.model), "vllm_version": vllm.__version__, "split": args.split,
        "sampling": {k: s[k] for k in s}, "stop": STOP_WORDS, "stop_token_ids": STOP_TOKEN_IDS,
        "dtype": VLLM["dtype"], "generation_config": None}, indent=1) + "\n")
    if not pending:
        return
    llm = LLM(model=resolve_model(args.model), dtype=VLLM["dtype"], trust_remote_code=True,
              max_model_len=VLLM["max_model_len_continuation"],
              gpu_memory_utilization=VLLM["gpu_memory_utilization"], generation_config=None,
              seed=s["seed"])
    tok = llm.get_tokenizer()
    with out_path.open("a", buffering=1) as handle:
        for c in range(0, len(pending), args.chunk):
            start = time.time()
            chunk = pending[c:c + args.chunk]
            prompts = [tok.encode(build_prompt(t, r), add_special_tokens=False) for t, r in chunk]
            outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], params, use_tqdm=False)
            for (task, rec), p_ids, out in zip(chunk, prompts, outs):
                texts = [o.text for o in out.outputs]
                graded = grade(task, rec, texts)
                for i, (o, g) in enumerate(zip(out.outputs, graded)):
                    label = "truncated" if (o.finish_reason == "length" and not g["correct"]) else g["label"]
                    handle.write(json.dumps({
                        "problem_id": f"crux_{task}/{rec['id']}", "benchmark": f"crux_{task}", "task": task,
                        "crux_id": rec["id"], "sample_idx": i, "prompt_token_ids": p_ids,
                        "output_token_ids": list(o.token_ids), "text": o.text,
                        "finish_reason": o.finish_reason, "stop_reason": o.stop_reason,
                        "answer": g["answer"], "correct": g["correct"], "label": label,
                    }) + "\n")
            print(f"{c + len(chunk)}/{len(pending)} prompts, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
