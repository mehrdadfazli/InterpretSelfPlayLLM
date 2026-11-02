#!/usr/bin/env python
"""Step 3b: teacher-force the AZR traces through one model and save per-position margins.

HF transformers, bf16 weights, batch size 1. The final hidden states go through lm_head in fp32,
in chunks of positions, so the full [seq, vocab] logits are never materialized. For each output
position t (predicting y_t) this saves:
  margin  = l[y_t] - max_{v != y_t} l[v]
  logprob = log softmax(l)[y_t]
  top5_ids, top5_logits
One npz per problem in outputs/stage1/margins/<model>/. Resumable.
"""

import argparse
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from stage1.step3 import MARGINS_DIR, file_key, load_traces, resolve_model, update_run_meta

CHUNK = 1024


@torch.no_grad()
def position_stats(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> dict:
    margins, logprobs, top_ids, top_logits = [], [], [], []
    for start in range(0, hidden.shape[0], CHUNK):
        logits = hidden[start:start + CHUNK].float() @ weight.T
        y = targets[start:start + CHUNK]
        target_logit = logits.gather(1, y[:, None]).squeeze(1)
        values, ids = logits.topk(5, dim=-1)
        best_other = torch.where(ids[:, 0] == y, values[:, 1], values[:, 0])
        margins.append(target_logit - best_other)
        logprobs.append(target_logit - torch.logsumexp(logits, dim=-1))
        top_ids.append(ids)
        top_logits.append(values)
    cat = lambda xs: torch.cat(xs).cpu().numpy()  # noqa: E731
    return {
        "margin": cat(margins).astype(np.float32),
        "logprob": cat(logprobs).astype(np.float32),
        "top5_ids": cat(top_ids).astype(np.int32),
        "top5_logits": cat(top_logits).astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["base", "acecoder", "azr"], required=True)
    parser.add_argument("--problems", nargs="*", help="problem ids (default: all traces)")
    args = parser.parse_args()

    traces = load_traces()
    if args.problems:
        traces = [t for t in traces if t["problem_id"] in set(args.problems)]
    out_dir = MARGINS_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = [t for t in traces if not (out_dir / f"{file_key(t['problem_id'])}.npz").exists()]
    print(f"{args.model}: {len(pending)} of {len(traces)} problems pending", flush=True)
    if not pending:
        return

    model = AutoModelForCausalLM.from_pretrained(
        resolve_model(args.model), torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()
    weight = model.lm_head.weight.float()  # fp32 copy for exact margins
    timings = {}
    for trace in pending:
        start = time.time()
        prompt, output = trace["prompt_token_ids"], trace["output_token_ids"]
        ids = torch.tensor([prompt + output], device="cuda")
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        # hidden at position i predicts token i + 1; output token t sits at len(prompt) + t.
        hidden = hidden[len(prompt) - 1: len(prompt) + len(output) - 1]
        stats = position_stats(hidden, weight, ids[0, len(prompt):])
        np.savez(out_dir / f"{file_key(trace['problem_id'])}.npz",
                 y=np.array(output, dtype=np.int32), **stats)
        timings[trace["problem_id"]] = time.time() - start
    meta_path = out_dir / "timings.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta_path.write_text(json.dumps({**old, **timings}, indent=1) + "\n")
    update_run_meta(f"margins_{args.model}", {
        "model_path": resolve_model(args.model), "dtype": "bfloat16", "lm_head_dtype": "float32",
        "batch_size": 1, "attn_implementation": "sdpa", "generation_config": None,
        "problems_done": len(old) + len(timings),
    })
    print(f"{args.model}: done, {sum(timings.values()):.1f} s for {len(timings)} problems", flush=True)


if __name__ == "__main__":
    main()
