#!/usr/bin/env python
"""Math accuracy with stored outputs and style counts, optionally with banned tokens (1 GPU, vLLM).

Greedy decoding (qwen-boxed prompt, harness grader, the Stage 1 stop words) on a Stage 1 split, one
output per problem. Each output is stored with its grade and style counts (LaTeX \\( and \\[, dollar
signs, bold, numbered / bulleted lines, "Step N" lines, length), so models and interventions can be
compared problem by problem (paired) and style can be related to correctness.

--ban NAME (repeatable) sets logit bias -100 on every vocabulary token whose text matches:
  dollar    "$"                         (forces other math delimiters)
  paren     "\\(" or "\\)"              (forces $ or display math)
  bracket   "\\[" or "\\]"
  bold      "**"

Output: outputs/stage2/eval/<tag>/results.jsonl and a row in outputs/stage2/eval/summary.jsonl.

    python scripts/stage2_eval_math.py --model base --tag base
    python scripts/stage2_eval_math.py --model base --tag base_nodollar --ban dollar
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from stage1.config import QWEN_BOXED_TEMPLATE, STAGE1_OUTPUT, VLLM
from stage1.harness import STOP_TOKEN_IDS, STOP_WORDS, harness_grade
from stage1.step3 import resolve_model

OUT = STAGE1_OUTPUT.parent / "stage2" / "eval"
BANS = {"dollar": lambda s: "$" in s, "paren": lambda s: "\\(" in s or "\\)" in s,
        "bracket": lambda s: "\\[" in s or "\\]" in s, "bold": lambda s: "**" in s}
STYLE = {"latex_paren": r"\\\(", "latex_bracket": r"\\\[", "dollar": r"(?<!\$)\$(?!\$)", "dollar2": r"\$\$",
         "bold": r"\*\*", "numbered_lines": r"(?m)^\s*\d+\.\s", "bullet_lines": r"(?m)^\s*[-*]\s",
         "step_lines": r"(?m)^\s*(?:#+\s*)?(?:\*\*)?Step \d", "header_lines": r"(?m)^\s*#+\s"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model name (config) or checkpoint path")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--limit", type=int, default=0, help="first N problems per benchmark (0: all)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--ban", action="append", default=[], choices=sorted(BANS))
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    path = resolve_model(a.model) if not Path(a.model).exists() else a.model
    probs = [json.loads(x) for x in (STAGE1_OUTPUT / "splits" / f"{a.split}.jsonl").read_text().splitlines() if x.strip()]
    if a.limit:
        per = {}
        probs = [p for p in probs if per.setdefault(p["benchmark"], []).append(p) or len(per[p["benchmark"]]) <= a.limit]
    bias = {}
    if a.ban:
        tok = AutoTokenizer.from_pretrained(path)
        for i in range(len(tok)):
            s = tok.decode([i])
            if any(BANS[b](s) for b in a.ban):
                bias[i] = -100.0
    params = SamplingParams(n=1, temperature=0.0, top_p=1.0, top_k=-1, max_tokens=a.max_tokens, seed=0,
                            stop=list(STOP_WORDS), stop_token_ids=list(STOP_TOKEN_IDS), logit_bias=bias or None)
    llm = LLM(model=path, dtype=VLLM["dtype"], max_model_len=a.max_tokens + 2048, gpu_memory_utilization=a.gpu_mem,
              generation_config=None, seed=0)
    outs = llm.generate([QWEN_BOXED_TEMPLATE.format(input=p["question"]) for p in probs], params, use_tqdm=False)
    d = OUT / a.tag
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    with (d / "results.jsonl").open("w") as h:
        for p, o in zip(probs, outs):
            c = o.outputs[0]
            g = harness_grade(c.text, p["gold_answer"], p["benchmark"], c.finish_reason)
            r = {"problem_id": p["problem_id"], "benchmark": p["benchmark"], "correct": bool(g["correct"]),
                 "failure_label": g["failure_label"], "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids),
                 **{k: len(re.findall(v, c.text)) for k, v in STYLE.items()}, "text": c.text}
            rows.append(r)
            h.write(json.dumps(r) + "\n")
    acc = float(np.mean([r["correct"] for r in rows]))
    by = {}
    for r in rows:
        by.setdefault(r["benchmark"], []).append(r["correct"])
    summ = {"tag": a.tag, "model": a.model, "path": path, "split": a.split, "n": len(rows), "ban": a.ban,
            "n_banned_tokens": len(bias), "acc": acc, **{f"acc_{b}": float(np.mean(v)) for b, v in sorted(by.items())},
            "frac_uses_paren": float(np.mean([r["latex_paren"] > 0 for r in rows])),
            "frac_uses_dollar": float(np.mean([r["dollar"] > 0 for r in rows])),
            "frac_uses_bold": float(np.mean([r["bold"] > 0 for r in rows])),
            "mean_tokens": float(np.mean([r["n_tokens"] for r in rows])),
            "frac_truncated": float(np.mean([r["finish_reason"] == "length" for r in rows]))}
    with (OUT / "summary.jsonl").open("a") as h:
        h.write(json.dumps(summ) + "\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
