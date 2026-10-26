#!/usr/bin/env python
"""Functional validation for the reconstructed AceCoder checkpoint."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from stage1.config import ACE_MODEL_DIR, BASE_REPO, BASE_REVISION, STAGE1_OUTPUT

PROMPTS = [
    "Write a Python function that returns the gcd of two positive integers.\nAnswer:",
    "Write a Python function that checks whether a string is a palindrome.\nAnswer:",
    "Solve for x: 3x + 7 = 25.\nAnswer:",
    "What is the sum of the first 20 positive integers?\nAnswer:",
    "Find the derivative of x^3 - 2x.\nAnswer:",
]


@torch.no_grad()
def generate(model, tokenizer, prompts):
    batch = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    output = model.generate(
        **batch, do_sample=False, max_new_tokens=128,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    return [
        tokenizer.decode(ids[batch.input_ids.shape[1]:], skip_special_tokens=True)
        for ids in output
    ]


@torch.no_grad()
def mean_nll(model, token_ids):
    inputs = token_ids[:, :-1].to(model.device)
    targets = token_ids[:, 1:].to(model.device)
    logits = model(inputs).logits.float()
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten()).item()


def main() -> None:
    base_dir = snapshot_download(BASE_REPO, revision=BASE_REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(base_dir)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_dir, torch_dtype=torch.bfloat16, device_map={"": 0},
    ).eval()
    ace = AutoModelForCausalLM.from_pretrained(
        ACE_MODEL_DIR, torch_dtype=torch.bfloat16, device_map={"": 0},
    ).eval()

    base_outputs = generate(base, tokenizer, PROMPTS)
    ace_outputs = generate(ace, tokenizer, PROMPTS)
    nll_rows = []
    for prompt, continuation in zip(PROMPTS[:3], base_outputs[:3]):
        ids = tokenizer(prompt + continuation, return_tensors="pt").input_ids
        base_nll = mean_nll(base, ids)
        ace_nll = mean_nll(ace, ids)
        nll_rows.append({
            "prompt": prompt, "tokens": ids.shape[1],
            "base_nll": base_nll, "acecoder_nll": ace_nll,
            "absolute_difference": abs(base_nll - ace_nll),
        })

    report = {
        "generations": [
            {"prompt": p, "base": b, "acecoder": a}
            for p, b, a in zip(PROMPTS, base_outputs, ace_outputs)
        ],
        "teacher_forced_nll": nll_rows,
        "mean_absolute_nll_difference": sum(r["absolute_difference"] for r in nll_rows) / len(nll_rows),
    }
    STAGE1_OUTPUT.mkdir(parents=True, exist_ok=True)
    path = STAGE1_OUTPUT / "acecoder_functional_check.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
