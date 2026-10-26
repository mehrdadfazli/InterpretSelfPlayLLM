#!/usr/bin/env python
"""Resumable vLLM generation for Stage 1 reproduction and discovery sampling."""

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import torch
import transformers
import vllm
from huggingface_hub import snapshot_download
from vllm import LLM, SamplingParams

from stage1.config import AZR_BOXED_TEMPLATE, MODEL_SPECS, QWEN_BOXED_TEMPLATE, STAGE1_OUTPUT
from stage1.grading import failure_label, grade_text, load_azr_benchmark, prepare_example


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def resolve_model(name: str) -> tuple[str, str]:
    spec = MODEL_SPECS[name]
    path = Path(spec["path"])
    if path.exists():
        return str(path), spec["revision"]
    cached = snapshot_download(spec["path"], revision=spec["revision"], local_files_only=True)
    return cached, spec["revision"]


def load_problems(args) -> list[dict]:
    if args.mode in {"repro", "elicitation"}:
        records = []
        for benchmark in args.benchmarks:
            raw = load_azr_benchmark(benchmark)
            records.extend(prepare_example(row, benchmark, i) for i, row in enumerate(raw))
        return records
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    if any(record.get("split") != "discovery" for record in records):
        raise RuntimeError("Sampling input must contain discovery records only")
    return records[:args.limit] if args.limit else records


def completed_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        keys.add((row["problem_id"], row["sample_idx"]))
    return keys


def chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["repro", "elicitation", "sample"], required=True)
    parser.add_argument("--model", choices=MODEL_SPECS, required=True)
    parser.add_argument("--benchmarks", nargs="+", default=["math500", "olympiadbench"])
    parser.add_argument("--input", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--chunk-size", type=int, default=16)
    args = parser.parse_args()
    if args.mode == "sample" and args.input is None:
        parser.error("--input is required for sampling")

    if args.mode in {"repro", "elicitation"}:
        parameters = dict(
            n=1, temperature=0.0, top_p=1.0, top_k=-1, max_tokens=16000,
            seed=2, repetition_penalty=1.0,
        )
        output_dir = STAGE1_OUTPUT / (
            "repro" if args.mode == "repro" else "prompt_elicitation"
        ) / args.model
        prompt_template = AZR_BOXED_TEMPLATE if args.mode == "repro" else QWEN_BOXED_TEMPLATE
    else:
        parameters = dict(
            n=16, temperature=0.6, top_p=0.95, top_k=-1, max_tokens=8192,
            seed=0, repetition_penalty=1.0,
        )
        suffix = "pilot" if args.limit else "samples"
        output_dir = STAGE1_OUTPUT / suffix / args.model
        prompt_template = AZR_BOXED_TEMPLATE
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "results.jsonl"

    model_path, revision = resolve_model(args.model)
    problems = load_problems(args)
    expected_samples = parameters["n"]
    done = completed_keys(output_path)
    pending = [
        p for p in problems
        if any((p["problem_id"], i) not in done for i in range(expected_samples))
    ]

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    metadata = {
        "mode": args.mode,
        "model_name": args.model,
        "model_source": MODEL_SPECS[args.model]["path"],
        "model_revision": revision,
        "resolved_model_path": model_path,
        "generation_config": None,
        "generation_config_note": "disabled; all sampling parameters are explicit",
        "sampling_parameters": parameters,
        "prompt_template": prompt_template,
        "prompt_source": (
            'AZR eval PROMPT_TEMPLATES["qwen-boxed"]'
            if args.mode == "elicitation"
            else 'AZR eval PROMPT_TEMPLATES["azr_boxed"]'
        ),
        "problem_count": len(problems),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "vllm_version": vllm.__version__,
        "python_version": platform.python_version(),
        "gpu": gpu,
        "slurm_job_id": subprocess.run(
            ["bash", "-lc", "printf %s \"$SLURM_JOB_ID\""], capture_output=True, text=True
        ).stdout,
        "started_at_unix": time.time(),
    }
    atomic_json(output_dir / "run_meta.json", metadata)

    if not pending:
        print("All requested records already complete.")
        return
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=32768,
        gpu_memory_utilization=0.90,
        generation_config=None,
        seed=parameters["seed"],
    )
    sampling = SamplingParams(**parameters)

    with output_path.open("a", buffering=1) as handle:
        for batch in chunks(pending, args.chunk_size):
            prompts = [prompt_template.format(input=p["question"]) for p in batch]
            requests = llm.generate(prompts, sampling, use_tqdm=True)
            for problem, request in zip(batch, requests):
                for sample_idx, output in enumerate(request.outputs):
                    key = (problem["problem_id"], sample_idx)
                    if key in done:
                        continue
                    extracted, correct = grade_text(
                        output.text, problem["gold_answer"], problem["benchmark"]
                    )
                    record = {
                        "problem_id": problem["problem_id"],
                        "benchmark": problem["benchmark"],
                        "index": problem["index"],
                        "model": args.model,
                        "sample_idx": sample_idx,
                        "prompt_token_ids": list(request.prompt_token_ids),
                        "output_token_ids": list(output.token_ids),
                        "text": output.text,
                        "finish_reason": output.finish_reason,
                        "num_output_tokens": len(output.token_ids),
                        "gold_answer": problem["gold_answer"],
                        "extracted_answer": extracted,
                        "correct": bool(correct),
                        "failure_label": failure_label(
                            bool(correct), extracted, output.finish_reason
                        ),
                    }
                    handle.write(json.dumps(record) + "\n")
                    done.add(key)
            handle.flush()
    metadata["finished_at_unix"] = time.time()
    metadata["records_written"] = len(done)
    atomic_json(output_dir / "run_meta.json", metadata)


if __name__ == "__main__":
    main()
