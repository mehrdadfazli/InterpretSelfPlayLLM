#!/usr/bin/env python
"""Resumable vLLM generation for Stage 1 reproduction and discovery sampling (qwen-boxed).

Modes (prompt, stops and sampling parameters from configs/stage1.yaml):
  repro   greedy, full AZR-repo benchmarks (--benchmarks)  -> outputs/stage1/repro_qwenboxed/<model>
  gate    greedy, discovery split filtered to --benchmarks -> outputs/stage1/gsm8k_gate_qwenboxed/<model>
  sample  16 samples, discovery split                      -> outputs/stage1/samples_qwenboxed/<model>
          (with --limit                                    -> outputs/stage1/pilot_qwenboxed/<model>)
Outputs are graded with the vendored Qwen harness. The earlier azr_boxed / elicitation paths are in
archive/scripts/run_stage1_generation_azrboxed.py.
"""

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

from stage1.config import MODEL_SPECS, QWEN_BOXED_TEMPLATE, SAMPLING, STAGE1_OUTPUT, VLLM
from stage1.grading import failure_label, load_azr_benchmark, prepare_example
from stage1.harness import STOP_TOKEN_IDS, STOP_WORDS, harness_code, harness_grade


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
    if args.mode == "repro":
        records = []
        for benchmark in args.benchmarks:
            raw = load_azr_benchmark(benchmark)
            records.extend(prepare_example(row, benchmark, i) for i, row in enumerate(raw))
        return records
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    if any(record.get("split") != "discovery" for record in records):
        raise RuntimeError("Sampling input must contain discovery records only")
    if args.mode == "gate":
        records = [record for record in records if record["benchmark"] in args.benchmarks]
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
    parser.add_argument("--mode", choices=["repro", "sample", "gate"], required=True)
    parser.add_argument("--prompt", choices=["qwen-boxed"], default="qwen-boxed",
                        help="only qwen-boxed is supported (kept for existing commands)")
    parser.add_argument("--model", choices=MODEL_SPECS, required=True)
    parser.add_argument("--benchmarks", nargs="+", default=["math500", "olympiadbench"])
    parser.add_argument("--input", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--chunk-size", type=int, default=16)
    args = parser.parse_args()
    if args.mode in {"sample", "gate"} and args.input is None:
        parser.error("--input is required for sampling and the gate")
    if args.mode in {"repro", "gate"}:
        parameters = dict(SAMPLING["greedy"])
        directory = {"repro": "repro", "gate": "gsm8k_gate"}[args.mode]
    else:
        parameters = dict(SAMPLING["sample"])
        directory = "pilot" if args.limit else "samples"
    output_dir = STAGE1_OUTPUT / (directory + "_qwenboxed") / args.model
    prompt_template = QWEN_BOXED_TEMPLATE
    # math_eval.py's stop strings for qwen prompts plus its qwen2 stop ids. The strings matter:
    # the base writes the next turn as plain text ("user\n...") and never emits <|im_end|>.
    parameters["stop"] = list(STOP_WORDS)
    parameters["stop_token_ids"] = list(STOP_TOKEN_IDS)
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
        "prompt_source": 'AZR eval PROMPT_TEMPLATES["qwen-boxed"]',
        "grader": "vendored Qwen harness: extract_answer + math_verify (stage1.harness)",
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
        dtype=VLLM["dtype"],
        trust_remote_code=True,
        max_model_len=VLLM["max_model_len_generation"],
        gpu_memory_utilization=VLLM["gpu_memory_utilization"],
        generation_config=None,
        seed=parameters["seed"],
    )
    tokenizer = llm.get_tokenizer()
    special = {t: tokenizer.encode(t, add_special_tokens=False)
               for t in ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]}
    if special != {"<|im_start|>": [151644], "<|im_end|>": [151645], "<|endoftext|>": [151643]}:
        raise RuntimeError(f"Unexpected chat special-token ids: {special}")
    metadata["special_token_ids"] = special
    atomic_json(output_dir / "run_meta.json", metadata)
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
                    graded = harness_grade(output.text, problem["gold_answer"],
                                           problem["benchmark"], output.finish_reason)
                    extracted, correct = graded["extracted_answer"], graded["correct"]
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
                    # True when the harness's stop words cut the text before extraction.
                    record["harness_trimmed"] = (
                        harness_code(output.text) != output.text.rstrip().strip()
                    )
                    # The stop string or token id that ended generation (None at EOS/length).
                    record["stop_reason"] = output.stop_reason
                    handle.write(json.dumps(record) + "\n")
                    done.add(key)
            handle.flush()
    metadata["finished_at_unix"] = time.time()
    metadata["records_written"] = len(done)
    atomic_json(output_dir / "run_meta.json", metadata)


if __name__ == "__main__":
    main()
