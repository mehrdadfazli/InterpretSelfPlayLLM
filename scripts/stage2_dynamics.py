#!/usr/bin/env python
"""Step 4: track the localized mechanism across checkpoints of the logged AZR re-run.

For each model (base, released AZR, and every kept re-run checkpoint global_step_N):

  --part internals  (HF, 1 GPU)
    F            mean margin of AZR's token at the Stage 1 decisive tokens, teacher-forcing the fixed
                 Stage 1 traces through the checkpoint itself (fp32 lm_head)
    F_sampled    the same on decisive_sampled tokens (if the sampled-effect run exists)
    patch_S      mean margin change when the fixed component set S (default: top-16 of the final
                 AZR -> base sweep) is copied from the checkpoint into the base
    patch_all    mean margin change for the all-component patch from the checkpoint into the base
  --part accuracy   (vLLM, 1 GPU)
    greedy accuracy (harness grader, qwen-boxed prompt, max 4,096 tokens) on a fixed sample of
    discovery-split problems per benchmark (default 100 each from MATH-500, OlympiadBench, GSM8K)

Rows are appended to outputs/stage2/dynamics/{internals,accuracy}.jsonl, keyed by model name
(resumable). Checkpoints are found under --ckpt-dir (the sidecar's hf_checkpoints folder).

    python scripts/stage2_dynamics.py --part internals --ckpt-dir /scratch/$USER/azr_rerun/azr_coder7b_logged/hf_checkpoints
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stage1.config import QWEN_BOXED_TEMPLATE, STAGE1_OUTPUT, VLLM
from stage1.harness import STOP_TOKEN_IDS, STOP_WORDS, harness_grade
from stage1.step3 import DIVERGENCE_PATH, load_traces, resolve_model
from stage2.patching import Component, all_components, cache_source, run_patched

ROOT = STAGE1_OUTPUT.parent / "stage2"
OUT = ROOT / "dynamics"


def models(ckpt_dir: str | None, every: int, base: str = "base", azr: str = "azr") -> list[tuple[str, str]]:
    out = [(base, resolve_model(base)), (f"{azr}_released", resolve_model(azr))]
    if ckpt_dir:
        steps = sorted((int(re.search(r"(\d+)$", p.name).group(1)), p) for p in Path(ckpt_dir).glob("global_step_*")
                       if (p / "config.json").exists())
        out += [(f"step_{s:04d}", str(p)) for s, p in steps if s % every == 0]
    return out


def done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(x)["model"] for x in path.read_text().splitlines() if x.strip()}


def load(path: str):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def part_internals(todo, set_names: list[str], base_name: str = "base", div_path=DIVERGENCE_PATH,
                   traces_path=None, out_path=None) -> None:
    div = pd.read_parquet(div_path, columns=["problem_id", "t", "y_t", "base_token", "decisive"])
    dec = div[div.decisive]
    sampled = set()
    eff_path = ROOT / "sampled_effect" / "results.jsonl"
    if eff_path.exists() and str(div_path) == str(DIVERGENCE_PATH):
        from stage2.analysis import sampled_effects
        e = sampled_effects(eff_path)
        sampled = set(map(tuple, e.loc[e.effect >= 0.25, ["problem_id", "t"]].to_numpy()))
    if traces_path:
        traces = {json.loads(x)["problem_id"]: json.loads(x) for x in Path(traces_path).read_text().splitlines() if x.strip()}
    else:
        traces = {t["problem_id"]: t for t in load_traces()}
    S = frozenset(Component.parse(c) for c in set_names)
    base = load(resolve_model(base_name))
    from stage2.patching import model_dims
    n_layers, n_heads, _ = model_dims(base)
    ALL = frozenset(all_components(n_layers, n_heads))
    w_base = base.lm_head.weight.float()
    for name, path in todo:
        src = base if name == base_name else load(path)
        w_src = src.lm_head.weight.float()
        own, d_S, d_all, keys = [], [], [], []
        for pid, sub in dec.groupby("problem_id"):
            tr = traces[pid]
            p, o = tr["prompt_token_ids"], tr["output_token_ids"]
            ids = torch.tensor([p + o[:int(sub.t.max())]], device="cuda")
            pos = torch.tensor((len(p) + sub.t.values - 1).tolist(), device="cuda")
            y = torch.tensor(sub.y_t.values.tolist(), device="cuda")
            alt = torch.tensor(sub.base_token.values.tolist(), device="cuda")
            own.append(run_patched(src, None, ids, [frozenset()], pos, y, alt, w_src)["margin"][0])
            cache = cache_source(src, ids)
            r = run_patched(base, cache, ids, [frozenset(), S, ALL], pos, y, alt, w_base)["margin"]
            d_S.append(r[1] - r[0])
            d_all.append(r[2] - r[0])
            keys += [(pid, int(t)) for t in sub.t.values]
            del cache
        own, d_S, d_all = (torch.cat(x).cpu().numpy() for x in (own, d_S, d_all))
        mask = np.array([k in sampled for k in keys]) if sampled else np.zeros(len(keys), bool)
        row = {"model": name, "path": path, "n_tokens": len(keys),
               "F": float(own.mean()), "frac_azr_token_argmax": float((own > 0).mean()),
               "patch_S": float(d_S.mean()), "patch_all": float(d_all.mean()),
               "S_share_of_all": float(d_S.sum() / d_all.sum()) if d_all.sum() else None,
               "F_sampled": float(own[mask].mean()) if mask.any() else None,
               "patch_S_sampled": float(d_S[mask].mean()) if mask.any() else None,
               "set_S": sorted(c.name for c in S)}
        with out_path.open("a") as h:
            h.write(json.dumps(row) + "\n")
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k not in ("path", "set_S")}, flush=True)
        if src is not base:
            del src
            torch.cuda.empty_cache()


def eval_problems(per_benchmark: int, seed: int = 0) -> list[dict]:
    split = [json.loads(x) for x in (STAGE1_OUTPUT / "splits" / "discovery.jsonl").read_text().splitlines() if x.strip()]
    rng = np.random.default_rng(seed)
    out = []
    for bench in ("math500", "olympiadbench", "gsm8k"):
        rows = [r for r in split if r["benchmark"] == bench]
        pick = sorted(rng.choice(len(rows), size=min(per_benchmark, len(rows)), replace=False))
        out += [rows[i] for i in pick]
    return out


def part_accuracy(todo, per_benchmark: int, out_path) -> None:
    from vllm import LLM, SamplingParams
    probs = eval_problems(per_benchmark)
    params = SamplingParams(n=1, temperature=0.0, top_p=1.0, top_k=-1, max_tokens=4096, seed=0,
                            stop=list(STOP_WORDS), stop_token_ids=list(STOP_TOKEN_IDS))
    for name, path in todo:
        llm = LLM(model=path, dtype=VLLM["dtype"], max_model_len=8192, gpu_memory_utilization=0.85,
                  generation_config=None, seed=0, enforce_eager=False)
        prompts = [QWEN_BOXED_TEMPLATE.format(input=p["question"]) for p in probs]
        outs = llm.generate(prompts, params, use_tqdm=False)
        res = []
        for p, o in zip(probs, outs):
            c = o.outputs[0]
            g = harness_grade(c.text, p["gold_answer"], p["benchmark"], c.finish_reason)
            res.append({"benchmark": p["benchmark"], "correct": g["correct"]})
        df = pd.DataFrame(res)
        row = {"model": name, "path": path, "n": len(df), "acc": float(df.correct.mean()),
               **{f"acc_{b}": float(g.correct.mean()) for b, g in df.groupby("benchmark")}}
        with out_path.open("a") as h:
            h.write(json.dumps(row) + "\n")
        print(row, flush=True)
        del llm
        import gc
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True, choices=["internals", "accuracy"])
    parser.add_argument("--ckpt-dir")
    parser.add_argument("--every", type=int, default=10, help="use checkpoints whose step is a multiple")
    parser.add_argument("--set-file", default=str(ROOT / "sets" / "base_from_azr_decisive_decisive_topk_controls.json"))
    parser.add_argument("--set-name", default="top16")
    parser.add_argument("--per-benchmark", type=int, default=100)
    parser.add_argument("--base", default="base")
    parser.add_argument("--azr", default="azr")
    parser.add_argument("--div", default=str(DIVERGENCE_PATH))
    parser.add_argument("--traces")
    parser.add_argument("--tag", default="", help="output suffix, e.g. _3b")
    args = parser.parse_args()
    out_dir = OUT.parent / (OUT.name + args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.part}.jsonl"
    todo = [(n, p) for n, p in models(args.ckpt_dir, args.every, args.base, args.azr) if n not in done_keys(out_path)]
    print(f"{len(todo)} models pending: {[n for n, _ in todo]}", flush=True)
    if args.part == "internals":
        part_internals(todo, json.loads(Path(args.set_file).read_text())[args.set_name], args.base, args.div,
                       args.traces, out_path)
    else:
        part_accuracy(todo, args.per_benchmark, out_path)


if __name__ == "__main__":
    main()
