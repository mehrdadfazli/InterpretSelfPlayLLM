#!/usr/bin/env python
"""Step 3b-d: divergence tokens on CRUXEval code tasks, with the Stage 1 definitions.

  --step select        p_hat per model from the samples; keep Delta(AZR - base) >= 0.375 (as Stage 1)
  --step traces        AZR's lowest-index correct sample per selected problem, stop-string tokens trimmed
  --step margins       teacher-force base / AZR / AceCoder, per-position margin and argmax (fp32 lm_head)
  --step continuations candidates m_azr > 0 > m_base; the base continues greedily from its own argmax
                       (base branch) and from AZR's token (AZR branch); graded by execution
  --step assemble      code_divergence.parquet: decisive = AZR branch correct and base branch wrong

Outputs in outputs/stage2/code/. The parquet has the columns stage2_patch.py needs
(problem_id, t, y_t, base_token, decisive), so patching runs with
  --div outputs/stage2/code/code_divergence.parquet --traces outputs/stage2/code/code_traces.jsonl --tag _code
"""

import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from stage1.harness import STOP_TOKEN_IDS, STOP_WORDS
from stage1.step3 import TOTAL_OUTPUT_CAP, file_key, resolve_model, stops_generation
from stage2.code_tasks import grade

from stage1.config import SAMPLING, STAGE1_OUTPUT, VLLM

CODE_DIR = STAGE1_OUTPUT.parent / "stage2" / "code"
MODELS = ["base", "azr", "acecoder"]
ROLE_MODEL: dict[str, str] = {}  # role -> registered name or checkpoint path (--models)


def model_of(role: str) -> str:
    return resolve_model(ROLE_MODEL.get(role, role))
DELTA_MIN = 0.375


def crux_records() -> dict[str, dict]:
    import os
    from pathlib import Path
    path = Path(os.environ.get("CRUXEVAL_PATH", "/scratch/bwei2/data/cruxeval/test.jsonl"))
    return {r["id"]: r for r in (json.loads(x) for x in path.read_text().splitlines() if x.strip())}


def step_select() -> None:
    phat = defaultdict(dict)
    for m in MODELS:
        path = CODE_DIR / "samples" / f"{m}.jsonl"
        if not path.exists():
            print(f"missing {path}; skipping {m}")
            continue
        acc = defaultdict(list)
        for x in path.read_text().splitlines():
            r = json.loads(x)
            acc[r["problem_id"]].append(r["correct"])
        for pid, v in acc.items():
            phat[pid][m] = float(np.mean(v))
    df = pd.DataFrame.from_dict(phat, orient="index").rename_axis("problem_id").reset_index()
    df["task"] = df.problem_id.str.slice(5, 6)
    df["delta_base"] = df.azr - df.base
    if "acecoder" in df:
        df["delta_ace"] = df.azr - df.acecoder
    df.to_csv(CODE_DIR / "phat.csv", index=False)
    print(df.groupby("task")[[c for c in MODELS if c in df]].mean().round(3).to_string())
    sel = df[df.delta_base >= DELTA_MIN]
    sel.to_json(CODE_DIR / "selected.jsonl", orient="records", lines=True)
    print(f"selected {len(sel)} problems (Delta_base >= {DELTA_MIN}):", sel.task.value_counts().to_dict())


def step_traces() -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_of("azr"))
    sel = pd.read_json(CODE_DIR / "selected.jsonl", lines=True).set_index("problem_id")
    best = {}
    for x in (CODE_DIR / "samples" / "azr.jsonl").read_text().splitlines():
        r = json.loads(x)
        if r["problem_id"] in sel.index and r["correct"]:
            if r["problem_id"] not in best or r["sample_idx"] < best[r["problem_id"]]["sample_idx"]:
                best[r["problem_id"]] = r
    with (CODE_DIR / "code_traces.jsonl").open("w") as h:
        for pid in sorted(best):
            r = best[pid]
            ids = list(r["output_token_ids"])
            ending = [ids.pop()] if ids and ids[-1] in STOP_TOKEN_IDS else []
            keep = len(ids)
            while keep and not r["text"].startswith(tok.decode(ids[:keep])):
                keep -= 1
            out = ids[:keep] + ending
            h.write(json.dumps({
                "problem_id": pid, "benchmark": r["benchmark"], "task": r["task"], "crux_id": r["crux_id"],
                "sample_idx": r["sample_idx"], "prompt_token_ids": r["prompt_token_ids"],
                "output_token_ids": out, "T": len(out), "tokens_trimmed": len(ids) - keep,
                "text": r["text"], **{k: float(sel.loc[pid, k]) for k in ("base", "azr", "delta_base")},
            }) + "\n")
    print(f"{len(best)} traces")


def load_code_traces() -> list[dict]:
    return [json.loads(x) for x in (CODE_DIR / "code_traces.jsonl").read_text().splitlines() if x.strip()]


def step_margins() -> None:
    import torch
    from transformers import AutoModelForCausalLM
    traces = load_code_traces()
    for m in MODELS:
        out_dir = CODE_DIR / "margins" / m
        out_dir.mkdir(parents=True, exist_ok=True)
        pending = [t for t in traces if not (out_dir / f"{file_key(t['problem_id'])}.npz").exists()]
        if not pending:
            continue
        model = AutoModelForCausalLM.from_pretrained(model_of(m), torch_dtype=torch.bfloat16,
                                                     device_map="cuda", attn_implementation="sdpa").eval()
        w = model.lm_head.weight.float()
        with torch.no_grad():
            for t in pending:
                p, o = t["prompt_token_ids"], t["output_token_ids"]
                ids = torch.tensor([p + o], device="cuda")
                hid = model.model(input_ids=ids, use_cache=False).last_hidden_state[0][len(p) - 1:len(p) + len(o) - 1]
                y = ids[0, len(p):]
                margins, top1 = [], []
                for s in range(0, hid.shape[0], 1024):
                    lg = hid[s:s + 1024].float() @ w.T
                    yy = y[s:s + 1024]
                    tgt = lg.gather(1, yy[:, None]).squeeze(1)
                    v, i = lg.topk(2, dim=-1)
                    margins.append(tgt - torch.where(i[:, 0] == yy, v[:, 1], v[:, 0]))
                    top1.append(i[:, 0])
                np.savez(out_dir / f"{file_key(t['problem_id'])}.npz",
                         margin=torch.cat(margins).cpu().numpy().astype(np.float32),
                         top1=torch.cat(top1).cpu().numpy().astype(np.int64))
        del model
        torch.cuda.empty_cache()
        print(f"margins {m}: {len(pending)} traces")


def load_m(model: str, pid: str) -> dict:
    with np.load(CODE_DIR / "margins" / model / f"{file_key(pid)}.npz") as d:
        return {k: d[k] for k in d.files}


def step_continuations() -> None:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    traces = load_code_traces()
    recs = crux_records()
    out_path = CODE_DIR / "continuations.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(x)["problem_id"] for x in out_path.read_text().splitlines() if x.strip()}
    pending = [t for t in traces if t["problem_id"] not in done]
    if not pending:
        return
    c = SAMPLING["continuation"]
    base_params = dict(n=1, temperature=c["temperature"], top_p=c["top_p"], top_k=c["top_k"],
                       repetition_penalty=c["repetition_penalty"], seed=c["seed"],
                       stop=list(STOP_WORDS), stop_token_ids=list(STOP_TOKEN_IDS))
    llm = LLM(model=model_of("base"), dtype=VLLM["dtype"], trust_remote_code=True,
              max_model_len=VLLM["max_model_len_continuation"], gpu_memory_utilization=VLLM["gpu_memory_utilization"],
              generation_config=None, enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    with out_path.open("a", buffering=1) as h:
        for t in pending:
            pid, rec = t["problem_id"], recs[t["crux_id"]]
            mz, mb = load_m("azr", pid), load_m("base", pid)
            pos = np.flatnonzero((mz["margin"] > 0) & (mb["margin"] < 0)).tolist()
            y = t["output_token_ids"]
            jobs, reqs, params = [], [], []
            for pos_t in pos:
                for branch, forced in (("base", int(mb["top1"][pos_t])), ("azr", int(y[pos_t]))):
                    prefix = y[:pos_t] + [forced]
                    job = {"t": pos_t, "branch": branch, "forced": forced,
                           "prefix_text": tok.decode(prefix, skip_special_tokens=True)}
                    if stops_generation(forced, tok.decode([forced])) is not None or TOTAL_OUTPUT_CAP - len(prefix) < 1:
                        job["text"], job["finish"] = "", "stop"
                    else:
                        job["slot"] = len(reqs)
                        reqs.append(TokensPrompt(prompt_token_ids=t["prompt_token_ids"] + prefix))
                        params.append(SamplingParams(max_tokens=TOTAL_OUTPUT_CAP - len(prefix), **base_params))
                    jobs.append(job)
            outs = llm.generate(reqs, params, use_tqdm=False) if reqs else []
            for j in jobs:
                if "slot" in j:
                    j["text"], j["finish"] = outs[j["slot"]].outputs[0].text, outs[j["slot"]].outputs[0].finish_reason
            graded = grade(t["task"], rec, [j["prefix_text"] + j["text"] for j in jobs])
            for j, g in zip(jobs, graded):
                label = "truncated" if (j["finish"] == "length" and not g["correct"]) else g["label"]
                h.write(json.dumps({"problem_id": pid, "t": j["t"], "branch": j["branch"], "forced": j["forced"],
                                    "label": label, "answer": g["answer"], "finish": j["finish"]}) + "\n")
            print(f"{pid}: {len(pos)} candidates", flush=True)


def step_assemble() -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_of("azr"))
    traces = {t["problem_id"]: t for t in load_code_traces()}
    cont = pd.read_json(CODE_DIR / "continuations.jsonl", lines=True)
    wide = cont.pivot_table(index=["problem_id", "t"], columns="branch", values="label", aggfunc="first")
    forced = cont[cont.branch == "base"].set_index(["problem_id", "t"]).forced
    rows = []
    for (pid, t), r in wide.iterrows():
        tr = traces[pid]
        y_t = int(tr["output_token_ids"][t])
        rows.append({
            "problem_id": pid, "benchmark": tr["benchmark"], "t": int(t), "T": tr["T"], "rel_pos": t / tr["T"],
            "y_t": y_t, "y_t_str": tok.decode([y_t]), "base_token": int(forced.loc[(pid, t)]),
            "base_token_str": tok.decode([int(forced.loc[(pid, t)])]),
            **{f"m_{m}": float(load_m(m, pid)["margin"][t]) for m in MODELS},
            "continuation_label": r.get("base"), "azr_branch_label": r.get("azr"),
            "decisive": (r.get("azr") == "correct") and (r.get("base") == "wrong"),
            "delta_base": tr["delta_base"],
        })
    df = pd.DataFrame(rows)
    df.to_parquet(CODE_DIR / "code_divergence.parquet", index=False)
    print(f"{len(df)} candidates in {df.problem_id.nunique()} problems; decisive {int(df.decisive.sum())} "
          f"in {df[df.decisive].problem_id.nunique()} problems")
    print(df.groupby("benchmark").decisive.agg(["size", "sum"]).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", required=True,
                        choices=["select", "traces", "margins", "continuations", "assemble"])
    parser.add_argument("--tag", default="", help="folder suffix: outputs/stage2/code<tag>")
    parser.add_argument("--models", default="", help="role=model pairs, e.g. base=base3b,azr=/path/to/ckpt")
    args = parser.parse_args()
    global CODE_DIR, MODELS
    CODE_DIR = CODE_DIR.parent / (CODE_DIR.name + args.tag)
    if args.models:
        ROLE_MODEL.update(dict(x.split("=", 1) for x in args.models.split(",")))
        MODELS = [r for r in ("base", "azr", "acecoder") if r in ROLE_MODEL]
    {"select": step_select, "traces": step_traces, "margins": step_margins,
     "continuations": step_continuations, "assemble": step_assemble}[args.step]()


if __name__ == "__main__":
    main()
