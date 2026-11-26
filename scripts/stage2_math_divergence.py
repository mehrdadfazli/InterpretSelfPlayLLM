#!/usr/bin/env python
"""Stage 1 divergence tokens for another base/AZR pair (e.g. the 3B pair), Stage 1 definitions.

Inputs: discovery samples from scripts/run_stage1_generation.py --mode sample --model <name>
(outputs/stage1/samples_qwenboxed/<name>/results.jsonl). Steps:

  select        p_hat per problem; keep Delta(AZR - base) >= 0.375 in the clean pool (drop problems
                where > 50% of the base's failures are no_answer / truncated), as Stage 1
  traces        AZR's lowest-index correct sample, trailing stop-string tokens trimmed (step3_traces.py)
  margins       teacher-force base and AZR, per-position fp32 margin and argmax
  continuations candidates m_azr > 0 > m_base; the base continues greedily from its argmax (base
                branch) and from AZR's token (AZR branch), total output capped at 8,192, harness-graded
  assemble      divergence.parquet with decisive = AZR branch correct and base branch wrong

Outputs in outputs/stage2/<tag>/ (default tag: math3b). The parquet and traces plug into
stage2_patch.py via --div / --traces.

    python scripts/stage2_math_divergence.py --base base3b --azr azr3b --step select
"""

import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from stage1.config import SAMPLING, STAGE1_OUTPUT, VLLM
from stage1.harness import STOP_TOKEN_IDS, STOP_WORDS, harness_grade
from stage1.step3 import TOTAL_OUTPUT_CAP, file_key, resolve_model, stops_generation

DELTA_MIN = 0.375


def samples_path(model: str):
    return STAGE1_OUTPUT / "samples_qwenboxed" / model / "results.jsonl"


def iter_rows(model: str):
    with samples_path(model).open() as h:
        for line in h:
            if line.strip():
                yield json.loads(line)


def step_select(a, out) -> None:
    stats = {}
    for role, m in (("base", a.base), ("azr", a.azr)):
        acc, fails = defaultdict(list), defaultdict(list)
        for r in iter_rows(m):
            acc[r["problem_id"]].append(r["correct"])
            if not r["correct"]:
                fails[r["problem_id"]].append(r["failure_label"])
        stats[role] = (acc, fails)
    rows = []
    for pid, v in stats["azr"][0].items():
        base_acc = stats["base"][0].get(pid)
        if not base_acc:
            continue
        bf = stats["base"][1].get(pid, [])
        fmt = (sum(x in ("no_answer", "truncated") for x in bf) / len(bf)) if bf else 0.0
        rows.append({"problem_id": pid, "benchmark": pid.split("/")[0], "phat_base": float(np.mean(base_acc)),
                     "phat_azr": float(np.mean(v)), "base_format_fail_share": fmt})
    df = pd.DataFrame(rows)
    df["delta_base"] = df.phat_azr - df.phat_base
    df["clean"] = df.base_format_fail_share <= 0.5
    df.to_csv(out / "phat.csv", index=False)
    print(df.groupby("benchmark")[["phat_base", "phat_azr"]].mean().round(3).to_string())
    sel = df[(df.delta_base >= DELTA_MIN) & df.clean]
    sel.to_json(out / "selected.jsonl", orient="records", lines=True)
    print(f"selected {len(sel)} problems:", sel.benchmark.value_counts().to_dict())


def step_traces(a, out) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(resolve_model(a.azr))
    sel = pd.read_json(out / "selected.jsonl", lines=True).set_index("problem_id")
    best = {}
    for r in iter_rows(a.azr):
        if r["problem_id"] in sel.index and r["correct"]:
            if r["problem_id"] not in best or r["sample_idx"] < best[r["problem_id"]]["sample_idx"]:
                best[r["problem_id"]] = r
    with (out / "traces.jsonl").open("w") as h:
        for pid in sorted(best):
            r = best[pid]
            ids = list(r["output_token_ids"])
            ending = [ids.pop()] if ids and ids[-1] in STOP_TOKEN_IDS else []
            keep = len(ids)
            while keep and not r["text"].startswith(tok.decode(ids[:keep])):
                keep -= 1
            o = ids[:keep] + ending
            h.write(json.dumps({"problem_id": pid, "benchmark": r["benchmark"], "gold_answer": r["gold_answer"],
                                "sample_idx": r["sample_idx"], "prompt_token_ids": r["prompt_token_ids"],
                                "output_token_ids": o, "T": len(o), "tokens_trimmed": len(ids) - keep,
                                "text": r["text"], **{k: float(sel.loc[pid, k]) for k in ("phat_base", "phat_azr", "delta_base")}}) + "\n")
    print(f"{len(best)} traces")


def load_traces(out) -> list[dict]:
    return [json.loads(x) for x in (out / "traces.jsonl").read_text().splitlines() if x.strip()]


def step_margins(a, out) -> None:
    import torch
    from transformers import AutoModelForCausalLM
    traces = load_traces(out)
    for role, m in (("base", a.base), ("azr", a.azr)):
        d = out / "margins" / role
        d.mkdir(parents=True, exist_ok=True)
        pending = [t for t in traces if not (d / f"{file_key(t['problem_id'])}.npz").exists()]
        if not pending:
            continue
        model = AutoModelForCausalLM.from_pretrained(resolve_model(m), torch_dtype=torch.bfloat16, device_map="cuda",
                                                     attn_implementation="sdpa").eval()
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
                np.savez(d / f"{file_key(t['problem_id'])}.npz", margin=torch.cat(margins).cpu().numpy().astype(np.float32),
                         top1=torch.cat(top1).cpu().numpy().astype(np.int64))
        del model
        torch.cuda.empty_cache()
        print(f"margins {role}: {len(pending)} traces", flush=True)


def load_m(out, role, pid) -> dict:
    with np.load(out / "margins" / role / f"{file_key(pid)}.npz") as d:
        return {k: d[k] for k in d.files}


def step_continuations(a, out) -> None:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    traces = load_traces(out)
    path = out / "continuations.jsonl"
    done = {json.loads(x)["problem_id"] for x in path.read_text().splitlines() if x.strip()} if path.exists() else set()
    pending = [t for t in traces if t["problem_id"] not in done]
    if not pending:
        return
    c = SAMPLING["continuation"]
    kw = dict(n=1, temperature=c["temperature"], top_p=c["top_p"], top_k=c["top_k"], seed=c["seed"],
              repetition_penalty=c["repetition_penalty"], stop=list(STOP_WORDS), stop_token_ids=list(STOP_TOKEN_IDS))
    llm = LLM(model=resolve_model(a.base), dtype=VLLM["dtype"], max_model_len=VLLM["max_model_len_continuation"],
              gpu_memory_utilization=VLLM["gpu_memory_utilization"], generation_config=None,
              enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    with path.open("a", buffering=1) as h:
        for t in pending:
            pid = t["problem_id"]
            mz, mb = load_m(out, "azr", pid), load_m(out, "base", pid)
            pos = np.flatnonzero((mz["margin"] > 0) & (mb["margin"] < 0)).tolist()
            y = t["output_token_ids"]
            jobs, reqs, params = [], [], []
            for pt in pos:
                for branch, forced in (("base", int(mb["top1"][pt])), ("azr", int(y[pt]))):
                    prefix = y[:pt] + [forced]
                    j = {"t": pt, "branch": branch, "forced": forced, "prefix_text": tok.decode(prefix, skip_special_tokens=True)}
                    if stops_generation(forced, tok.decode([forced])) is not None or TOTAL_OUTPUT_CAP - len(prefix) < 1:
                        j["text"], j["finish"] = "", "stop"
                    else:
                        j["slot"] = len(reqs)
                        reqs.append(TokensPrompt(prompt_token_ids=t["prompt_token_ids"] + prefix))
                        params.append(SamplingParams(max_tokens=TOTAL_OUTPUT_CAP - len(prefix), **kw))
                    jobs.append(j)
            outs = llm.generate(reqs, params, use_tqdm=False) if reqs else []
            for j in jobs:
                if "slot" in j:
                    o = outs[j["slot"]].outputs[0]
                    j["text"], j["finish"] = o.text, o.finish_reason
                g = harness_grade(j["prefix_text"] + j["text"], t["gold_answer"], t["benchmark"], j["finish"])
                h.write(json.dumps({"problem_id": pid, "t": j["t"], "branch": j["branch"], "forced": j["forced"],
                                    "label": g["failure_label"], "answer": g["extracted_answer"], "finish": j["finish"]}) + "\n")
            print(f"{pid}: {len(pos)} candidates", flush=True)


def step_assemble(a, out) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(resolve_model(a.azr))
    traces = {t["problem_id"]: t for t in load_traces(out)}
    cont = pd.read_json(out / "continuations.jsonl", lines=True)
    wide = cont.pivot_table(index=["problem_id", "t"], columns="branch", values="label", aggfunc="first")
    forced = cont[cont.branch == "base"].set_index(["problem_id", "t"]).forced
    rows = []
    for (pid, t), r in wide.iterrows():
        tr = traces[pid]
        y_t, b_t = int(tr["output_token_ids"][t]), int(forced.loc[(pid, t)])
        rows.append({"problem_id": pid, "benchmark": tr["benchmark"], "t": int(t), "T": tr["T"], "rel_pos": t / tr["T"],
                     "y_t": y_t, "y_t_str": tok.decode([y_t]), "base_token": b_t, "base_token_str": tok.decode([b_t]),
                     "m_azr": float(load_m(out, "azr", pid)["margin"][t]), "m_base": float(load_m(out, "base", pid)["margin"][t]),
                     "continuation_label": r.get("base"), "azr_branch_label": r.get("azr"),
                     "decisive": (r.get("azr") == "correct") and (r.get("base") == "wrong"),
                     "delta_base": tr["delta_base"]})
    df = pd.DataFrame(rows)
    df.to_parquet(out / "divergence.parquet", index=False)
    print(f"{len(df)} candidates in {df.problem_id.nunique()} problems; decisive {int(df.decisive.sum())} in "
          f"{df[df.decisive].problem_id.nunique()} problems; reverse {int(((df.azr_branch_label == 'wrong') & (df.continuation_label == 'correct')).sum())}")
    print(df.groupby("benchmark").decisive.agg(["size", "sum"]).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="base3b")
    parser.add_argument("--azr", default="azr3b")
    parser.add_argument("--tag", default="math3b")
    parser.add_argument("--step", required=True, choices=["select", "traces", "margins", "continuations", "assemble"])
    a = parser.parse_args()
    out = STAGE1_OUTPUT.parent / "stage2" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    {"select": step_select, "traces": step_traces, "margins": step_margins,
     "continuations": step_continuations, "assemble": step_assemble}[a.step](a, out)


if __name__ == "__main__":
    main()
