#!/usr/bin/env python
"""Step 3e: build divergence_tokens.parquet, compute the statistics and write the report section.

--pilot prints the pilot summary (candidates, outcomes, GPU time, projection) and writes
outputs/stage1/step3_pilot.json; it does not touch the parquet or the report.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from stage1.config import STAGE1_OUTPUT
from stage1.step3 import (
    CANDIDATE_CAP, CONTINUATIONS_DIR, DIVERGENCE_PATH, MARGINS_DIR, RUN_META_PATH, load_margins,
    load_traces, pilot_ids, resolve_model, starts_stop_string, token_type,
)

STATS_DIR = STAGE1_OUTPUT / "step3"
FIGURES = Path("reports") / "figures"
SUMMARY = Path("reports") / "stage1_summary.md"
STANDALONE = Path("reports") / "step3_divergence_tokens.md"
HEADER = "## Step 3: Divergence tokens"
A100_HOUR_LIMIT = 10
ACE_CUTOFF = 0.375


def load_results() -> pd.DataFrame:
    rows = [json.loads(line) for line in (CONTINUATIONS_DIR / "results.jsonl").read_text().splitlines()]
    return pd.DataFrame(rows)


def gpu_seconds() -> tuple[dict, dict]:
    continuation = json.loads((CONTINUATIONS_DIR / "timings.json").read_text())
    margins = {}
    for model in ["azr", "base", "acecoder"]:
        path = MARGINS_DIR / model / "timings.json"
        for pid, seconds in (json.loads(path.read_text()) if path.exists() else {}).items():
            margins[pid] = margins.get(pid, 0.0) + seconds
    return continuation, margins


def pilot_report(traces: list[dict]) -> None:
    results = load_results()
    ids = pilot_ids(traces)
    results = results[results.problem_id.isin(ids)]
    continuation, margins = gpu_seconds()
    per_problem = results.groupby("problem_id").size().reindex(ids, fill_value=0)
    cont_seconds = np.array([continuation[p]["seconds"] for p in ids])
    # Margins for all problems are already computed; the projection covers the continuations.
    total_candidates = sum(
        int(((load_margins("azr", t["problem_id"])["margin"] > 0)
             & (load_margins("base", t["problem_id"])["margin"] < 0)).sum())
        for t in traces
    )
    seconds_per_candidate = cont_seconds.sum() / max(len(results), 1)
    projected_hours = total_candidates * seconds_per_candidate / 3600
    capped_candidates = sum(
        min(CANDIDATE_CAP, int(((load_margins("azr", t["problem_id"])["margin"] > 0)
                                & (load_margins("base", t["problem_id"])["margin"] < 0)).sum()))
        for t in traces
    )
    summary = {
        "pilot_problems": ids,
        "candidates_per_problem": per_problem.describe().round(2).to_dict(),
        "candidates_per_problem_values": per_problem.to_dict(),
        "outcomes": results.continuation_label.value_counts().to_dict(),
        "outcome_shares": results.continuation_label.value_counts(normalize=True).round(4).to_dict(),
        "continuation_gpu_seconds_per_problem_mean": float(cont_seconds.mean()),
        "continuation_gpu_seconds_total": float(cont_seconds.sum()),
        "margins_gpu_seconds_per_problem_mean_3_models": float(np.mean(list(margins.values()))),
        "margins_gpu_seconds_total_all_problems": float(sum(margins.values())),
        "seconds_per_candidate": float(seconds_per_candidate),
        "total_candidates_all_problems": total_candidates,
        "projected_continuation_a100_hours_all": float(projected_hours),
        "projected_continuation_a100_hours_capped": float(
            capped_candidates * seconds_per_candidate / 3600),
        "cap_needed": bool(projected_hours > A100_HOUR_LIMIT),
    }
    (STAGE1_OUTPUT / "step3_pilot.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "candidates_per_problem_values"}, indent=2))


def first_box_index(tokenizer, ids: list[int]) -> int:
    """Smallest k with '\\boxed{' in decode(ids[:k]); len(ids) + 1 if there is none."""
    if "\\boxed{" not in tokenizer.decode(ids):
        return len(ids) + 1
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if "\\boxed{" in tokenizer.decode(ids[:mid]):
            hi = mid
        else:
            lo = mid + 1
    return lo


def build_table(traces: list[dict], tokenizer) -> pd.DataFrame:
    results = load_results()
    by_id = {t["problem_id"]: t for t in traces}
    parts = []
    for pid, group in results.groupby("problem_id"):
        trace = by_id[pid]
        margins = {m: load_margins(m, pid) for m in ["azr", "base", "acecoder"]}
        box = first_box_index(tokenizer, trace["output_token_ids"])
        t = group.t.to_numpy()
        group = group.assign(
            m_azr=margins["azr"]["margin"][t], m_base=margins["base"]["margin"][t],
            m_acecoder=margins["acecoder"]["margin"][t],
            logprob_azr=margins["azr"]["logprob"][t], logprob_base=margins["base"]["logprob"][t],
            acecoder_argmax=margins["acecoder"]["top5_ids"][t, 0],
            segment=np.where(t >= box, "after_box", "before_box"),
            delta_base=trace["delta_base"], delta_ace=trace["delta_ace"],
        )
        parts.append(group)
    table = pd.concat(parts, ignore_index=True)
    decode = lambda i: tokenizer.decode([int(i)])  # noqa: E731
    table["y_t_str"] = table.y_t.map(decode)
    table["base_token_str"] = table.base_token.map(decode)
    table["token_type_azr"] = [token_type(i, s) for i, s in zip(table.y_t, table.y_t_str)]
    table["token_type_base"] = [token_type(i, s) for i, s in zip(table.base_token, table.base_token_str)]
    table["base_stops_early"] = [starts_stop_string(i, s) for i, s in zip(table.base_token, table.base_token_str)]
    table["confirmed"] = table.continuation_label == "wrong"
    table["rel_pos"] = table.t / table["T"]
    table["stop_reason"] = table.stop_reason.map(lambda v: None if v is None or v != v else str(v))
    columns = [
        "problem_id", "benchmark", "t", "T", "rel_pos", "y_t", "y_t_str", "base_token",
        "base_token_str", "m_azr", "m_base", "m_acecoder", "logprob_azr", "logprob_base",
        "acecoder_argmax", "continuation_label", "continuation_answer", "continuation_tokens",
        "finish_reason", "stop_reason", "generated", "harness_trimmed", "confirmed", "segment",
        "token_type_azr", "token_type_base", "base_stops_early", "n_candidates_total", "capped",
        "delta_base", "delta_ace", "continuation_text",
    ]
    return table[columns].sort_values(["benchmark", "problem_id", "t"]).reset_index(drop=True)


def by_benchmark(table: pd.DataFrame, fn) -> pd.DataFrame:
    rows = []
    for name, subset in [("pooled", table)] + list(table.groupby("benchmark")):
        for scope, part in [("all", subset), ("confirmed", subset[subset.confirmed])]:
            rows.append({"benchmark": name, "scope": scope, **fn(part)})
    return pd.DataFrame(rows)


def md(frame: pd.DataFrame, **kwargs) -> str:
    return frame.to_markdown(index=False, floatfmt=".3f", **kwargs)


def sanity(traces: list[dict]) -> tuple[dict, pd.DataFrame]:
    positives = total = 0
    for trace in traces:
        margin = load_margins("azr", trace["problem_id"])["margin"]
        positives += int((margin > 0).sum())
        total += len(margin)
    rows = []
    for trace in sorted(traces, key=lambda t: t["problem_id"])[:3]:
        azr = load_margins("azr", trace["problem_id"])
        rows.append({"problem_id": trace["problem_id"], "T": trace["T"],
                     "argmax_agrees": float((azr["top5_ids"][:, 0] == azr["y"]).mean())})
    base_pos = sum(int((load_margins("base", t["problem_id"])["margin"] > 0).sum()) for t in traces)
    ace_pos = sum(int((load_margins("acecoder", t["problem_id"])["margin"] > 0).sum()) for t in traces)
    return {"positions": total, "frac_m_azr_pos": positives / total,
            "frac_m_base_pos": base_pos / total, "frac_m_ace_pos": ace_pos / total}, pd.DataFrame(rows)


def figures(table: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    benchmarks = sorted(table.benchmark.unique())
    fig, axes = plt.subplots(1, len(benchmarks) + 1, figsize=(4 * (len(benchmarks) + 1), 3.5), sharex=True)
    for ax, name in zip(axes, ["pooled"] + benchmarks):
        subset = table if name == "pooled" else table[table.benchmark == name]
        bins = np.linspace(0, 1, 21)
        ax.hist(subset.rel_pos, bins=bins, alpha=0.5, label="all candidates", density=True)
        ax.hist(subset[subset.confirmed].rel_pos, bins=bins, alpha=0.6, label="confirmed", density=True)
        ax.set_title(name)
        ax.set_xlabel("t / T")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "step3_relative_position.png", dpi=160)
    plt.close(fig)

    confirmed = table[table.confirmed]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, column in zip(axes, ["m_azr", "m_base", "m_acecoder"]):
        ax.hist(table[column], bins=40, alpha=0.5, density=True, label="all candidates")
        ax.hist(confirmed[column], bins=40, alpha=0.6, density=True, label="confirmed")
        ax.axvline(0, color="black", linewidth=1)
        ax.set_xlabel(column)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "step3_margins.png", dpi=160)
    plt.close(fig)

    counts = table.groupby("problem_id").agg(candidates=("t", "size"), confirmed=("confirmed", "sum"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].hist(counts.candidates, bins=30)
    axes[0].set_xlabel("candidates per problem")
    axes[1].hist(counts.confirmed, bins=30)
    axes[1].set_xlabel("confirmed tokens per problem")
    fig.tight_layout()
    fig.savefig(FIGURES / "step3_counts_per_problem.png", dpi=160)
    plt.close(fig)


def examples(table: pd.DataFrame, traces: list[dict], tokenizer, n: int = 10) -> str:
    by_id = {t["problem_id"]: t for t in traces}
    confirmed = table[table.confirmed]
    picked = confirmed.sample(n=min(n, len(confirmed)), random_state=0)
    blocks = []
    for row in picked.itertuples():
        y = by_id[row.problem_id]["output_token_ids"]
        before = tokenizer.decode(y[max(0, row.t - 30):row.t])
        after = tokenizer.decode(y[row.t + 1:row.t + 31])
        blocks.append("\n".join([
            f"**{row.problem_id}** (t={row.t}/{row.T}, m_azr={row.m_azr:.2f}, m_base={row.m_base:.2f}, "
            f"m_ace={row.m_acecoder:.2f}; gold `{by_id[row.problem_id]['gold_answer']}`, "
            f"base continuation answer `{row.continuation_answer}`)",
            "",
            "```text",
            f"…{before}⟦AZR: {row.y_t_str!r} | base: {row.base_token_str!r}⟧{after}…",
            "```",
        ]))
    return "\n\n".join(blocks)


def write_section(path: Path, section: str, standalone: bool) -> None:
    if standalone:
        path.write_text(section.replace(HEADER, "# Stage 1, Step 3: Divergence tokens", 1) + "\n")
        return
    text = path.read_text()
    if HEADER in text:
        start = text.index(HEADER)
        nxt = text.find("\n## ", start + len(HEADER))
        text = text[:start].rstrip() + "\n\n" + section + ("\n" + text[nxt:] if nxt != -1 else "\n")
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    path.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    traces = load_traces()
    if args.pilot:
        pilot_report(traces)
        return

    tokenizer = AutoTokenizer.from_pretrained(resolve_model("base"))
    table = build_table(traces, tokenizer)
    # Problems with zero candidates have no rows; the timing log lists every processed problem.
    done = set(json.loads((CONTINUATIONS_DIR / "timings.json").read_text()))
    if done != {t["problem_id"] for t in traces}:
        raise RuntimeError(f"continuations cover {len(done)} of {len(traces)} problems")
    table.to_parquet(DIVERGENCE_PATH, index=False)
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    figures(table)

    check, agreement = sanity(traces)
    per_problem = table.groupby(["benchmark", "problem_id"]).agg(
        candidates=("t", "size"), confirmed=("confirmed", "sum"))
    missing = pd.DataFrame([{"benchmark": t["benchmark"], "problem_id": t["problem_id"], "candidates": 0,
                             "confirmed": 0} for t in traces if t["problem_id"] not in set(table.problem_id)])
    if len(missing):
        per_problem = pd.concat([per_problem, missing.set_index(["benchmark", "problem_id"])])
    counts = pd.concat([
        per_problem.describe().T.assign(benchmark="pooled"),
        *[g.describe().T.assign(benchmark=b) for b, g in per_problem.groupby("benchmark")],
    ]).reset_index(names="quantity")[["benchmark", "quantity", "count", "mean", "50%", "min", "max"]]
    counts.to_csv(STATS_DIR / "counts_per_problem.csv", index=False)
    problems_with_confirmed = int((per_problem.confirmed > 0).sum())

    outcomes = (table.groupby("benchmark").continuation_label.value_counts().unstack(fill_value=0))
    outcomes.loc["pooled"] = outcomes.sum()
    outcomes["n"] = outcomes.sum(axis=1)
    outcomes = outcomes.reset_index()
    outcomes.to_csv(STATS_DIR / "continuation_outcomes.csv", index=False)

    segment = by_benchmark(table, lambda p: {
        "n": len(p), "before_box": float((p.segment == "before_box").mean()) if len(p) else np.nan,
        "mean_rel_pos": float(p.rel_pos.mean()) if len(p) else np.nan,
    })
    segment.to_csv(STATS_DIR / "segment.csv", index=False)

    types = sorted(set(table.token_type_azr) | set(table.token_type_base))
    type_rows = []
    for scope, part in [("all", table), ("confirmed", table[table.confirmed])]:
        for side in ["azr", "base"]:
            shares = part[f"token_type_{side}"].value_counts(normalize=True)
            type_rows.append({"scope": scope, "side": side, "n": len(part),
                              **{t: float(shares.get(t, 0.0)) for t in types}})
    token_types = pd.DataFrame(type_rows)
    token_types.to_csv(STATS_DIR / "token_types.csv", index=False)
    type_by_bench = by_benchmark(table, lambda p: {
        "n": len(p), **{f"azr_{t}": float((p.token_type_azr == t).mean()) if len(p) else np.nan
                        for t in types}})
    type_by_bench.to_csv(STATS_DIR / "token_types_azr_by_benchmark.csv", index=False)

    def top(part: pd.DataFrame, columns, k: int = 30) -> pd.DataFrame:
        counter = Counter(map(tuple, part[columns].to_numpy()))
        return pd.DataFrame([(*key, n) for key, n in counter.most_common(k)], columns=columns + ["count"])

    confirmed = table[table.confirmed]
    top_pairs = top(confirmed, ["y_t_str", "base_token_str"]).rename(
        columns={"y_t_str": "AZR token", "base_token_str": "base token"})
    top_azr = top(confirmed, ["y_t_str"]).rename(columns={"y_t_str": "AZR token"})
    top_base = top(confirmed, ["base_token_str"]).rename(columns={"base_token_str": "base token"})
    top_pairs_all = top(table, ["y_t_str", "base_token_str"]).rename(
        columns={"y_t_str": "AZR token", "base_token_str": "base token"})
    for name, frame in [("top_pairs_confirmed", top_pairs), ("top_azr_confirmed", top_azr),
                        ("top_base_confirmed", top_base), ("top_pairs_all", top_pairs_all)]:
        frame.to_csv(STATS_DIR / f"{name}.csv", index=False)
    for frame in [top_pairs, top_azr, top_base, top_pairs_all]:
        for column in frame.columns[:-1]:
            frame[column] = frame[column].map(
                lambda s: "`" + s.replace("\n", "\\n").replace("|", "\\|") + "`")

    early = by_benchmark(table, lambda p: {
        "n": len(p),
        "base_eot_or_stop_token": float(p.base_token.isin([151643, 151645]).mean()) if len(p) else np.nan,
        "base_starts_stop_string": float(p.base_stops_early.mean()) if len(p) else np.nan,
    })
    early.to_csv(STATS_DIR / "early_stopping.csv", index=False)

    margins = by_benchmark(table, lambda p: {
        "n": len(p),
        **{f"{c}_{q}": float(p[c].quantile(v)) if len(p) else np.nan
           for c in ["m_azr", "m_base"] for q, v in [("p10", 0.1), ("median", 0.5), ("p90", 0.9)]},
    })
    margins.to_csv(STATS_DIR / "margins.csv", index=False)

    ace_rows = []
    for name, subset in [("pooled", confirmed)] + list(confirmed.groupby("benchmark")):
        for split, part in [("all", subset), (f"delta_ace >= {ACE_CUTOFF}", subset[subset.delta_ace >= ACE_CUTOFF]),
                            (f"delta_ace < {ACE_CUTOFF}", subset[subset.delta_ace < ACE_CUTOFF])]:
            ace_rows.append({"benchmark": name, "problems": split, "n_confirmed": len(part),
                             "frac_m_ace_pos": float((part.m_acecoder > 0).mean()) if len(part) else np.nan,
                             "frac_ace_argmax_is_azr": float((part.acecoder_argmax == part.y_t).mean()) if len(part) else np.nan})
    acecoder = pd.DataFrame(ace_rows)
    acecoder.to_csv(STATS_DIR / "acecoder_side.csv", index=False)
    ace_all = float((table.m_acecoder > 0).mean())

    meta = json.loads(RUN_META_PATH.read_text()) if RUN_META_PATH.exists() else {}
    pilot = json.loads((STAGE1_OUTPUT / "step3_pilot.json").read_text())
    capped = bool(table.capped.any())
    traces_trimmed = sum(1 for t in traces if t["tokens_trimmed"])
    continuation_timings, margin_timings = gpu_seconds()
    full_hours = (sum(v["seconds"] for v in continuation_timings.values())
                  + sum(margin_timings.values())) / 3600

    lines = [
        HEADER,
        "",
        f"Spec: `step3_divergence_tokens_spec.md`. Inputs: the {len(traces)} problems in "
        "`outputs/stage1/selected_problems_qwenboxed.jsonl` (Δ_base ≥ 0.375, clean pool) and the "
        "qwen-boxed samples. `reverse_problems.jsonl` is not used.",
        "",
        "### Key numbers",
        "",
        f"- **Candidates** (m_azr > 0 > m_base): **{len(table):,}** over {len(traces)} problems "
        f"(median {per_problem.candidates.median():.0f} per problem)"
        + (f"; capped at {CANDIDATE_CAP} per problem." if capped else "; no cap applied."),
        f"- **Confirmed divergence tokens** (base continuation ends `wrong`): **{int(table.confirmed.sum()):,}** "
        f"({table.confirmed.mean():.1%} of candidates), in {problems_with_confirmed} of {len(traces)} problems.",
        f"- **Continuation outcomes** (pooled): " + ", ".join(
            f"{label} {int(outcomes.loc[outcomes.benchmark == 'pooled', label].iloc[0]):,}"
            for label in ["correct", "wrong", "truncated", "no_answer"] if label in outcomes.columns) + ".",
        f"- **AceCoder sides with AZR** (m_acecoder > 0) at "
        f"{float(acecoder.loc[(acecoder.benchmark == 'pooled') & (acecoder.problems == 'all'), 'frac_m_ace_pos'].iloc[0]):.1%} "
        f"of confirmed tokens ({ace_all:.1%} of all candidates).",
        f"- **Base prefers to stop** (end-of-text or a stop-string start) at "
        f"{float(early.loc[(early.benchmark == 'pooled') & (early.scope == 'confirmed'), 'base_starts_stop_string'].iloc[0]):.1%} "
        f"of confirmed tokens and "
        f"{float(early.loc[(early.benchmark == 'pooled') & (early.scope == 'all'), 'base_starts_stop_string'].iloc[0]):.1%} "
        "of all candidates.",
        "",
        "### Setup and sanity checks",
        "",
        f"- **Traces (3a):** AZR's lowest-index correct sample per problem. {traces_trimmed} of {len(traces)} "
        "ended on a stop string (`assistant`) and had one trailing stop-string token removed; "
        f"the rest end on `<|endoftext|>`, which is kept. Mean trace length {np.mean([t['T'] for t in traces]):.0f} tokens.",
        "- **Teacher forcing (3b):** HF transformers, bf16 weights, batch size 1, sdpa attention; "
        "final hidden states go through `lm_head` in fp32 in chunks of 1,024 positions. "
        "Per-position margin, log-prob and top-5 ids/logits are in `outputs/stage1/margins/<model>/`.",
        f"- **Fraction of positions with m > 0** over all {check['positions']:,} trace positions: "
        f"AZR {check['frac_m_azr_pos']:.3f}, base {check['frac_m_base_pos']:.3f}, AceCoder {check['frac_m_ace_pos']:.3f}.",
        "- **AZR argmax agrees with its own trace** on 3 problems:",
        "",
        md(agreement),
        "",
        "- **Continuations (3d):** base, vLLM greedy, prefix caching, stop ids `[151645, 151643]` plus the "
        "harness stop strings, total output (forced prefix + continuation) capped at 8,192 tokens, graded "
        "with the harness. When the base's preferred token is itself a stop token or contains a stop "
        "string, the base would have stopped there, so nothing is generated and the prefix is graded as is.",
        "",
        "### Pilot and cost",
        "",
        f"- Pilot: {len(pilot['pilot_problems'])} problems (seed 0), "
        f"{sum(pilot['outcomes'].values()):,} candidates, outcomes "
        + ", ".join(f"{k} {v}" for k, v in pilot["outcomes"].items()) + ".",
        f"- Continuation GPU time: {pilot['continuation_gpu_seconds_per_problem_mean']:.1f} s per problem, "
        f"{pilot['seconds_per_candidate']:.2f} s per candidate. Teacher forcing (3 models, all "
        f"{len(traces)} problems): {pilot['margins_gpu_seconds_total_all_problems'] / 60:.1f} min.",
        f"- Projected for all problems: {pilot['projected_continuation_a100_hours_all']:.2f} A100-hours "
        f"→ {'cap applied' if capped else 'no cap needed'} (limit {A100_HOUR_LIMIT} h).",
        f"- Actual total (margins + continuations): {full_hours:.2f} A100-hours.",
        "",
        "### Counts per problem",
        "",
        md(counts),
        "",
        "### Continuation outcomes",
        "",
        md(outcomes),
        "",
        "### Position",
        "",
        "`before_box`: share of tokens before the first `\\boxed{` in the trace.",
        "",
        md(segment),
        "",
        "![relative position](figures/step3_relative_position.png)",
        "",
        "### Token types",
        "",
        "Rules on the decoded token: number, operator/math (incl. LaTeX commands), format "
        "(`\\boxed`, `$`, `\\[`, newline, chat tokens, and markdown `**`/`#`), end of text, word, "
        "punctuation/whitespace. Any token containing a backslash that is not a format token counts as "
        "operator/math.",
        "",
        md(token_types),
        "",
        "AZR token type by benchmark:",
        "",
        md(type_by_bench),
        "",
        "### Most frequent tokens at confirmed positions",
        "",
        "Top 30 (AZR token → base-preferred token) pairs:",
        "",
        md(top_pairs),
        "",
        "Top 30 AZR tokens:",
        "",
        md(top_azr),
        "",
        "Top 30 base-preferred tokens:",
        "",
        md(top_base),
        "",
        "Top 30 pairs over all candidates (for comparison):",
        "",
        md(top_pairs_all),
        "",
        "### Early stopping",
        "",
        "`base_eot_or_stop_token`: the base prefers `<|endoftext|>` or `<|im_end|>`. "
        "`base_starts_stop_string`: that, or a token that begins one of the harness stop strings.",
        "",
        md(early),
        "",
        "### Margins",
        "",
        md(margins),
        "",
        "![margins](figures/step3_margins.png)",
        "",
        "### AceCoder at confirmed tokens",
        "",
        "`frac_m_ace_pos`: AceCoder's margin for AZR's token is positive (AceCoder sides with AZR). "
        "`frac_ace_argmax_is_azr` is the same quantity computed from the argmax.",
        "",
        md(acecoder),
        "",
        "### Examples (10 random confirmed tokens)",
        "",
        "⟦…⟧ marks the position: AZR's token vs. the base's preferred token; ±30 tokens of AZR's trace around it.",
        "",
        examples(table, traces, tokenizer),
        "",
        "### Deviations from the spec",
        "",
        "- The selected-problems file is `selected_problems_qwenboxed.jsonl` (the spec names "
        "`selected_problems.jsonl`); it is the Δ_base ≥ 0.375 clean-pool selection from the qwen-boxed samples.",
        "- `lm_head` is applied in fp32 to bf16 hidden states, so margins are not quantized to bf16 "
        "(bf16 logits would produce many exact ties).",
        "- Token types: markdown `**`/`#` tokens are counted as format tokens (the spec's list does not "
        "mention them).",
        "- Forced tokens that are a stop token or contain a stop string are graded without generation "
        "(see above). A stop string spanning the forced prefix and the generated text is not detected by "
        "vLLM, which only checks generated text; the harness cut at grading still applies.",
        "",
        "### Interpretation caveat",
        "",
        "`confirmed` uses one greedy base continuation per candidate and has no matched control: the spec "
        "does not continue the base from `y_<t + y_t` (AZR's own token). With base p̂ around 0.3 on these "
        "problems, some greedy continuations would end `wrong` even from AZR's token, so not every "
        "confirmed token is causal. That control costs about as much as this run (~0.5 A100-hours) "
        "and would be the natural first step before patching.",
        "",
        "Outputs: `outputs/stage1/divergence_tokens.parquet`, `outputs/stage1/margins/`, "
        "`outputs/stage1/step3/*.csv`, `outputs/stage1/step3_run_meta.json`, `outputs/stage1/step3_pilot.json`. "
        "Figures: `reports/figures/step3_*.png`.",
        "",
        "**STOP:** patching is the next stage and needs separate instructions.",
    ]
    section = "\n".join(lines)
    write_section(SUMMARY, section, standalone=False)
    write_section(STANDALONE, section, standalone=True)
    meta.setdefault("analysis", {})["candidate_cap_applied"] = capped
    RUN_META_PATH.write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(section[:3000])


if __name__ == "__main__":
    main()
