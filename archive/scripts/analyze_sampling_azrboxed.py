#!/usr/bin/env python
"""Compute p-hat, divergence distributions, and Stage 1 discovery report."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from stage1.config import STAGE1_OUTPUT
from extract_v2 import load_graded

CUTOFFS = [0.25, 0.375, 0.5, 0.625, 0.75]


def load_models() -> list[str]:
    status_path = STAGE1_OUTPUT / "repro_status.json"
    if status_path.exists() and json.loads(status_path.read_text()).get("acecoder_fallback_required"):
        return ["base", "azr"]
    return ["base", "azr", "acecoder"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grades", choices=["v1", "v2"], default="v1")
    parser.add_argument(
        "--samples_dir", default="samples",
        help="e.g. samples_qwenboxed; outputs then get the suffix _qwenboxed",
    )
    args = parser.parse_args()
    if args.samples_dir != "samples" and args.grades != "v1":
        parser.error("--grades v2 applies only to the original azr_boxed samples")
    suffix = "" if args.grades == "v1" else "_v2"
    if args.samples_dir != "samples":
        suffix = "_" + args.samples_dir.removeprefix("samples_")
    models = load_models()
    discovery = {
        json.loads(line)["problem_id"]
        for line in (STAGE1_OUTPUT / "splits" / "discovery.jsonl").read_text().splitlines()
    }
    frames = []
    for model in models:
        path = STAGE1_OUTPUT / args.samples_dir / model / "results.jsonl"
        frame = load_graded(path, args.grades)
        if not set(frame.problem_id).issubset(discovery):
            raise RuntimeError(f"{model} results contain non-discovery problem IDs")
        counts = frame.groupby("problem_id").size()
        if len(counts) != 1383 or not (counts == 16).all():
            raise RuntimeError(f"{model}: expected 16 samples for each of 1383 problems")
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)

    keys = ["problem_id", "benchmark", "model"]
    grouped = data.groupby(keys, as_index=False).agg(
        phat=("correct", "mean"), correct=("failure_label", lambda x: (x == "correct").sum()),
        wrong=("failure_label", lambda x: (x == "wrong").sum()),
        no_answer=("failure_label", lambda x: (x == "no_answer").sum()),
        truncated=("failure_label", lambda x: (x == "truncated").sum()),
        mean_output_tokens=("num_output_tokens", "mean"),
    )
    wide = grouped.pivot(
        index=["problem_id", "benchmark"], columns="model",
        values=["phat", "correct", "wrong", "no_answer", "truncated"],
    )
    wide.columns = [f"{metric}_{model}" for metric, model in wide.columns]
    phat = wide.reset_index()
    phat["delta_base"] = phat["phat_azr"] - phat["phat_base"]
    phat["delta_ace"] = phat["phat_azr"] - phat["phat_acecoder"]
    base_failures = 16 - phat["correct_base"]
    phat["base_format_failure_share"] = (
        (phat["no_answer_base"] + phat["truncated_base"])
        / base_failures.where(base_failures != 0)
    )
    phat["clean"] = phat.base_format_failure_share.isna() | (
        phat.base_format_failure_share <= 0.5
    )
    phat.to_csv(STAGE1_OUTPUT / f"phat{suffix}.csv", index=False)

    performance = data.groupby(["benchmark", "model"], as_index=False).agg(
        sampled_accuracy=("correct", "mean"), mean_output_tokens=("num_output_tokens", "mean"),
        correct_share=("failure_label", lambda x: (x == "correct").mean()),
        wrong_share=("failure_label", lambda x: (x == "wrong").mean()),
        no_answer_share=("failure_label", lambda x: (x == "no_answer").mean()),
        truncation_share=("failure_label", lambda x: (x == "truncated").mean()),
    )
    performance.to_csv(STAGE1_OUTPUT / f"sampling_performance{suffix}.csv", index=False)

    figures = Path("reports") / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    benchmarks = sorted(phat.benchmark.unique())
    deltas = [("delta_base", "AZR − base"), ("delta_ace", "AZR − AceCoder")]
    pools = {"all": phat, "clean": phat[phat.clean]}
    for pool_name, pool in pools.items():
        for column, label in deltas:
            fig, axes = plt.subplots(
                1, len(benchmarks), figsize=(5 * len(benchmarks), 4), sharey=True
            )
            for ax, benchmark in zip(axes, benchmarks):
                sns.histplot(pool.loc[pool.benchmark == benchmark, column], bins=17, ax=ax)
                ax.axvline(0, color="black", linewidth=1)
                ax.set_title(benchmark)
                ax.set_xlabel(label)
            fig.tight_layout()
            fig.savefig(figures / f"{pool_name}_{column}_histograms{suffix}.png", dpi=180)
            plt.close(fig)

    fig, axes = plt.subplots(1, len(benchmarks), figsize=(5 * len(benchmarks), 4), sharex=True, sharey=True)
    for ax, benchmark in zip(axes, benchmarks):
        subset = phat[phat.benchmark == benchmark]
        ax.scatter(subset.phat_base, subset.phat_azr, s=9, alpha=0.5)
        ax.plot([0, 1], [0, 1], color="black", linewidth=1)
        ax.set_title(benchmark)
        ax.set_xlabel("p-hat base")
        ax.set_ylabel("p-hat AZR")
    fig.tight_layout()
    fig.savefig(figures / f"phat_base_vs_azr{suffix}.png", dpi=180)
    plt.close(fig)

    threshold_rows = []
    for pool_name, pool in pools.items():
        for column, label in deltas:
            for benchmark in benchmarks + ["pooled"]:
                subset = pool if benchmark == "pooled" else pool[pool.benchmark == benchmark]
                for cutoff in CUTOFFS:
                    threshold_rows.append({
                        "pool": pool_name, "comparison": label, "benchmark": benchmark,
                        "cutoff": cutoff, "count": int((subset[column] >= cutoff).sum()),
                        "n": len(subset),
                    })
    thresholds = pd.DataFrame(threshold_rows)
    thresholds.to_csv(STAGE1_OUTPUT / f"delta_threshold_counts{suffix}.csv", index=False)
    removed = (
        phat.assign(removed=~phat.clean).groupby("benchmark", as_index=False)
        .agg(total=("problem_id", "size"), removed=("removed", "sum"))
    )
    removed = pd.concat([
        removed,
        pd.DataFrame([{
            "benchmark": "pooled", "total": len(phat), "removed": int((~phat.clean).sum())
        }]),
    ], ignore_index=True)
    removed.to_csv(STAGE1_OUTPUT / f"clean_filter_counts{suffix}.csv", index=False)
    trunc_flags = performance[performance.truncation_share > 0.10][
        ["benchmark", "model", "truncation_share"]
    ]
    if suffix:
        # The summary's discovery section is hand-edited; suffixed tables go in via
        # regrade_report.py (v2) or report_qwenboxed.py (qwen-boxed).
        trunc_flags.to_csv(STAGE1_OUTPUT / f"truncation_flags{suffix}.csv", index=False)
        print(performance.to_string(index=False))
        print(removed.to_string(index=False))
        print("truncation >10%:", trunc_flags.to_string(index=False) if len(trunc_flags) else "none")
        return

    reports = Path("reports")
    repro = (reports / "stage1_summary.md").read_text() if (reports / "stage1_summary.md").exists() else ""
    report = [
        repro.rstrip(),
        "",
        "# Discovery-split sampling",
        "",
        "## Accuracy and generation diagnostics",
        "",
        performance.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Counts above candidate divergence cutoffs",
        "",
        thresholds.to_markdown(index=False),
        "",
        "## Clean-filter removals",
        "",
        removed.to_markdown(index=False),
        "",
        "## 8K truncation flags (>10%)",
        "",
        trunc_flags.to_markdown(index=False) if len(trunc_flags) else "None.",
        "",
        "Figures:",
        "- `reports/figures/{all,clean}_delta_base_histograms.png`",
        "- `reports/figures/phat_base_vs_azr.png`",
        "- `reports/figures/{all,clean}_delta_ace_histograms.png`",
    ]
    report += [
        "",
        "**STOP:** choose the discovery cutoff and pool (`all` or `clean`) before "
        "running `scripts/select_discovery.py`.",
    ]
    (reports / "stage1_summary.md").write_text("\n".join(report) + "\n")
    print(performance.to_string(index=False))
    print(thresholds.to_string(index=False))


if __name__ == "__main__":
    main()
