#!/usr/bin/env python
"""Step 3f: merge the AZR-branch matched control into divergence_tokens.parquet and report.

For every Step 3 candidate, the base also continued greedily from prompt + y_<t + y_t (AZR's own
token; scripts/step3_continuations.py --branch azr). A token is *decisive* when that AZR branch ends
correct and the base branch (3d) ends wrong. Adds azr_branch_* and decisive columns to the parquet,
writes tables to outputs/stage1/step3/step3f_*.csv and figures to reports/figures/step3f_*.png, and
writes a "## Step 3f: Matched control" section into the Step 3 report and stage1_summary.md.
"""

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stage1.step3 import CONTINUATIONS_AZR_DIR, DIVERGENCE_PATH, load_traces

STATS_DIR = DIVERGENCE_PATH.parent / "step3"
FIGURES = Path("reports") / "figures"
SUMMARY = Path("reports") / "stage1_summary.md"
STANDALONE = Path("reports") / "step3_divergence_tokens.md"
HEADER = "## Step 3f: Matched control"
LABELS = ["correct", "wrong", "truncated", "no_answer"]
ACE_CUTOFF = 0.375
A100_HOUR_LIMIT = 2


def tick(s: str) -> str:
    return "`" + s.replace("\n", "\\n").replace("|", "\\|") + "`"


def md(frame: pd.DataFrame, **kwargs) -> str:
    return frame.to_markdown(index=False, **{"floatfmt": ".3f", **kwargs})


def merge() -> pd.DataFrame:
    table = pd.read_parquet(DIVERGENCE_PATH)
    table = table.drop(columns=[c for c in table.columns if c.startswith("azr_branch_") or c == "decisive"])
    rows = [json.loads(line) for line in (CONTINUATIONS_AZR_DIR / "results.jsonl").read_text().splitlines()]
    azr = pd.DataFrame(rows)
    azr = azr.rename(columns={
        "continuation_label": "azr_branch_label", "continuation_answer": "azr_branch_answer",
        "continuation_tokens": "azr_branch_tokens", "stop_reason": "azr_branch_stop_reason",
        "finish_reason": "azr_branch_finish_reason", "generated": "azr_branch_generated",
        "continuation_text": "azr_branch_text", "base_token": "azr_branch_forced"})
    azr["azr_branch_stop_reason"] = azr.azr_branch_stop_reason.map(
        lambda v: None if v is None or v != v else str(v))
    keep = ["problem_id", "t", "azr_branch_forced", "azr_branch_label", "azr_branch_answer",
            "azr_branch_tokens", "azr_branch_stop_reason", "azr_branch_finish_reason",
            "azr_branch_generated", "azr_branch_text"]
    merged = table.merge(azr[keep], on=["problem_id", "t"], how="left", validate="one_to_one")
    if merged.azr_branch_label.isna().any() or len(merged) != len(table) or len(azr) != len(table):
        raise RuntimeError(f"AZR branch covers {merged.azr_branch_label.notna().sum()} of {len(table)} candidates")
    if not (merged.azr_branch_forced == merged.y_t).all():
        raise RuntimeError("AZR branch forced token differs from y_t")
    merged = merged.drop(columns="azr_branch_forced")
    merged["decisive"] = (merged.azr_branch_label == "correct") & (merged.continuation_label == "wrong")
    return merged


def crosstab(part: pd.DataFrame) -> pd.DataFrame:
    tab = pd.crosstab(part.azr_branch_label, part.continuation_label).reindex(
        index=LABELS, columns=LABELS, fill_value=0)
    tab.index.name, tab.columns.name = "AZR branch", "base branch"
    return tab


def profile(part: pd.DataFrame, types: list[str]) -> dict:
    """The 3e statistics for one subset (all candidates / confirmed / decisive)."""
    out = {
        "n": len(part), "problems": part.problem_id.nunique(),
        "mean rel. position t/T": part.rel_pos.mean(), "median rel. position": part.rel_pos.median(),
        "before first \\boxed{": (part.segment == "before_box").mean(),
        "median m_azr": part.m_azr.median(), "median m_base": part.m_base.median(),
        "median m_acecoder": part.m_acecoder.median(),
        "AceCoder m > 0": (part.m_acecoder > 0).mean(),
        "AceCoder argmax = AZR token": (part.acecoder_argmax == part.y_t).mean(),
        f"AceCoder m > 0 (Δ_ace ≥ {ACE_CUTOFF})": (part[part.delta_ace >= ACE_CUTOFF].m_acecoder > 0).mean(),
        f"AceCoder m > 0 (Δ_ace < {ACE_CUTOFF})": (part[part.delta_ace < ACE_CUTOFF].m_acecoder > 0).mean(),
        "base prefers stop": part.base_stops_early.mean(),
    }
    for side in ["azr", "base"]:
        shares = part[f"token_type_{side}"].value_counts(normalize=True)
        out.update({f"{side} type: {t}": float(shares.get(t, 0.0)) for t in types})
    return out


def top_pairs(part: pd.DataFrame, k: int) -> pd.DataFrame:
    counter = Counter(zip(part.y_t_str, part.base_token_str))
    return pd.DataFrame([(a, b, n) for (a, b), n in counter.most_common(k)],
                        columns=["AZR token", "base token", "count"])


def figures(table: pd.DataFrame, per_problem: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    tab = crosstab(table)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(tab.to_numpy(), cmap="Blues")
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            v = tab.iloc[i, j]
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > tab.to_numpy().max() / 2 else "black")
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("base branch (base token at t)")
    ax.set_ylabel("AZR branch (AZR token at t)")
    ax.set_title(f"Continuation outcomes, {len(table):,} candidates")
    fig.tight_layout()
    fig.savefig(FIGURES / "step3f_outcomes.png", dpi=160)
    plt.close(fig)

    benchmarks = sorted(table.benchmark.unique())
    fig, axes = plt.subplots(1, len(benchmarks) + 1, figsize=(4 * (len(benchmarks) + 1), 3.5), sharex=True)
    bins = np.linspace(0, 1, 21)
    for ax, name in zip(axes, ["pooled"] + benchmarks):
        sub = table if name == "pooled" else table[table.benchmark == name]
        for label, part, alpha in [("all candidates", sub, 0.35), ("confirmed", sub[sub.confirmed], 0.45),
                                   ("decisive", sub[sub.decisive], 0.6)]:
            if len(part):
                ax.hist(part.rel_pos, bins=bins, alpha=alpha, density=True, label=f"{label} ({len(part)})")
        ax.set_title(name)
        ax.set_xlabel("t / T")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "step3f_relative_position.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(per_problem.decisive, bins=np.arange(per_problem.decisive.max() + 2) - 0.5)
    ax.set_xlabel("decisive tokens per problem")
    ax.set_ylabel("problems")
    fig.tight_layout()
    fig.savefig(FIGURES / "step3f_decisive_per_problem.png", dpi=160)
    plt.close(fig)


def write_section(path: Path, section: str) -> None:
    text = path.read_text()
    if HEADER in text:
        start = text.index(HEADER)
        nxt = text.find("\n## ", start + len(HEADER))
        text = text[:start].rstrip() + "\n\n" + section + ("\n" + text[nxt:] if nxt != -1 else "\n")
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    path.write_text(text)


def main() -> None:
    traces = load_traces()
    table = merge()
    table.to_parquet(DIVERGENCE_PATH, index=False)
    STATS_DIR.mkdir(parents=True, exist_ok=True)

    # Outcome tables
    tables = [("pooled", crosstab(table))] + [(b, crosstab(g)) for b, g in table.groupby("benchmark")]
    pd.concat([t.reset_index().assign(benchmark=b) for b, t in tables]).to_csv(
        STATS_DIR / "step3f_outcomes.csv", index=False)

    # Counts per problem (including problems with zero candidates)
    per_problem = table.groupby(["benchmark", "problem_id"]).agg(
        candidates=("t", "size"), confirmed=("confirmed", "sum"), decisive=("decisive", "sum"))
    missing = [(t["benchmark"], t["problem_id"]) for t in traces if t["problem_id"] not in set(table.problem_id)]
    if missing:
        per_problem = pd.concat([per_problem, pd.DataFrame(
            0, index=pd.MultiIndex.from_tuples(missing, names=["benchmark", "problem_id"]),
            columns=per_problem.columns)])
    per_problem.reset_index().to_csv(STATS_DIR / "step3f_per_problem.csv", index=False)
    pp = per_problem.reset_index()
    problems = pd.concat([pp, pp.assign(benchmark="pooled")]).groupby("benchmark").agg(
        problems=("problem_id", "size"), with_confirmed=("confirmed", lambda x: int((x > 0).sum())),
        with_decisive=("decisive", lambda x: int((x > 0).sum())), decisive_tokens=("decisive", "sum"),
        decisive_mean=("decisive", "mean"), decisive_median=("decisive", "median"),
        decisive_max=("decisive", "max")).reset_index()
    problems.to_csv(STATS_DIR / "step3f_problem_counts.csv", index=False)
    dist = per_problem.decisive.value_counts().sort_index()
    dist = dist.rename_axis("decisive tokens").reset_index(name="problems")
    dist.to_csv(STATS_DIR / "step3f_decisive_distribution.csv", index=False)

    # Agreement with the old flag
    confirmed = table[table.confirmed]
    decisive = table[table.decisive]
    agree = confirmed.azr_branch_label.value_counts().reindex(LABELS, fill_value=0)

    # Top-10 confirmed pairs: decisive rate
    pairs = top_pairs(confirmed, 10)
    rates = []
    for row in pairs.itertuples():
        part = confirmed[(confirmed.y_t_str == row[1]) & (confirmed.base_token_str == row[2])]
        rates.append({"AZR token": row[1], "base token": row[2], "confirmed": len(part),
                      "decisive": int(part.decisive.sum()), "decisive rate": part.decisive.mean(),
                      "AZR branch also wrong": int((part.azr_branch_label == "wrong").sum())})
    highlight = {
        "` \\(` → ` $`": (confirmed.y_t_str == " \\(") & (confirmed.base_token_str == " $"),
        "` determine` → ` find` / ` solve`": (confirmed.y_t_str == " determine")
        & confirmed.base_token_str.isin([" find", " solve"]),
    }
    for name, mask in highlight.items():
        part = confirmed[mask]
        rates.append({"AZR token": name, "base token": "(highlight, pooled)", "confirmed": len(part),
                      "decisive": int(part.decisive.sum()),
                      "decisive rate": part.decisive.mean() if len(part) else np.nan,
                      "AZR branch also wrong": int((part.azr_branch_label == "wrong").sum())})
    pair_rates = pd.DataFrame(rates)
    pair_rates.to_csv(STATS_DIR / "step3f_pair_decisive_rates.csv", index=False)

    # 3e statistics side by side
    types = sorted(set(table.token_type_azr) | set(table.token_type_base))
    side = pd.DataFrame({name: profile(part, types) for name, part in
                         [("all candidates", table), ("confirmed", confirmed), ("decisive", decisive)]})
    side = side.reset_index(names="statistic")
    side.to_csv(STATS_DIR / "step3f_profile.csv", index=False)
    seg_bench = pd.DataFrame([{"benchmark": b, "scope": s, "n": len(p),
                               "mean_rel_pos": p.rel_pos.mean(), "before_box": (p.segment == "before_box").mean()}
                              for b, g in [("pooled", table)] + list(table.groupby("benchmark"))
                              for s, p in [("confirmed", g[g.confirmed]), ("decisive", g[g.decisive])]])
    seg_bench.to_csv(STATS_DIR / "step3f_segment_by_benchmark.csv", index=False)
    top_dec = top_pairs(decisive, 30)
    top_dec.to_csv(STATS_DIR / "step3f_top_pairs_decisive.csv", index=False)
    top_conf = top_pairs(confirmed, 30)

    # Reverse cases
    reverse = pd.DataFrame([{
        "benchmark": b, "candidates": len(g),
        "AZR wrong, base correct": int(((g.azr_branch_label == "wrong") & (g.continuation_label == "correct")).sum()),
        "AZR not correct, base correct": int(((g.azr_branch_label != "correct") & (g.continuation_label == "correct")).sum()),
        "decisive": int(g.decisive.sum()),
        "AZR branch correct rate": (g.azr_branch_label == "correct").mean(),
        "base branch correct rate": (g.continuation_label == "correct").mean(),
    } for b, g in [("pooled", table)] + list(table.groupby("benchmark"))])
    reverse.to_csv(STATS_DIR / "step3f_reverse.csv", index=False)

    # Branch lengths and whether the failing base branch still boxes an answer (extraction check)
    dollar = table.decisive & (table.y_t_str == " \\(") & (table.base_token_str == " $")
    both_correct = (table.azr_branch_label == "correct") & (table.continuation_label == "correct")
    both_wrong = (table.azr_branch_label == "wrong") & (table.continuation_label == "wrong")
    lengths = pd.DataFrame([{
        "subset": name, "n": int(mask.sum()),
        "median base-branch tokens": table[mask].continuation_tokens.median(),
        "median AZR-branch tokens": table[mask].azr_branch_tokens.median(),
        "median ratio base/AZR": (table[mask].continuation_tokens / table[mask].azr_branch_tokens).median(),
        "share base branch shorter": (table[mask].continuation_tokens < table[mask].azr_branch_tokens).mean(),
        "base branch boxes an answer": table[mask].continuation_text.str.contains(r"\\boxed").mean(),
    } for name, mask in [("decisive", table.decisive), ("decisive ` \\(` → ` $`", dollar),
                         ("both branches correct", both_correct), ("both branches wrong", both_wrong)]])
    lengths.to_csv(STATS_DIR / "step3f_branch_lengths.csv", index=False)
    n_dollar_confirmed = int((table.confirmed & (table.y_t_str == " \\(") & (table.base_token_str == " $")).sum())
    dollar_row = lengths.set_index("subset").iloc[1]

    figures(table, per_problem)

    timings = json.loads((CONTINUATIONS_AZR_DIR / "timings.json").read_text())
    hours = sum(v["seconds"] for v in timings.values()) / 3600
    generated = int(table.azr_branch_generated.sum())
    n_problems = len(traces)
    pooled = problems.set_index("benchmark").loc["pooled"]
    rev = reverse.set_index("benchmark").loc["pooled"]

    pt = tables[0][1].reset_index()
    pt.columns.name = None
    bench_tables = []
    for b, t in tables[1:]:
        t = t.reset_index()
        t.columns.name = None
        bench_tables += [f"**{b}**", "", md(t), ""]

    show_pairs = pair_rates.copy()
    for c in ["AZR token", "base token"]:
        show_pairs[c] = show_pairs[c].map(lambda s: s if s.startswith("`") or s.startswith("(") else tick(s))
    show_side = side.copy()
    show_side = show_side[~show_side.statistic.str.contains("type: ") | (show_side.iloc[:, 1:].max(axis=1) > 0.005)]
    show_side.loc[:, "statistic"] = show_side.statistic.map(lambda s: s.replace("\\boxed{", "`\\boxed{`"))
    show_side.iloc[:, 1:] = show_side.iloc[:, 1:].astype(float)
    pairs_side = pd.concat([top_conf.head(15).add_prefix("confirmed: "), top_dec.head(15).add_prefix("decisive: ")], axis=1)
    for c in pairs_side.columns:
        if not c.endswith("count"):
            pairs_side[c] = pairs_side[c].map(lambda s: tick(s) if isinstance(s, str) else "")
        else:
            pairs_side[c] = pairs_side[c].map(lambda v: "" if pd.isna(v) else str(int(v)))

    lines = [
        HEADER,
        "",
        "Spec: `step3f_matched_control_instructions.md`. For each of the "
        f"{len(table):,} Step 3 candidates, the base also continues greedily from `prompt + y_<t + y_t`, "
        "where y_t is **AZR's own token** (the *AZR branch*). The 3d continuation from the base's preferred token is "
        "the *base branch* (`continuation_label`, unchanged). Settings are identical to 3d: vLLM greedy, prefix "
        "caching, stop ids `[151645, 151643]` plus the harness stop strings, 8,192-token total output cap, harness "
        "grading. A token is **decisive** when the AZR branch ends `correct` and the base branch ends `wrong`.",
        "",
        "### Key numbers",
        "",
        f"- **Decisive tokens: {int(table.decisive.sum()):,}** of {len(table):,} candidates "
        f"({table.decisive.mean():.1%}), in **{int(pooled.with_decisive)} of {n_problems} problems**.",
        f"- **Of the {len(confirmed)} confirmed tokens, {len(decisive)} are decisive ({len(decisive) / len(confirmed):.1%}).** "
        f"On the other {len(confirmed) - len(decisive)}, the AZR branch also failed: " + ", ".join(
            f"{agree[l]} {l}" for l in LABELS if l != "correct" and agree[l]) + ".",
        f"- **Reverse cases** (AZR branch `wrong`, base branch `correct`, so AZR's token hurts the base): "
        f"**{int(rev['AZR wrong, base correct'])}** ({rev['AZR wrong, base correct'] / len(table):.1%} of candidates); "
        f"{int(rev['AZR not correct, base correct'])} counting truncated and no-answer AZR branches.",
        f"- **Branch accuracy overall:** the AZR branch ends correct on {rev['AZR branch correct rate']:.1%} of "
        f"candidates and the base branch on {rev['base branch correct rate']:.1%}.",
        f"- **Cost:** {hours:.2f} A100-hours ({generated:,} generations; "
        f"{len(table) - generated} graded without generation because y_t stops generation or the cap was reached). "
        "No pilot; under the 2 A100-hour stop rule.",
        "",
        "### Outcome table (rows: AZR branch, columns: base branch)",
        "",
        "**pooled**",
        "",
        md(pt),
        "",
        *bench_tables,
        "![step3f outcomes](figures/step3f_outcomes.png)",
        "",
        "### Decisive tokens per problem",
        "",
        md(problems, floatfmt=".2f"),
        "",
        "Distribution (all problems, including the 2 with no candidates):",
        "",
        md(dist),
        "",
        "![decisive per problem](figures/step3f_decisive_per_problem.png)",
        "",
        "### Agreement with the old `confirmed` flag",
        "",
        md(pd.DataFrame({"AZR branch outcome on confirmed tokens": LABELS,
                         "count": [int(agree[l]) for l in LABELS],
                         "share": [agree[l] / len(confirmed) for l in LABELS]})),
        "",
        "Decisive is a subset of confirmed by construction (it requires the base branch to end `wrong`).",
        "",
        "### Decisive rate for the top 10 confirmed token pairs",
        "",
        md(show_pairs),
        "",
        "### 3e statistics: all candidates vs confirmed vs decisive",
        "",
        md(show_side),
        "",
        "Position by benchmark:",
        "",
        md(seg_bench),
        "",
        "![relative position](figures/step3f_relative_position.png)",
        "",
        "Top token pairs (AZR token, base token), confirmed vs decisive:",
        "",
        pairs_side.to_markdown(index=False),
        "",
        "### Interpretation",
        "",
        f"- **About half of the confirmed tokens were not decisive.** On {agree['wrong'] + agree['truncated']} of "
        f"{len(confirmed)}, the base fails even after taking AZR's token, so 3d over-counted divergence tokens by "
        "roughly 2×. The `decisive` flag is the cleaner target for patching.",
        f"- **The decisive set keeps the 3e profile.** Decisive tokens are just as early (mean t/T "
        f"{decisive.rel_pos.mean():.2f} vs {confirmed.rel_pos.mean():.2f}), all before the box, with the same "
        f"margins and the same AceCoder agreement ({(decisive.m_acecoder > 0).mean():.0%}). Formatting tokens are "
        f"a larger share of AZR's side ({(decisive.token_type_azr == 'format').mean():.0%} vs "
        f"{(confirmed.token_type_azr == 'format').mean():.0%}).",
        f"- **` \\(` → ` $` is mostly decisive** ({int(dollar.sum())} of "
        f"{n_dollar_confirmed}). These are real "
        "reasoning failures, not extraction artifacts: every failing base branch boxes a wrong number (e.g. 18 "
        "for gold 8, or \"No solution\"), and the base branch is shorter than the AZR branch in "
        f"{dollar_row['share base branch shorter']:.0%} of them (median ratio "
        f"{dollar_row['median ratio base/AZR']:.2f}). Starting inline math with `$` "
        "seems to put the base on a terser, more error-prone path. ` determine` → ` find`/` solve` is decisive "
        "less than half the time.",
        f"- **AZR's token is not uniformly helpful.** In {int(rev['AZR wrong, base correct'])} reverse cases the AZR "
        f"branch is wrong where the base branch is right, against {int(table.decisive.sum())} decisive ones. Net, "
        f"AZR's token raises base continuation accuracy from {rev['base branch correct rate']:.1%} to "
        f"{rev['AZR branch correct rate']:.1%} on these candidates.",
        "- **Still a single greedy continuation per branch.** Whether one token flips the outcome under sampling "
        "is not tested here.",
        "",
        md(lengths, floatfmt=".2f"),
        "",
        "### Outputs",
        "",
        "- `outputs/stage1/divergence_tokens.parquet`: adds `azr_branch_label`, `azr_branch_answer`, "
        "`azr_branch_tokens`, `azr_branch_stop_reason` (plus `azr_branch_finish_reason`, `azr_branch_generated`, "
        "`azr_branch_text`) and `decisive`.",
        "- Raw AZR-branch continuations: `outputs/stage1/step3_continuations_azr/`.",
        "- Tables: `outputs/stage1/step3/step3f_*.csv`. Figures: `reports/figures/step3f_*.png`.",
    ]
    section = "\n".join(lines)
    write_section(STANDALONE, section)
    write_section(SUMMARY, section)
    print(section)
    if hours > A100_HOUR_LIMIT:
        print(f"WARNING: {hours:.2f} A100-hours exceeds the {A100_HOUR_LIMIT} h limit")


if __name__ == "__main__":
    main()
