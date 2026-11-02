#!/usr/bin/env python
"""Paper figures (single ICML column, vector PDF) from committed outputs only.

- paper/fig_subject_gains.pdf: per-subject MATH-500 log-odds gains for the three contrasts, 95% CIs
  from the joint three-model fit (outputs/stage1/skill/followups/subject_logodds_joint.csv).
- paper/fig_divergence.pdf: (a) candidates -> confirmed -> decisive, with the reverse cases;
  (b) relative position t/T of decisive tokens vs all candidates (divergence_tokens.parquet).
  "Reverse" is defined as in scripts/step3f_analyze.py: AZR branch `wrong`, base branch `correct`.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stage1.config import STAGE1_OUTPUT
from stage1.step3 import DIVERGENCE_PATH

PAPER = Path("paper")
FOLLOWUP_DIR = STAGE1_OUTPUT / "skill" / "followups"
WIDTH = 3.3  # inches, one ICML column
# Okabe-Ito
BLUE, GREEN, VERMILLION, ORANGE, GREY = "#0072B2", "#009E73", "#D55E00", "#E69F00", "#7f7f7f"
CONTRASTS = [  # (column value, colour, marker)
    ("AceCoder − base", GREEN, "s"),
    ("AZR − base", BLUE, "o"),
    ("AZR − AceCoder", VERMILLION, "^"),
]
SHORT = {"Counting & Probability": "Count. & Prob.", "Intermediate Algebra": "Interm. Algebra"}

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.titlesize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})


def subject_gains(path: Path) -> None:
    joint = pd.read_csv(FOLLOWUP_DIR / "subject_logodds_joint.csv")
    joint = joint[joint.benchmark == "math500"]
    order = (joint[joint.contrast == "AZR − base"].sort_values("log_odds_gain", ascending=False).value.tolist())
    n = joint.drop_duplicates("value").set_index("value").n_problems
    fig, ax = plt.subplots(figsize=(WIDTH, 2.75))
    for k, (contrast, color, marker) in enumerate(CONTRASTS):
        rows = joint[joint.contrast == contrast].set_index("value").loc[order]
        y = np.arange(len(order)) + (k - 1) * 0.26
        ax.errorbar(rows.log_odds_gain, y, xerr=[rows.log_odds_gain - rows.ci_low, rows.ci_high - rows.log_odds_gain],
                    fmt=marker, color=color, ms=4, elinewidth=1, capsize=0, label=contrast)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_yticks(np.arange(len(order)), [f"{SHORT.get(v, v)} ({int(n[v])})" for v in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("log-odds gain on MATH-500 (95% CI)")
    ax.grid(axis="x", alpha=0.3, linewidth=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2, frameon=False, handletextpad=0.3,
              columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout(pad=0.2)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def divergence(path: Path) -> None:
    table = pd.read_parquet(DIVERGENCE_PATH)
    confirmed, decisive = table[table.confirmed], table[table.decisive]
    reverse = table[(table.azr_branch_label == "wrong") & (table.continuation_label == "correct")]
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(WIDTH, 3.9), gridspec_kw={"height_ratios": [1, 1.1]})

    bars = [  # (label, count, colour, hatch)
        ("Candidates\n$m_\\mathrm{AZR}>0>m_\\mathrm{base}$", len(table), GREY, None),
        ("Confirmed\nbase branch wrong", len(confirmed), ORANGE, None),
        ("Decisive\n+ AZR branch correct", len(decisive), BLUE, None),
        ("Reverse\nAZR wrong, base correct", len(reverse), VERMILLION, "////"),
    ]
    y = np.array([0, 1, 2, 3.25])
    for yi, (label, count, color, hatch) in zip(y, bars):
        ax_a.barh(yi, count, height=0.7, color=color if hatch is None else "white",
                  edgecolor=color, hatch=hatch, linewidth=1)
        ax_a.text(count + 15, yi, f"{count:,}", va="center", ha="left")
    ax_a.set_yticks(y, [b[0] for b in bars])
    ax_a.axhline(2.625, color="black", linewidth=0.5, linestyle=(0, (2, 2)))
    ax_a.text(len(table) * 1.15, 3.25, "subset of candidates,\ndisjoint from confirmed", ha="right", va="center")
    ax_a.set_ylim(3.75, -0.5)
    ax_a.set_xlim(0, len(table) * 1.15)
    ax_a.tick_params(axis="y", length=0)
    ax_a.set_xlabel("tokens")
    ax_a.set_title("(a)", loc="left", fontweight="bold")

    bins = np.linspace(0, 1, 21)
    ax_b.hist(table.rel_pos, bins=bins, density=True, color=GREY, alpha=0.45,
              label=f"candidates ({len(table):,})")
    ax_b.axvline(table.rel_pos.median(), color=GREY, linestyle="--", linewidth=1.2,
                 label=f"median {table.rel_pos.median():.3f}")
    ax_b.hist(decisive.rel_pos, bins=bins, density=True, histtype="step", color=BLUE, linewidth=1.5,
              label=f"decisive ({len(decisive)})")
    ax_b.axvline(decisive.rel_pos.median(), color=BLUE, linestyle=":", linewidth=1.2,
                 label=f"median {decisive.rel_pos.median():.3f}")
    ax_b.set_xlim(0, 1)
    ax_b.set_xlabel("relative position $t/T$ in the AZR trace")
    ax_b.set_ylabel("density")
    ax_b.set_title("(b)", loc="left", fontweight="bold", pad=30)
    fig.tight_layout(pad=0.2, h_pad=0.8)
    # legend centred on the figure, between the panels (the axis itself is narrowed by panel (a)'s labels)
    fig.legend(*ax_b.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, handlelength=1.6,
               columnspacing=1.0, borderaxespad=0.0, bbox_to_anchor=(0.5, ax_b.get_position().y1 + 0.005))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    PAPER.mkdir(exist_ok=True)
    subject_gains(PAPER / "fig_subject_gains.pdf")
    divergence(PAPER / "fig_divergence.pdf")
    print(f"wrote {PAPER / 'fig_subject_gains.pdf'} and {PAPER / 'fig_divergence.pdf'}")


if __name__ == "__main__":
    main()
