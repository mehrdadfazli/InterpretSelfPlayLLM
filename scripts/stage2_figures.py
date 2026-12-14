#!/usr/bin/env python
"""Report figures for Stage 2 (CPU). Writes PDFs to paper/.

  fig_topk.pdf   top-k recovery vs random controls, AZR -> base (sufficiency) and base -> AZR (necessity)
  fig_maps.pdf   per-component recovery on the 7B math decisive tokens vs (a) CRUXEval decisive tokens,
                 (b) inconsequential math candidates (both continuation branches correct)
  fig_neurons.pdf  recovery vs parameters patched: top-k MLP neurons (held-out problems) vs top-k components
                 vs random neurons of the same layers (once stage2_neuron_analyze.py has run)

Palette: categorical slots 1-3 of the reference palette (blue, orange, aqua), validated all-pairs in
light mode; every series is direct-labelled (aqua is below 3:1 contrast on the surface).
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from stage1.step3 import DIVERGENCE_PATH  # noqa: E402
from stage2.analysis import component_table, deltas, load_run, recovery  # noqa: E402

ROOT = DIVERGENCE_PATH.parents[1] / "stage2"
PAPER = DIVERGENCE_PATH.parents[2] / "paper"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
    "pdf.fonttype": 42,
})


PNG_DIR = None


def save(fig, name: str) -> None:
    fig.savefig(PAPER / f"{name}.pdf", bbox_inches="tight")
    if PNG_DIR:
        fig.savefig(f"{PNG_DIR}/{name}.png", dpi=170, bbox_inches="tight")


def fig_topk() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, name, title in ((axes[0], "base_from_azr", "Sufficiency: AZR components copied into base"),
                            (axes[1], "azr_from_base", "Necessity: base components copied into AZR")):
        t = pd.read_csv(ROOT / "analysis" / f"{name}_decisive_controls.csv")
        t = t[(t.metric == "margin") & (t.tokens == "decisive")]
        top = t.groupby("k").top_recovery.first()
        allk = pd.read_csv(ROOT / "analysis" / f"{name}_decisive_topk.csv")
        allk = allk[(allk.metric == "margin") & (allk.tokens == "decisive")].groupby("k").top_recovery.first()
        top = pd.concat([top, allk[~allk.index.isin(top.index)]]).sort_index()
        if "valid" in t.columns:  # drop nearly forced draws (stage2.analysis.control_diagnostics)
            t = t[t.valid.astype(bool)]
        for ctrl, color, label, dy in (("randband", AQUA, "random, ±2 layers", 4), ("randkind", ORANGE, "random, any layer", -4)):
            c = t[t.control == ctrl].set_index("k").sort_index()
            ax.fill_between(c.index, c.rand_q025, c.rand_q975, color=color, alpha=0.18, linewidth=0)
            ax.plot(c.index, c.rand_mean, color=color, lw=1.5, marker="o", ms=4, mec="white", mew=0.8, label=label)
            ax.annotate(label, (c.index[-1], c.rand_mean.iloc[-1]), xytext=(4, dy), textcoords="offset points",
                        va="center", fontsize=6.5, color=INK2)
        ax.plot(top.index, top.values, color=BLUE, lw=1.5, marker="o", ms=4.5, mec="white", mew=0.8, label="top-k components")
        ax.annotate("top-k components", (top.index[1], top.values[1]), xytext=(-3, 7), textcoords="offset points",
                    ha="right", fontsize=6.5, color=INK2)
        k16 = top.loc[16]
        ax.annotate(f"{k16:.2f} at k=16", (16, k16), xytext=(4, -10), textcoords="offset points", ha="left",
                    fontsize=6.5, color=INK)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
        ax.set_xlim(0.8, 110)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xlabel("number of components patched (k)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("share of all-component effect")
    axes[0].set_ylim(-0.65, 1.08)
    handles, labels = axes[1].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: labels[i] != "top-k components")
    axes[1].legend([handles[i] for i in order], [labels[i] for i in order], loc="lower right", frameon=False,
                   fontsize=6.5, handlelength=1.6)
    fig.text(0.01, -0.06, "126 decisive tokens, 95 problems. Bands: 2.5–97.5% of 100 random sets disjoint from the top set, "
             "matched in numbers of MLPs and heads,\nshown only where the draw is a real control (±2 layers: k ≤ 4; any layer: "
             "k ≤ 8). Beyond that the pool of other MLPs is nearly used up and the draw is forced.", fontsize=6, color=INK2)
    fig.tight_layout()
    save(fig, "fig_topk")
    plt.close(fig)


def inconsequential_map() -> pd.DataFrame:
    run = ROOT / "base_from_azr" / "decisive"
    sanity, sweep = load_run(run / "sanity"), load_run(run / "sweep")
    div = pd.read_parquet(DIVERGENCE_PATH).set_index(["problem_id", "t"])
    d = deltas(sweep[sweep.patch != "source_clean"], "margin")
    d_all = deltas(sanity, "margin")["all"]
    idx = d.index.intersection(div.index)
    both = ((div.loc[idx, "continuation_label"] == "correct") & (div.loc[idx, "azr_branch_label"] == "correct")).values
    idx = idx[both]
    return component_table(recovery(d.loc[idx], d_all.loc[idx], n_boot=200)), len(idx)


def fig_maps() -> None:
    math = pd.read_csv(ROOT / "analysis" / "maps_math.csv").set_index("patch")
    code = pd.read_csv(ROOT / "analysis" / "maps_code.csv").set_index("patch")
    inc, n_inc = inconsequential_map()
    inc = inc.set_index("patch")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    panels = ((axes[0], code, "CRUXEval decisive tokens (92)", "(a) math vs code tasks"),
              (axes[1], inc, f"math candidates, both branches correct ({n_inc})", "(b) decisive vs inconsequential"))
    for ax, other, ylabel, title in panels:
        y = other.recovery.reindex(math.index)
        for kind, color, label in (("head", ORANGE, "attention heads"), ("mlp", BLUE, "MLPs")):
            m = math.kind == kind
            ax.scatter(math.recovery[m], y[m], s=10 if kind == "head" else 22, color=color, alpha=0.75 if kind == "head" else 0.95,
                       edgecolor="white", linewidth=0.5, label=label, zorder=3 if kind == "mlp" else 2)
        lim = (-0.06, 0.36)
        ax.plot(lim, lim, color=INK2, lw=0.6, ls="--", zorder=1)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        rho_m = math.recovery[math.kind == "mlp"].corr(y[math.kind == "mlp"], method="spearman")
        rho_h = math.recovery[math.kind == "head"].corr(y[math.kind == "head"], method="spearman")
        ov = len(set(math.recovery.nlargest(16).index) & set(y.nlargest(16).index))
        ax.text(0.03, 0.97, f"Spearman MLPs {rho_m:.2f}, heads {rho_h:.2f}\ntop-16 overlap {ov}/16",
                transform=ax.transAxes, va="top", fontsize=6.5, color=INK)
        for name in math.recovery.nlargest(3).index:
            ax.annotate(name, (math.recovery[name], y[name]), xytext=(3, -8), textcoords="offset points",
                        fontsize=5.5, color=INK2)
        ax.set_xlabel("recovery on math decisive tokens (126)")
        ax.set_ylabel(f"recovery on {ylabel}")
        ax.set_title(title, loc="left")
    axes[0].legend(loc="lower right", frameon=False, fontsize=6.5, handletextpad=0.2)
    fig.tight_layout()
    save(fig, "fig_maps")
    plt.close(fig)


def fig_counterfactual(name: str = "azr_coder3b_logged") -> None:
    import json
    rows = [json.loads(x) for x in (ROOT / "counterfactual" / name / "results.jsonl").read_text().splitlines() if x.strip()]
    r = pd.DataFrame(rows)
    r = r[(r.optim == "adamw") & (r.n == 384)]
    order = [("bottom", "bottom-scored"), ("bot_norm", "bottom, normalized"), ("adv_bot", "lowest advantage"),
             ("rand", "random (6 draws)"), ("adv_top", "highest advantage"), ("top_norm", "top, normalized"),
             ("top", "top-scored")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
    for ax, tp, title in ((axes[0], "all", "all weights trained"), (axes[1], "set", "only the 16 localized components")):
        sub = r[r.train_params == tp]
        for j, (cond, label) in enumerate(order):
            for kk, color, dx in ((30, BLUE, -0.12), (50, ORANGE, 0.12)):
                v = sub[(sub.k == kk) & (sub.condition.str.startswith("rand") if cond == "rand" else sub.condition == cond)].dF
                if v.empty:
                    continue
                if cond == "rand":
                    ax.plot([v.min(), v.max()], [j + dx] * 2, color=color, lw=1.5, alpha=0.6)
                ax.scatter(v, [j + dx] * len(v), s=18, color=color, edgecolor="white", linewidth=0.5, zorder=3,
                           label=f"checkpoint step {kk}" if (j == 0) else None)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([lab for _, lab in order])
        ax.set_xlabel("change in F after one step's worth of samples")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower right", frameon=False, fontsize=6.5, handletextpad=0.2)
    fig.text(0.01, -0.05, "3B re-run, CRUXEval probes. 384 logged samples from the next 10 steps; 3 AdamW updates "
             "(lr 1e-6), fresh optimizer; F in fp32.", fontsize=6, color=INK2)
    fig.tight_layout()
    save(fig, "fig_counterfactual_3b")
    plt.close(fig)


def component_params(names: list[str], d_model: int = 3584, d_mlp: int = 18944, head_dim: int = 128) -> int:
    """Parameters of a component set: an MLP's three matrices, a head's q_proj rows + bias and o_proj columns."""
    return sum(3 * d_model * d_mlp if n.endswith(".MLP") else 2 * d_model * head_dim + head_dim for n in names)


YMIN = -0.3


def fig_neurons(curves_csv=None, sets_json=None, topk_csvs=None, name="fig_neurons") -> None:
    """Recovery against parameters patched: top-k neurons (ranked on the other half of the problems)
    vs top-k components vs random neurons from the same layers; sufficiency and necessity panels."""
    curves = pd.read_csv(curves_csv or ROOT / "analysis" / "neurons_base_from_azr_decisive_curves.csv")
    comp_sets = json.loads(Path(sets_json or ROOT / "sets" / "base_from_azr_decisive_decisive_topk_controls.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    rand_min = {}
    panels = ((axes[0], "fwd", "base_from_azr", "Sufficiency: AZR's units copied into base"),
              (axes[1], "rev", "azr_from_base", "Necessity: base's units copied into AZR"))
    for ax, run, pair, title in panels:
        c = curves[(curves.run == run) & (curves.metric == "margin") & (curves.tokens == "decisive") & (curves.family == "md")]
        c = c.sort_values("k")
        if len(c):
            ax.fill_between(c.n_params, c.rand_q025, c.rand_q975, color=AQUA, alpha=0.12, linewidth=0)
            ax.plot(c.n_params, c.rand_mean, color=AQUA, lw=1.5, marker="o", ms=4, mec="white", mew=0.8,
                    label="random neurons, same layers")
            ax.fill_between(c.n_params, c.held_out_lo, c.held_out_hi, color=BLUE, alpha=0.12, linewidth=0)
            ax.plot(c.n_params, c.held_out, color=BLUE, lw=1.5, marker="o", ms=4.5, mec="white", mew=0.8,
                    label="top-k neurons (held-out problems)")
            i = int(np.argmin(np.abs(np.log(c.k.to_numpy() / 4096))))
            ax.annotate(f"{int(c.k.iloc[i]):,} neurons: {c.held_out.iloc[i]:.2f}", (c.n_params.iloc[i], c.held_out.iloc[i]),
                        xytext=(-10, 14), textcoords="offset points", ha="right", va="bottom", fontsize=6.5, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=3))
            rand_min[run] = (c.rand_mean.min(), int(c.k.max()))
        csv = Path((topk_csvs or {}).get(run) or ROOT / "analysis" / f"{pair}_decisive_topk.csv")
        if csv.exists():
            t = pd.read_csv(csv)
            t = t[(t.metric == "margin") & (t.tokens == "decisive")].groupby("k").top_recovery.first().sort_index()
            x = [component_params(comp_sets[f"top{k}"]) for k in t.index if f"top{k}" in comp_sets]
            y = [t[k] for k in t.index if f"top{k}" in comp_sets]
            ax.plot(x, y, color=ORANGE, lw=1.5, marker="o", ms=4.5, mec="white", mew=0.8, label="top-k components")
            if 16 in t.index and "top16" in comp_sets:
                ax.annotate(f"16 components: {t[16]:.2f}", (component_params(comp_sets["top16"]), t[16]), xytext=(8, -14),
                            textcoords="offset points", ha="left", va="center", fontsize=6.5, color=INK,
                            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=3))
        ax.set_xscale("log")
        ax.set_xlim(1e5, 6e10)
        ax.set_ylim(YMIN, 1.3)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axhline(1, color=GRID, lw=0.8)
        ax.set_xlabel("parameters patched (log scale)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("share of all-component effect")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(x) for x in ("top-k neurons (held-out problems)", "top-k components",
                                       "random neurons, same layers") if x in labels]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=3, frameon=False,
               fontsize=6.5, handlelength=1.6, bbox_to_anchor=(0.5, 0.98))
    low = "; ".join(f"{v[0]:.1f} at {v[1]:,} neurons ({'sufficiency' if r == 'fwd' else 'necessity'})"
                    for r, v in rand_min.items() if v[0] < YMIN)
    fig.text(0.01, -0.09, "126 decisive tokens, 95 problems. Neurons ranked by attribution patching on one half of the "
             "problems, measured on the other half (and vice versa);\nbands: 95% bootstrap CI over problems (blue), "
             "2.5–97.5% of random draws with the same number of neurons per layer (aqua)."
             + (f"\nRandom draws leave the plot below {YMIN}: {low}." if low else ""), fontsize=6, color=INK2)
    fig.tight_layout()
    save(fig, name)
    plt.close(fig)


def fig_origins(run: str = "azr_coder7b_logged", select: str = "pattern2") -> None:
    """When and through what the math readout moves: per-category readout over training, the solver's
    writing style over training, and the step-matched pattern counterfactuals."""
    tok = pd.read_csv(ROOT / "analysis" / f"token_dynamics_{run}.csv")
    sty = pd.read_csv(ROOT / "analysis" / f"push_{run}_style.csv")
    res = pd.DataFrame([json.loads(x) for x in (ROOT / "counterfactual" / run / "results.jsonl").read_text().splitlines()])
    res = res[res.get("select", pd.Series(index=res.index, dtype=object)).fillna("").str.startswith(select)]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    ax = axes[0]
    names = {"latex": ("LaTeX delimiter (38)", 0.0), "layout": ("layout (28)", 0.035), "word": ("word choice (56)", -0.035)}
    for (c, (lab, dy)), col in zip(names.items(), (BLUE, ORANGE, AQUA)):
        x = tok[tok.category == c].sort_values("step")
        ax.plot([0] + x.step.tolist(), [0] + x.gap_closed.tolist(), color=col, lw=1.4)
        ax.text(204, x.gap_closed.iloc[-1] + dy, lab, color=col, fontsize=6.3, va="center")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlim(0, 200)
    ax.set_xlabel("training step")
    ax.set_ylabel("share of base → AZR gap closed")
    ax.set_title("(a) Decisive math tokens, by kind", loc="left")
    ax = axes[1]
    s = sty[sty.role == "pred"].sort_values("bin")
    for c, lab, col, dy in (("backtick_r", "inline code `", BLUE, 0.0), ("bullet_lines_r", "bulleted lines", ORANGE, -0.2),
                            ("latex_inline_r", "LaTeX \\( (×10)", AQUA, 0.25)):
        y = s[c] * (10 if c == "latex_inline_r" else 1)
        ax.plot(s.bin + 4.5, y, color=col, lw=1.4)
        ax.text(204, y.iloc[-1] + dy, lab, color=col, fontsize=6.3, va="center")
    ax.set_xlim(0, 200)
    ax.set_xlabel("training step")
    ax.set_ylabel("per 100 response tokens")
    ax.set_title("(b) Solver responses' style", loc="left")
    ax = axes[2]
    order = [("list_hi", "most list structure"), ("bt_hi", "most inline code"), ("rand", "random correct"),
             ("bt_lo", "least inline code"), ("list_lo", "least list structure"),
             ("bt_hi_strip", "most inline code, ` deleted"), ("bt_hi_quotes", "most inline code, ` → '"),
             ("list_hi_strip", "most lists, markers deleted")]
    width = 0.38
    for j, (k, col) in enumerate(((80, BLUE), (150, ORANGE))):
        g = res[res.k == k].set_index("condition")
        if g.empty:
            continue
        vals = [g.loc[[c for c in g.index if c.startswith("rand") and c[4:].isdigit()], "dF"].mean() if n == "rand"
                else (g.loc[n, "dF"] if n in g.index else np.nan) for n, _ in order]
        ax.barh(np.arange(len(order)) + (j - 0.5) * width, vals, height=width, color=col, label=f"from step {k}")
    ax.set_yticks(np.arange(len(order)), [lab for _, lab in order], fontsize=6.3)
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlabel("ΔF, 384 correct answers reinforced")
    ax.set_title("(c) Which correct answers move F", loc="left")
    ax.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.text(0.01, -0.12, "(a) per-token readout at each kept checkpoint of the 7B re-run; (b) the solver's logged "
             "responses, 10-step bins; (c) retraining the 16 components from θ_k on 384 correct solver answers "
             "logged in steps k−9..k+30,\nmatched on task, length and step (logged advantages ≈ +1); edits change only "
             "the named tokens and are re-tokenized.", fontsize=5.8, color=INK2)
    fig.tight_layout()
    save(fig, "fig_origins")
    plt.close(fig)


def fig_dynamics(run: str = "azr_coder7b_logged") -> None:
    """The 7B re-run: (a) the math readout F at every kept checkpoint against the base and the released
    AZR; (b) the counterfactual retraining test at eight checkpoints (standard conditions, identity score)."""
    d = pd.DataFrame([json.loads(x) for x in (ROOT / "dynamics" / "internals.jsonl").read_text().splitlines() if x.strip()])
    d = d.drop_duplicates("model", keep="last").set_index("model")
    steps = d[d.index.str.startswith("step_")].copy()
    steps["step"] = steps.index.str.replace("step_", "").astype(int)
    steps = steps.sort_values("step")
    f_base, f_azr = d.loc["base", "F"], d.loc["azr_released", "F"]
    r = pd.DataFrame([json.loads(x) for x in (ROOT / "counterfactual" / run / "results.jsonl").read_text().splitlines() if x.strip()])
    r = r[r.select.isna() & (r.score_col.fillna("score") == "score") & (r.n == 384)]
    r = r[~r.condition.str.startswith("type_")].drop_duplicates(["k", "condition"], keep="last")
    piv = r.pivot(index="k", columns="condition", values="dF").sort_index()
    rand = piv[[c for c in piv.columns if c.startswith("rand")]]

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.6), gridspec_kw={"width_ratios": [1, 1.12]})
    ax = axes[0]
    ax.axhline(f_azr, color=INK2, lw=0.8, ls="--")
    ax.axhline(f_base, color=INK2, lw=0.8, ls="--")
    ax.text(3, f_azr - 0.035, f"released AZR ({f_azr:+.2f})", fontsize=6.5, color=INK2, va="top")
    ax.text(197, f_base - 0.035, f"base ({f_base:+.2f})", fontsize=6.5, color=INK2, va="top", ha="right")
    ax.plot([0] + steps.step.tolist(), [f_base] + steps.F.tolist(), color=BLUE, lw=1.5, marker="o", ms=3.5, mec="white", mew=0.7)
    last = steps.iloc[-1]
    ax.annotate(f"step 200: {last.F:+.2f}\n{(last.F - f_base) / (f_azr - f_base):.0%} of the gap", (200, last.F),
                xytext=(-8, 14), textcoords="offset points", ha="right", va="bottom", fontsize=6.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=3))
    ax.set_xlim(0, 204)
    ax.set_ylim(-0.75, 0.9)
    ax.set_xlabel("training step of the re-run")
    ax.set_ylabel("F: mean margin of AZR's token")
    ax.set_title("(a) Math readout during self-play", loc="left")

    ax = axes[1]
    ax.fill_between(rand.index, rand.min(1), rand.max(1), color=INK2, alpha=0.18, linewidth=0)
    ax.plot(rand.index, rand.mean(1), color=INK2, lw=1.2, marker="o", ms=3, mec="white", mew=0.6)
    series = (("top", BLUE, "-", "top-scored"), ("adv_top", AQUA, "-", "highest advantage"),
              ("adv_bot", AQUA, "--", "lowest advantage"), ("bottom", ORANGE, "-", "bottom-scored"))
    for cond, color, ls, label in series:
        ax.plot(piv.index, piv[cond], color=color, lw=1.5, ls=ls, marker="o", ms=4, mec="white", mew=0.7)
        ax.text(184, piv[cond].iloc[-1], label, fontsize=6.5, color=INK, va="center")
    ax.text(184, rand.mean(1).iloc[-1], "random (6 draws)", fontsize=6.5, color=INK, va="center")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(piv.index.tolist())
    for lab in ax.get_xticklabels():  # 70 and 80 are neighbours: push their labels apart
        lab.set_ha({"70": "right", "80": "left"}.get(lab.get_text(), "center"))
    ax.set_xlim(12, 240)
    ax.set_xlabel("checkpoint step k")
    ax.set_ylabel("ΔF after retraining from step k")
    ax.set_title("(b) Retraining on selected logged rollouts", loc="left")
    fig.text(0.01, -0.09, "(a) 126 decisive math tokens, each checkpoint's own forward pass on the fixed Stage 1 traces. "
             "(b) From checkpoint k: 384 of the 3,840 rollouts logged in steps k+1..k+10,\n3 AdamW updates (lr 1e-6), "
             "only the 16 localized components trained; ΔF is the change in the mean logit difference at the same "
             "tokens. Band: min–max of the random draws.", fontsize=5.8, color=INK2)
    fig.tight_layout()
    save(fig, "fig_dynamics")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--png" in sys.argv:
        PNG_DIR = sys.argv[sys.argv.index("--png") + 1]
    fig_topk()
    fig_maps()
    fig_counterfactual()
    print(f"wrote {PAPER}/fig_topk.pdf, fig_maps.pdf")
    if (ROOT / "analysis" / "neurons_base_from_azr_decisive_curves.csv").exists():
        fig_neurons()
        print(f"wrote {PAPER}/fig_neurons.pdf")
