#!/usr/bin/env python
"""Neuron-level localization: recovery of the neuron sets, cross-fitted, with controls (CPU).

Reads the set file of stage2_neuron_sets.py and the stage2_patch.py runs of those sets:
  fwd   <target>_from_<source>/<scope>/neuron_sets           sufficiency on math tokens
  rev   <source>_from_<target>/<scope>/neuron_sets           necessity on math tokens (same sets)
  code  <target>_from_<source><code-tag>/<scope>/neuron_sets  sufficiency on CRUXEval tokens
Recovery = sum over tokens of (metric patched - unpatched) / the same for the all-component patch
("all" row of the same run), per token set (decisive, decisive_sampled, both_correct, both_wrong),
with 95% CIs from problem-level bootstrap resamples.

Cross-fitting: a ranking built on half h1 of the problems is evaluated on h2 and vice versa, so
selecting neurons on the same tokens cannot inflate the result; rankings from the other data set
(code rankings on math tokens, math rankings on code tokens) are out of sample as they are.

Writes outputs/stage2/analysis/neurons_<pair><tag>_<scope>_{curves,transfer,overlap,atp_check,layers}.csv
and _sets.csv.gz (every set x run x token set; gzipped, pandas reads it directly).

    python scripts/stage2_neuron_analyze.py --code-tag _code
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoConfig

from stage1.step3 import DIVERGENCE_PATH, resolve_model
from stage2.analysis import deltas, load_run, recovery, sampled_effects
from stage2.neurons import unflat
from stage2.runio import STAGE2_OUTPUT, token_index

CODE_DIV = STAGE2_OUTPUT / "code" / "code_divergence.parquet"
MATH_FAMS, CODE_FAMS = ("md", "mc", "mw", "dn"), ("cd", "cc", "cw")
FAMILY_TOKENS = {"md": "decisive", "mc": "both_correct", "mw": "both_wrong", "dn": "readout-free",
                 "cd": "decisive", "cc": "both_correct", "cw": "both_wrong"}


def n_params(meta: dict, d_model: int, d_mlp: int, head_dim: int) -> int:
    total = 3 * d_model * meta.get("n_neurons", 0)
    for c in meta.get("components", []):
        total += 3 * d_model * d_mlp if c.endswith(".MLP") else 2 * d_model * head_dim + head_dim
    return total


def run_tables(run_dir: Path, div_path: Path, metric: str, sampled: bool):
    """Wide deltas (problem_id, t) x patch, the all-component deltas, and token-set indexes."""
    run = load_run(run_dir)
    d = deltas(run[run.patch != "source_clean"], metric)
    idx = token_index(div_path, d.index)
    if sampled:
        eff = sampled_effects(STAGE2_OUTPUT / "sampled_effect" / "results.jsonl").set_index(["problem_id", "t"])
        idx["decisive_sampled"] = idx["decisive"].intersection(eff.index[eff.effect >= 0.25])
    return d, d["all"], idx


def per_problem(d: pd.DataFrame, den: pd.Series, idx: pd.MultiIndex):
    sub = d.loc[idx]
    return sub.groupby(level="problem_id").sum(), den.loc[idx].groupby(level="problem_id").sum()


def cross_fit(S: pd.DataFrame, D: pd.Series, halves: dict, fam: str, k: int, n_boot: int, seed: int = 0):
    """Recovery with each problem's numerator taken from the ranking built on the other half."""
    a, b = f"{fam}_h1_k{k}", f"{fam}_h2_k{k}"
    if a not in S.columns or b not in S.columns:
        return None
    other = {p: b for p in halves["h1"]} | {p: a for p in halves["h2"]}
    probs = [p for p in S.index if p in other]
    num = np.array([S.at[p, other[p]] for p in probs])
    den = D.loc[probs].to_numpy()
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(probs), np.full(len(probs), 1 / len(probs)), size=n_boot)
    boot = (W @ num) / (W @ den)
    return num.sum() / den.sum(), np.quantile(boot, 0.025), np.quantile(boot, 0.975)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="base")
    parser.add_argument("--source", default="azr")
    parser.add_argument("--scope", default="decisive")
    parser.add_argument("--tag", default="")
    parser.add_argument("--code-tag", help="folder suffix of the CRUXEval run, e.g. _code")
    parser.add_argument("--div", default=str(DIVERGENCE_PATH))
    parser.add_argument("--code-div", default=str(CODE_DIV))
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--report-ks", type=int, nargs="+", default=[256, 1024, 4096, 16384])
    args = parser.parse_args()

    label = lambda m: Path(m).name if "/" in m else m  # noqa: E731
    tgt, src = label(args.target), label(args.source)
    pair = f"{tgt}_from_{src}"
    sets_dir = STAGE2_OUTPUT / "neurons" / f"{pair}{args.tag}" / args.scope / "sets"
    spec = json.loads((sets_dir / "neuron_sets.manifest.json").read_text())["sets"]
    halves = json.loads((sets_dir / "halves.json").read_text())
    rankings = np.load(sets_dir / "rankings.npz")
    cfg = AutoConfig.from_pretrained(resolve_model(args.target))
    d_model, d_mlp = cfg.hidden_size, cfg.intermediate_size
    head_dim = getattr(cfg, "head_dim", None) or d_model // cfg.num_attention_heads
    params = {name: n_params(meta, d_model, d_mlp, head_dim) for name, meta in spec.items()}
    out = STAGE2_OUTPUT / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"neurons_{pair}{args.tag}_{args.scope}"
    is_7b_math = Path(args.div) == DIVERGENCE_PATH and (STAGE2_OUTPUT / "sampled_effect" / "results.jsonl").exists()

    runs = {"fwd": (STAGE2_OUTPUT / f"{pair}{args.tag}" / args.scope / "neuron_sets", Path(args.div), "math"),
            "rev": (STAGE2_OUTPUT / f"{src}_from_{tgt}{args.tag}" / args.scope / "neuron_sets", Path(args.div), "math")}
    if args.code_tag:
        runs["code"] = (STAGE2_OUTPUT / f"{pair}{args.code_tag}" / args.scope / "neuron_sets", Path(args.code_div), "code")

    set_rows, curve_rows, transfer_rows = [], [], []
    tables = {}
    for run_name, (run_dir, div_path, data) in runs.items():
        if not run_dir.exists() or not any(run_dir.glob("*.parquet")):
            print(f"[{run_name}] no run at {run_dir}; skipped")
            continue
        for metric in ("margin", "logit_diff"):
            d, den, idx = run_tables(run_dir, div_path, metric, sampled=is_7b_math and data == "math")
            tables[(run_name, metric)] = (d, den, idx)
            names = [c for c in d.columns if c in spec]
            for tokens, ix in idx.items():
                if len(ix) == 0:
                    continue
                rec = recovery(d.loc[ix], den.loc[ix], n_boot=args.n_boot, patches=names)
                rec.insert(0, "run", run_name)
                rec.insert(1, "metric", metric)
                rec.insert(2, "tokens", tokens)
                set_rows.append(rec)
                S, D = per_problem(d, den, ix)
                own_halves = halves.get(data)
                fams_here = sorted({m.get("family") for m in spec.values() if m.get("kind") == "top"})
                ks = sorted({m["k"] for m in spec.values() if m.get("kind") == "top"})
                rec_by = rec.set_index("patch").recovery
                for fam in fams_here:
                    same_data = (fam in MATH_FAMS) == (data == "math")
                    for k in ks:
                        row = {"run": run_name, "metric": metric, "tokens": tokens, "family": fam,
                               "ranked_on": ("math " if fam in MATH_FAMS else "code ") + FAMILY_TOKENS[fam],
                               "k": k, "n_params": 3 * d_model * k,
                               "in_sample": rec_by.get(f"{fam}_all_k{k}", np.nan) if same_data else np.nan}
                        if same_data and own_halves:
                            cf = cross_fit(S, D, own_halves, fam, k, args.n_boot)
                            row.update(zip(("held_out", "held_out_lo", "held_out_hi"), cf or (np.nan,) * 3))
                        elif not same_data:  # a ranking from the other data set is out of sample as it is
                            r = rec.set_index("patch").loc[f"{fam}_all_k{k}"] if f"{fam}_all_k{k}" in rec_by else None
                            if r is not None:
                                row.update(held_out=r.recovery, held_out_lo=r.ci_low, held_out_hi=r.ci_high)
                        ctrl = "md" if fam in MATH_FAMS else "cd"
                        rand = rec_by[[c for c in rec_by.index if c.startswith(f"rnd_{ctrl}_k{k}_")]].to_numpy()
                        if len(rand):
                            ho = row.get("held_out", np.nan)
                            row.update(rand_mean=rand.mean(), rand_q025=np.quantile(rand, 0.025),
                                       rand_q975=np.quantile(rand, 0.975), rand_max=rand.max(), n_random=len(rand),
                                       p_vs_random=(1 + (rand >= ho).sum()) / (1 + len(rand)) if np.isfinite(ho) else np.nan)
                        curve_rows.append(row)
                        if k in args.report_ks and np.isfinite(row.get("held_out", np.nan)):
                            transfer_rows.append({key: row[key] for key in ("run", "metric", "tokens", "family", "ranked_on", "k",
                                                                         "held_out", "held_out_lo", "held_out_hi")})

    sets_tab = pd.concat(set_rows, ignore_index=True)
    for col in ("kind", "family", "variant", "k", "n_neurons"):
        sets_tab[col] = sets_tab.patch.map(lambda p, col=col: spec[p].get(col))
    sets_tab["n_params"] = sets_tab.patch.map(params)
    sets_tab.to_csv(f"{stem}_sets.csv.gz", index=False)  # gzip: ~17k rows (0.75 MB vs 3 MB)
    curves = pd.DataFrame(curve_rows)
    curves.to_csv(f"{stem}_curves.csv", index=False)
    transfer = pd.DataFrame(transfer_rows)
    transfer.to_csv(f"{stem}_transfer.csv", index=False)

    # overlaps of top-k lists, against the expectation for random draws with the same per-layer counts
    data = np.load(sets_dir / "neuron_sets.npz")
    ov_rows = []
    pairs = [("md_h1", "md_h2"), ("md_all", "mc_all"), ("md_all", "mw_all"), ("md_all", "dn_all"),
             ("md_all", "cd_all"), ("cd_h1", "cd_h2"), ("mc_h1", "mc_h2")]
    for a, b in pairs:
        for k in sorted({m["k"] for m in spec.values() if m.get("kind") == "top"}):
            na, nb = f"{a}_k{k}", f"{b}_k{k}"
            if na not in spec or nb not in spec:
                continue
            ua, ub = unflat(data[na], d_mlp), unflat(data[nb], d_mlp)
            obs = len(set(data[na].tolist()) & set(data[nb].tolist()))
            exp = sum(len(ua[l]) * len(ub.get(l, [])) for l in ua) / d_mlp
            ov_rows.append({"a": a, "b": b, "k": k, "overlap": obs, "frac_of_k": obs / k,
                            "expected_same_layer_counts": exp, "ratio": obs / exp if exp else np.nan})
    pd.DataFrame(ov_rows).to_csv(f"{stem}_overlap.csv", index=False)

    # AtP against actual patching: single neurons (fwd run, decisive tokens) and whole MLPs (component sweep)
    chk = []
    if ("fwd", "logit_diff") in tables:
        d, den, idx = tables[("fwd", "logit_diff")]
        actual = d.loc[idx["decisive"]].sum()
        for name, meta in spec.items():
            if meta.get("kind") == "single" and name in actual.index:
                chk.append({"check": name.rsplit("_", 1)[0], "name": name, "predicted_atp": meta["atp"],
                            "actual": float(actual[name])})
    sweep_csv = out / f"{pair}{args.tag}_{args.scope}_sweep.csv"
    if sweep_csv.exists() and "md_all" in rankings:
        sw = pd.read_csv(sweep_csv)
        sw = sw[(sw.metric == "logit_diff") & (sw.tokens == "decisive") & (sw.kind == "mlp")].set_index("layer")
        layer_sum = rankings["md_all"].sum(1)
        for layer, r in sw.iterrows():
            chk.append({"check": "mlp_layer", "name": f"L{layer}.MLP", "predicted_atp": float(layer_sum[layer]),
                        "actual": float(r.sum_delta)})
    chk = pd.DataFrame(chk)
    chk.to_csv(f"{stem}_atp_check.csv", index=False)

    # where the top neurons sit
    lay_rows = []
    for k in args.report_ks:
        if f"md_all_k{k}" in spec:
            for layer, units in unflat(data[f"md_all_k{k}"], d_mlp).items():
                lay_rows.append({"family": "md_all", "k": k, "layer": layer, "n": len(units)})
    pd.DataFrame(lay_rows).to_csv(f"{stem}_layers.csv", index=False)

    # printout
    pd.set_option("display.width", 200)
    show = curves[(curves.metric == "margin") & (curves.tokens == "decisive") & curves.family.isin(["md", "dn", "cd"])]
    cols = ["run", "family", "k", "in_sample", "held_out", "held_out_lo", "held_out_hi", "rand_mean", "rand_q975", "p_vs_random"]
    print(show[[c for c in cols if c in show.columns]].round(3).to_string(index=False))
    if len(chk):
        for name, g in chk.groupby("check"):
            if len(g) > 2:
                print(f"AtP vs actual [{name}]: Pearson {g.predicted_atp.corr(g.actual):.3f}, "
                      f"Spearman {g.predicted_atp.corr(g.actual, method='spearman'):.3f}, n = {len(g)}")
    ref = sets_tab[(sets_tab.metric == "margin") & (sets_tab.tokens == "decisive") &
                   sets_tab.patch.isin(["comp_top16", "mlp13_neurons+heads3", "heads3", "mlps"])]
    print(ref[["run", "patch", "recovery", "ci_low", "ci_high", "n_params"]].round(3).to_string(index=False))
    print(f"wrote {stem}_*.csv")


if __name__ == "__main__":
    main()
