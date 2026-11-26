#!/usr/bin/env python
"""Neuron level: does ordinary code RL (AceCoder) move the same neurons as AZR? (CPU)

Reads AZR's neuron sets (stage2_neuron_sets.py) patched from AZR into the base (<target>_from_<ref>)
and from AceCoder into the base (<target>_from_<source>; slurm STAGE=neurons_ace), plus AceCoder's
own AtP scores. Reports, on the decisive math tokens:

  ace_share_of_azr   AceCoder's version of AZR's top-k neurons, as a share of AZR's all-component
                     effect: sum dm(base <- AceCoder, set) / sum dm(base <- AZR, all)
  azr_share          the same with AZR as source (the neuron-level sufficiency curve)
  ratio              ace_share_of_azr / azr_share: how much of AZR's change at these neurons AceCoder
                     reproduces. Compare with the all-component ratio (about 0.25 in margin at the
                     component level): equal means the same neurons at AceCoder's lower strength,
                     much lower means AZR-specific neurons.
Top-k sets are cross-fitted as in stage2_neuron_analyze.py (each problem gets the set ranked on the
other half of the problems) for both sources, with problem-bootstrap CIs. Also: overlap of AceCoder's
own top-k (by its AtP on decisive tokens) with AZR's, against random lists with the same counts per
layer, and the correlation of the two AtP maps over all neurons.

Writes outputs/stage2/analysis/neurons_<target>_from_<source>_<scope>_vs_<ref>.csv and _overlap.csv.

    python scripts/stage2_neuron_acecoder.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from transformers import AutoConfig

from stage1.step3 import DIVERGENCE_PATH, resolve_model
from stage2.analysis import deltas, load_run
from stage2.neurons import top_k, unflat
from stage2.runio import STAGE2_OUTPUT, token_index


def decisive_sums(run_dir: Path, div_path: Path, metric: str) -> pd.DataFrame:
    run = load_run(run_dir)
    d = deltas(run[run.patch != "source_clean"], metric)
    idx = token_index(div_path, d.index)["decisive"]
    return d.loc[idx].groupby(level="problem_id").sum()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="base")
    parser.add_argument("--source", default="acecoder")
    parser.add_argument("--ref", default="azr", help="the source the neuron sets were ranked for")
    parser.add_argument("--scope", default="decisive")
    parser.add_argument("--div", default=str(DIVERGENCE_PATH))
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    label = lambda m: Path(m).name if "/" in m else m  # noqa: E731
    tgt, src, ref = label(args.target), label(args.source), label(args.ref)
    sets_dir = STAGE2_OUTPUT / "neurons" / f"{tgt}_from_{ref}" / args.scope / "sets"
    spec = json.loads((sets_dir / "neuron_sets.manifest.json").read_text())["sets"]
    halves = json.loads((sets_dir / "halves.json").read_text())["math"]
    other = {p: "h2" for p in halves["h1"]} | {p: "h1" for p in halves["h2"]}
    ks = sorted({m["k"] for m in spec.values() if m.get("kind") == "top" and m["family"] == "md"})
    out = STAGE2_OUTPUT / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"neurons_{tgt}_from_{src}_{args.scope}_vs_{ref}"
    d_model = AutoConfig.from_pretrained(resolve_model(args.target)).hidden_size

    rows = []
    for metric in ("margin", "logit_diff"):
        S_ref = decisive_sums(STAGE2_OUTPUT / f"{tgt}_from_{ref}" / args.scope / "neuron_sets", Path(args.div), metric)
        S_src = decisive_sums(STAGE2_OUTPUT / f"{tgt}_from_{src}" / args.scope / "neuron_sets", Path(args.div), metric)
        probs = [p for p in S_ref.index if p in S_src.index and p in other]
        den = S_ref.loc[probs, "all"].to_numpy()
        rng = np.random.default_rng(0)
        W = rng.multinomial(len(probs), np.full(len(probs), 1 / len(probs)), size=args.n_boot)

        def share(num):
            boot = (W @ num) / (W @ den)
            return num.sum() / den.sum(), np.quantile(boot, 0.025), np.quantile(boot, 0.975)

        def ratio(num_a, num_b):
            boot = (W @ num_a) / (W @ num_b)
            return num_a.sum() / num_b.sum(), np.quantile(boot, 0.025), np.quantile(boot, 0.975)

        for name in ("all", "mlps", "comp_top16", "heads3"):
            if name in S_src.columns:
                a, b = S_src.loc[probs, name].to_numpy(), S_ref.loc[probs, name].to_numpy()
                rows.append({"metric": metric, "set": name, "k": np.nan,
                             **dict(zip(("ace_share_of_azr", "ace_lo", "ace_hi"), share(a))),
                             **dict(zip(("azr_share", "azr_lo", "azr_hi"), share(b))),
                             **dict(zip(("ratio", "ratio_lo", "ratio_hi"), ratio(a, b)))})
        for k in ks:
            cols = {p: f"md_{other[p]}_k{k}" for p in probs}
            a = np.array([S_src.at[p, cols[p]] for p in probs])
            b = np.array([S_ref.at[p, cols[p]] for p in probs])
            rand = [c for c in S_src.columns if c.startswith(f"rnd_md_k{k}_")]
            ra = S_src.loc[probs, rand].sum().to_numpy() / den.sum() if rand else np.array([np.nan])
            rows.append({"metric": metric, "set": "md top-k (held-out)", "k": k, "n_params": spec[f"md_all_k{k}"]["n_neurons"] * 3 * d_model,
                         **dict(zip(("ace_share_of_azr", "ace_lo", "ace_hi"), share(a))),
                         **dict(zip(("azr_share", "azr_lo", "azr_hi"), share(b))),
                         **dict(zip(("ratio", "ratio_lo", "ratio_hi"), ratio(a, b))),
                         "ace_random_mean": float(np.mean(ra)), "ace_random_max": float(np.max(ra))})
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{stem}.csv", index=False)

    # AceCoder's own ranking vs AZR's
    score_dir = STAGE2_OUTPUT / "neurons" / f"{tgt}_from_{src}" / args.scope / "scores"
    files = sorted(f for f in score_dir.glob("*.npz") if not f.name.endswith(".tmp.npz"))
    ace = sum(np.load(f)["atp_decisive"].astype(np.float64) for f in files)
    azr = np.load(sets_dir / "rankings.npz")["md_all"].astype(np.float64)
    d_mlp = azr.shape[1]
    ov = []
    for k in (256, 1024, 4096, 16384):
        a_ids, z_ids = top_k(ace, k), top_k(azr, k)
        ua, uz = unflat(a_ids, d_mlp), unflat(z_ids, d_mlp)
        exp = sum(len(ua[l]) * len(uz.get(l, [])) for l in ua) / d_mlp
        obs = len(set(a_ids.tolist()) & set(z_ids.tolist()))
        ov.append({"k": k, "overlap": obs, "frac_of_k": obs / k, "expected_same_layer_counts": exp,
                   "ratio": obs / exp if exp else np.nan})
    ov = pd.DataFrame(ov)
    ov["pearson_all_neurons"] = np.corrcoef(ace.ravel(), azr.ravel())[0, 1]
    ov["ace_atp_total_over_azr_atp_total"] = ace.sum() / azr.sum()
    ov.to_csv(f"{stem}_overlap.csv", index=False)

    pd.set_option("display.width", 200)
    print(tab[tab.metric == "margin"].round(3).to_string(index=False))
    print(ov.round(3).to_string(index=False))
    print(f"wrote {stem}.csv, {stem}_overlap.csv")


if __name__ == "__main__":
    main()
