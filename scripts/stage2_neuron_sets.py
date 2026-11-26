#!/usr/bin/env python
"""Neuron patch sets from the AtP scores (CPU).

Reads the per-problem scores of stage2_neuron_scores.py for the math pair (and, with --code-tag, the
CRUXEval pair) and writes one set file for stage2_patch.py --mode sets --sets <file>.npz.

Rankings: summed scores, signed, largest first, over all n_layers x d_mlp neurons.
  md / mc / mw  AtP on math tokens: decisive / both branches correct / both branches wrong
  dn            readout-free baseline: size of each neuron's contribution change (math traces)
  cd / cc / cw  AtP on CRUXEval tokens, same three token sets (with --code-tag)
Each ranking comes from all problems ("all") and from each half ("h1", "h2"; halves balanced within
benchmark, seeded), so recovery can be measured on the problems a ranking did not see (cross-fitting).

Sets (one batch row each):
  <rank>_<variant>_k<k>   top-k neurons, k in --ks
  rnd_<rank>_k<k>_<i>     as many neurons per layer as <rank>_all_k<k>, drawn uniformly from each layer's
                          other neurons (md: --n-random draws, cd: --n-random-code). Omitted if a layer
                          would need more than half of its neurons (a forced draw is not a control).
  one_top_<j> / one_rnd_<j> / one_neg_<j>  single neurons: j-th best by md_all, a random other neuron of
                          the same layer, j-th most negative (checks AtP against actual patching)
  all, mlps               all components / all 28 MLPs (denominators from the same run)
  comp_top16, heads3, mlp13_neurons+heads3, md_all_k<k>+heads3   the component-level top-16 set (from
                          --component-sets), its heads alone, its MLPs as neurons + its heads (must equal
                          comp_top16), top-k neurons + its heads
Writes <out>/neuron_sets.npz (+ .manifest.json), halves.json and rankings.npz (summed scores).

    python scripts/stage2_neuron_sets.py --code-tag _code
"""

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoConfig

from stage1.step3 import resolve_model
from stage2.neurons import bottom_k, matched_random, save_neuron_sets, split_halves, top_k, unflat
from stage2.patching import all_components
from stage2.runio import STAGE2_OUTPUT

KS = [2 ** i for i in range(4, 17)]  # 16 ... 65536
MATH_FAMILIES = {"md": "atp_decisive", "mc": "atp_both_correct", "mw": "atp_both_wrong", "dn": "dnorm"}
CODE_FAMILIES = {"cd": "atp_decisive", "cc": "atp_both_correct", "cw": "atp_both_wrong"}


def summed_scores(score_dir: Path, keys: dict[str, str], seed: int):
    """{family: {variant: summed [n_layers, d_mlp]}} for variants all / h1 / h2, and the halves."""
    files = sorted(f for f in score_dir.glob("*.npz") if not f.name.endswith(".tmp.npz"))
    if not files:
        raise FileNotFoundError(f"no scores in {score_dir}")
    pids = [str(np.load(f)["problem_id"]) for f in files]
    h1, h2 = split_halves(pids, seed)
    half_of = {p: "h1" for p in h1} | {p: "h2" for p in h2}
    sums: dict[str, dict[str, np.ndarray]] = {}
    for f, pid in zip(files, pids):
        data = np.load(f)
        for fam, key in keys.items():
            if key not in data:
                continue
            arr = data[key].astype(np.float64)
            fam_sums = sums.setdefault(fam, {"h1": np.zeros_like(arr), "h2": np.zeros_like(arr)})
            fam_sums[half_of[pid]] += arr
    for fam_sums in sums.values():
        fam_sums["all"] = fam_sums["h1"] + fam_sums["h2"]
    return sums, {"h1": h1, "h2": h2}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="base")
    parser.add_argument("--source", default="azr")
    parser.add_argument("--scope", default="decisive")
    parser.add_argument("--tag", default="", help="folder suffix of the math scores")
    parser.add_argument("--code-tag", help="folder suffix of the CRUXEval scores, e.g. _code")
    parser.add_argument("--ks", type=int, nargs="+", default=KS)
    parser.add_argument("--n-random", type=int, default=20)
    parser.add_argument("--n-random-code", type=int, default=10)
    parser.add_argument("--n-single", type=int, default=32)
    parser.add_argument("--combo-ks", type=int, nargs="+", default=[1024, 4096, 16384])
    parser.add_argument("--component-sets", help="component top-k JSON with a 'top16' entry (default: the "
                                                 "pair's outputs/stage2/sets/<pair>_<scope>_<scope>_topk_controls.json)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    label = lambda m: Path(m).name if "/" in m else m  # noqa: E731
    pair = f"{label(args.target)}_from_{label(args.source)}"
    root = STAGE2_OUTPUT / "neurons"
    out_dir = root / f"{pair}{args.tag}" / args.scope / "sets"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(resolve_model(args.target))
    n_layers, n_heads, d_mlp = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size

    sums, halves = summed_scores(root / f"{pair}{args.tag}" / args.scope / "scores", MATH_FAMILIES, args.seed)
    halves_out = {"math": halves}
    if args.code_tag:
        code_sums, code_halves = summed_scores(root / f"{pair}{args.code_tag}" / args.scope / "scores",
                                               CODE_FAMILIES, args.seed)
        sums |= code_sums
        halves_out["code"] = code_halves
    for fam_sums in sums.values():
        assert fam_sums["all"].shape == (n_layers, d_mlp)
    rankings = {f"{fam}_{var}": s for fam, fam_sums in sums.items() for var, s in fam_sums.items()}

    sets: dict[str, np.ndarray] = {}
    manifest: dict[str, dict] = {}

    def add(name, ids, **meta):
        ids = np.asarray(ids, np.int64)
        sets[name] = ids
        manifest[name] = {"n_neurons": int(len(ids)), **meta}

    # reference component sets first (denominators and the component-level result)
    comps = all_components(n_layers, n_heads)
    add("all", [], kind="component", components=[c.name for c in comps])
    add("mlps", [], kind="component", components=[c.name for c in comps if c.is_mlp])
    comp_file = Path(args.component_sets) if args.component_sets else \
        STAGE2_OUTPUT / "sets" / f"{pair}_{args.scope}_{args.scope}_topk_controls.json"
    heads = []
    if comp_file.exists():
        top16 = json.loads(comp_file.read_text())["top16"]
        heads = [c for c in top16 if not c.endswith(".MLP")]
        mlp_layers = [int(c.split(".")[0][1:]) for c in top16 if c.endswith(".MLP")]
        add("comp_top16", [], kind="component", components=sorted(top16))
        add("heads3", [], kind="component", components=heads)
        add("mlp13_neurons+heads3", [l * d_mlp + n for l in mlp_layers for n in range(d_mlp)],
            kind="combo", components=heads, note="must equal comp_top16")
    else:
        print(f"no component sets at {comp_file}: skipping the component-level reference sets")

    for fam, fam_sums in sums.items():
        for var in ("all", "h1", "h2"):
            for k in args.ks:
                add(f"{fam}_{var}_k{k}", top_k(fam_sums[var], k), kind="top", family=fam, variant=var, k=k)
    if heads:
        for k in args.combo_ks:
            add(f"md_all_k{k}+heads3", sets[f"md_all_k{k}"], kind="combo", components=heads,
                family="md", variant="all", k=k)

    rng = np.random.default_rng(args.seed)
    skipped = []
    for fam, n_draw in (("md", args.n_random), ("cd", args.n_random_code)):
        if fam not in sums:
            continue
        for k in args.ks:
            for i in range(n_draw):
                ids = matched_random(sets[f"{fam}_all_k{k}"], d_mlp, rng)
                if ids is None:
                    skipped.append(f"{fam} k={k}")
                    break
                add(f"rnd_{fam}_k{k}_{i}", ids, kind="random", family=fam, variant="all", k=k, draw=i)

    md = sums["md"]["all"].reshape(-1)
    order = np.argsort(-md, kind="stable")
    neg = bottom_k(sums["md"]["all"], args.n_single)
    for j in range(args.n_single):
        best = int(order[j])
        layer = best // d_mlp
        other = int(rng.choice(np.setdiff1d(np.arange(d_mlp), [best % d_mlp])))
        add(f"one_top_{j}", [best], kind="single", family="md", rank=j, atp=float(md[best]))
        add(f"one_rnd_{j}", [layer * d_mlp + other], kind="single", family="md", rank=j,
            atp=float(md[layer * d_mlp + other]))
    for j, nid in enumerate(neg[np.argsort(md[neg], kind="stable")]):
        add(f"one_neg_{j}", [int(nid)], kind="single", family="md", rank=j, atp=float(md[nid]))

    path = out_dir / "neuron_sets.npz"
    save_neuron_sets(path, sets, manifest)
    (out_dir / "halves.json").write_text(json.dumps(halves_out, indent=1) + "\n")
    np.savez_compressed(out_dir / "rankings.npz", **{k: v.astype(np.float32) for k, v in rankings.items()})

    print(f"wrote {len(sets)} sets ({sum(len(v) for v in sets.values()):,} neuron entries) to {path}")
    print(f"halves: math {len(halves['h1'])} / {len(halves['h2'])}"
          + (f", code {len(halves_out['code']['h1'])} / {len(halves_out['code']['h2'])}" if args.code_tag else ""))
    if skipped:
        print("random controls omitted (a layer would need > half its neurons):", ", ".join(skipped))
    for k in (256, 1024, 4096):
        if f"md_all_k{k}" in sets:
            per_layer = {l: len(u) for l, u in unflat(sets[f"md_all_k{k}"], d_mlp).items()}
            top_layers = sorted(per_layer.items(), key=lambda x: -x[1])[:8]
            share = md[sets[f"md_all_k{k}"]].sum() / md.sum()
            print(f"md_all top-{k}: AtP share of the summed score {share:.2f}; most neurons in layers "
                  + ", ".join(f"L{l}:{n}" for l, n in top_layers))
            h1, h2 = set(sets[f"md_h1_k{k}"].tolist()), set(sets[f"md_h2_k{k}"].tolist())
            print(f"   overlap of the h1 and h2 top-{k}: {len(h1 & h2)}")


if __name__ == "__main__":
    main()
