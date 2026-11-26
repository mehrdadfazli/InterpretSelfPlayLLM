#!/usr/bin/env python
"""What do high- vs low-scoring training samples say? Token enrichment in their responses (CPU).

For the attributed steps of a re-run, take the top and bottom FRAC of logged training samples by
normalized score (score / (response length x |mean advantage|)), decode their response tokens, and
rank tokens by the weighted log-odds ratio with an informative Dirichlet prior (Monroe et al. 2008),
top vs bottom, overall and per role (gen = proposer, pred = solver). Advantage sign matters: a
sample with negative advantage pushes its own tokens *down*, so tokens are also counted with the
sign of the advantage ("signed" view: tokens the update promotes).

Output: outputs/stage2/analysis/content_<run>.csv and a printed summary.

    python scripts/stage2_content.py --run-dir /scratch/$USER/azr_rerun/azr_coder3b_logged \
        --scores-dir outputs/stage2/attribution/azr_coder3b_logged_code3b_full --tokenizer base3b
"""

import argparse
import glob
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from stage1.config import STAGE1_OUTPUT
from stage1.step3 import resolve_model
from stage2.attribution import unpack_dump_row


def log_odds(a: Counter, b: Counter, prior: Counter, alpha0: float = 1000.0) -> pd.DataFrame:
    vocab = set(a) | set(b)
    na, nb, n0 = sum(a.values()), sum(b.values()), sum(prior.values())
    rows = []
    for w in vocab:
        aw = alpha0 * prior.get(w, 0) / n0 + 0.01
        ya, yb = a.get(w, 0), b.get(w, 0)
        d = np.log((ya + aw) / (na + alpha0 - ya - aw)) - np.log((yb + aw) / (nb + alpha0 - yb - aw))
        var = 1 / (ya + aw) + 1 / (yb + aw)
        rows.append({"token_id": w, "z": d / np.sqrt(var), "count_top": ya, "count_bottom": yb})
    return pd.DataFrame(rows).sort_values("z", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--tokenizer", default="base3b")
    ap.add_argument("--frac", type=float, default=0.05)
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--steps", nargs=2, type=int, metavar=("FIRST", "LAST"),
                    help="only samples logged in steps FIRST..LAST (inclusive); default all scored steps")
    ap.add_argument("--tag", default="", help="suffix for the output CSV, e.g. _steps131-200")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(resolve_model(a.tokenizer))
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.scores_dir}/scores_step*.parquet"))], ignore_index=True)
    if a.steps:
        d = d[(d.step >= a.steps[0]) & (d.step <= a.steps[1])]
    d = d[d.score.notna() & (d.score != 0)].copy()
    d["sn"] = d.score / (d.n_response.clip(lower=1) * d.adv_mean.abs().clip(lower=1e-3))
    d["role"] = d.data_source.str.split("_").str[0]
    n = int(len(d) * a.frac)
    top, bot = d.nlargest(n, "sn"), d.nsmallest(n, "sn")
    run = Path(a.run_dir)
    cache = {}

    def counts(rows: pd.DataFrame, signed: bool) -> Counter:
        c = Counter()
        for s, r, adv in zip(rows.step, rows.row, rows.adv_mean):
            if s not in cache:
                cache[s] = torch.load(run / "batch_dumps" / f"step_{s:05d}.pt", weights_only=False)
            ids, n_prompt, _ = unpack_dump_row(cache[s], int(r))
            resp = ids[n_prompt:].tolist()
            if signed and adv < 0:
                continue  # signed view: only samples whose update promotes their own tokens
            c.update(resp)
        return c

    out = []
    for view, signed in (("all", False), ("promoted", True)):
        for role in ("all", "gen", "pred"):
            t = top if role == "all" else top[top.role == role]
            b = bot if role == "all" else bot[bot.role == role]
            ct, cb = counts(t, signed), counts(b, signed)
            lo = log_odds(ct, cb, ct + cb)
            lo = lo[(lo.count_top + lo.count_bottom) >= a.min_count]
            lo["token"] = [repr(tok.decode([int(i)])) for i in lo.token_id]
            lo["view"], lo["role"] = view, role
            out.append(lo)
            if role == "all":
                print(f"[{view}] top {len(t)} vs bottom {len(b)} samples")
                print("  enriched in TOP:   ", ", ".join(f"{w} ({z:.0f})" for w, z in lo.head(25)[["token", "z"]].values))
                print("  enriched in BOTTOM:", ", ".join(f"{w} ({z:.0f})" for w, z in lo.tail(25)[::-1][["token", "z"]].values))
    res = pd.concat(out, ignore_index=True)
    path = STAGE1_OUTPUT.parent / "stage2" / "analysis" / f"content_{run.name}{a.tag}.csv"
    res.to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
