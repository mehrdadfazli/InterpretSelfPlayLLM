#!/usr/bin/env python
"""Per-sample features of every logged rollout of a re-run, joined to its attribution score (CPU).

One row per logged rollout (step, row): task, reward, advantage, lengths, the attribution score and
the per-token content alignment

  c = score / (adv_mean * n_response)

The score of a rollout is adv * sum_t <grad F, grad log pi(y_t)> (the advantage is constant over a
response in this run), so c is the mean per-token alignment of the rollout's own tokens with the
math target: c > 0 means "reinforcing this response would raise F", whatever reward it got. The
score factors exactly as adv * n_response * c.

Text features (counts in the decoded response; the program is the prompt's code snippet for
pred_code_i / pred_code_o / gen_code_f and the response's last python block for pred_code_f /
gen_code_i / gen_code_o, i.e. wherever that task's program is written):
  style    latex_inline (\\( ), latex_display (\\[ ), dollar ($ outside $$), dollar2 ($$), bold (**),
           backtick (inline `...`, fences excluded), fence (```), step_lines ("Step N"), numbered_lines,
           bullet_lines, header_lines
  words    w_i ("I"), w_we, w_lets ("let's" / "let me"), w_determine, w_find, w_solve, w_consider,
           w_verify ("verify" / "check"), w_therefore, w_code_snippet
  numbers  digits, arith_exprs ("3 + 4", "2 * 5", ...), equals
  program  prog_len, prog_arith (+ - * / % // ** and augmented forms), prog_str (string methods, ord,
           chr, str(), slicing of strings is not detected), prog_dict, prog_sum (sum / math.),
           prog_sort, prog_loop
  lexical  tok_azr, tok_base: occurrences of the token ids AZR / the base prefer at the 126 decisive
           tokens (ids in both sets are dropped), e.g. " \\(" vs " $", " determine" vs " find"

Output: outputs/stage2/analysis/sample_features_<run>.parquet (git-ignored; regenerate with this
script).

    python scripts/stage2_sample_features.py --run-dir /scratch/$USER/azr_rerun/azr_coder7b_logged \
        --scores-dir outputs/stage2/attribution/azr_coder7b_logged_math7b --workers 8
"""

import argparse
import glob
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stage1.config import STAGE1_OUTPUT
from stage1.step3 import DIVERGENCE_PATH, resolve_model
from stage2.attribution import unpack_dump_row

STYLE = {
    "latex_inline": r"\\\(",
    "latex_display": r"\\\[",
    "dollar": r"(?<!\$)\$(?!\$)",
    "dollar2": r"\$\$",
    "bold": r"\*\*",
    "backtick": r"(?<!`)`(?!`)",
    "fence": r"```",
    "step_lines": r"(?m)^\s*(?:\*\*)?Step \d",
    "numbered_lines": r"(?m)^\s*\d+\.\s",
    "bullet_lines": r"(?m)^\s*[-*]\s",
    "header_lines": r"(?m)^\s*#+\s",
}
WORDS = {
    "w_i": r"\bI\b",
    "w_we": r"(?i)\bwe\b",
    "w_lets": r"(?i)\blet(?:'s| me| us)\b",
    "w_determine": r"(?i)\bdetermin",
    "w_find": r"(?i)\bfind\b",
    "w_solve": r"(?i)\bsolv",
    "w_consider": r"(?i)\bconsider",
    "w_verify": r"(?i)\b(?:verif|check)",
    "w_therefore": r"(?i)\b(?:therefore|thus|hence)\b",
    "w_code_snippet": r"(?i)\bcode snippet\b",
}
NUMS = {
    "digits": r"\d",
    "arith_exprs": r"\d\s*[\+\-\*/×]\s*\d",
    "equals": r"(?<![=!<>])=(?!=)",
}
PROG = {
    "prog_arith": r"(?<![\*/])(?:\*\*|//|[\+\-\*/%])=?",
    "prog_str": r"\.(?:join|split|replace|upper|lower|strip|isdigit|isalpha|isupper|islower|startswith|endswith|find|count)\(|\bord\(|\bchr\(|\bstr\(",
    "prog_dict": r"\bdict\(|\{[^{}\n]*:[^{}\n]*\}|\.items\(|\.keys\(|\.values\(|\.get\(",
    "prog_sum": r"\bsum\(|\bmath\.",
    "prog_sort": r"\bsorted\(|\.sort\(",
    "prog_loop": r"\bfor\b|\bwhile\b",
}
CODE_BLOCK = re.compile(r"```python\n(.*?)```", re.S)


def lexicon(tok) -> tuple[set[int], set[int]]:
    d = pd.read_parquet(DIVERGENCE_PATH)
    d = d[d.decisive]
    a, b = set(d.y_t.astype(int)), set(d.base_token.astype(int))
    return a - b, b - a


def count_all(text: str, pats: dict[str, str]) -> dict[str, int]:
    return {k: len(re.findall(p, text)) for k, p in pats.items()}


def one_step(s: int, run: str, tok_name: str, azr_ids: set[int], base_ids: set[int]) -> pd.DataFrame:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_name)
    d = torch.load(Path(run) / "batch_dumps" / f"step_{s:05d}.pt", weights_only=False)
    t, nt = d["tensors"], d["non_tensor"]
    azr_t = torch.tensor(sorted(azr_ids))
    base_t = torch.tensor(sorted(base_ids))
    rows = []
    for i in range(t["responses"].shape[0]):
        ids, n_prompt, adv = unpack_dump_row(d, i)
        resp_ids = ids[n_prompt:]
        text = tok.decode(resp_ids)
        ds = nt["data_source"][i]
        if ds in ("pred_code_i", "pred_code_o", "gen_code_f"):  # the program is given in the prompt
            prompt = tok.decode(ids[:n_prompt])
            tail = prompt.split("# Code Snippet")[-1]
            m = CODE_BLOCK.findall(tail) or CODE_BLOCK.findall(prompt)
            prog = m[0] if "# Code Snippet" in prompt and m else (m[-1] if m else "")
        else:  # pred_code_f, gen_code_i, gen_code_o write the program in the response
            m = CODE_BLOCK.findall(text)
            prog = m[-1] if m else ""
        rec = {"step": s, "row": i, "data_source": ds, "role": ds.split("_")[0], "task": ds.split("_")[-1],
               "n_prompt": n_prompt, "n_response": int(resp_ids.numel()),
               "adv_mean": float(adv.float().mean()) if adv.numel() else 0.0,
               "reward": float(t["token_level_scores"][i].float().sum()),
               "think_chars": len(text.split("</think>")[0]), "prog_len": len(prog),
               "tok_azr": int(torch.isin(resp_ids, azr_t).sum()), "tok_base": int(torch.isin(resp_ids, base_t).sum())}
        rec.update(count_all(text, STYLE))
        rec.update(count_all(text, WORDS))
        rec.update(count_all(text, NUMS))
        rec.update(count_all(prog, PROG))
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--tokenizer", default="base")
    ap.add_argument("--steps", type=int, nargs=2, default=[1, 200])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    run = Path(a.run_dir)
    tok_name = resolve_model(a.tokenizer)
    from transformers import AutoTokenizer
    azr_ids, base_ids = lexicon(AutoTokenizer.from_pretrained(tok_name))
    steps = [s for s in range(a.steps[0], a.steps[1] + 1) if (run / "batch_dumps" / f"step_{s:05d}.pt").exists()]
    fn = partial(one_step, run=str(run), tok_name=tok_name, azr_ids=azr_ids, base_ids=base_ids)
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(fn, steps))
    f = pd.concat(parts, ignore_index=True)
    sc = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{a.scores_dir}/scores_step*.parquet"))],
                   ignore_index=True)[["step", "row", "checkpoint", "score"]]
    f = f.merge(sc, on=["step", "row"], how="left")
    ok = f.score.notna() & (f.adv_mean != 0) & (f.n_response > 0)
    f["c"] = np.where(ok, f.score / (f.adv_mean * f.n_response.clip(lower=1)), np.nan)
    f["outcome"] = np.select([f.reward >= 1.0, f.reward == -0.5, f.reward == -1.0], ["correct", "wrong", "format"],
                             default="other")
    f.loc[f.role == "gen", "outcome"] = np.where(f.loc[f.role == "gen", "reward"] < 0, "format", "valid")
    out = STAGE1_OUTPUT.parent / "stage2" / "analysis" / f"sample_features_{run.name}.parquet"
    f.to_parquet(out, index=False)
    print(f"wrote {out}: {len(f)} rows, {int(ok.sum())} with c; lexicon {len(azr_ids)} AZR / {len(base_ids)} base ids")


if __name__ == "__main__":
    main()
