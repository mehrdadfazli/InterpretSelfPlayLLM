# Stage 2: what explains self-play's math gain, and how it differs from data post-training

Status: sections 1–3 are CPU analyses of Stage 1 and Stage 2 outputs (2026-11-26). Section 4's GPU
experiments ran on 2026-11-26/27 (jobs in `outputs/stage2/logs/jobs.txt`); the predictions in 4a–4c were
written before the runs and are kept as written, with the results in "Results" below them.

Models: Qwen2.5-Coder-7B (base), AZR-Coder-7B (self-play, no external data), AceCoder-7B (RL on
external coding problems with test-case rewards); math benchmarks GSM8K, MATH-500, Minerva,
OlympiadBench under the shared qwen-boxed prompt (Stage 1).

## 1. Two different gains: finishing, and getting it right

Stage 1 sampled 16 answers per problem for all 1,383 discovery problems (T = 0.6, 8,192 tokens;
`outputs/stage1/phat_qwenboxed.csv`). Each answer is correct, wrong (a final answer that is wrong),
no answer (no extractable final answer) or truncated (cut off at the token limit). Change in the share
of all answers, relative to the base:

| | correct | wrong | no answer | truncated |
|---|---|---|---|---|
| AZR − base | **+12.3** | **−6.2** | −2.0 | −4.1 |
| AceCoder − base | +7.6 | −1.0 | −2.2 | −4.4 |
| AZR − AceCoder | +5.1 | −5.2 | +0.2 | +0.3 |

- **A shared "finishing" gain of about 6 points**: both RL models cure the base's tendency to ramble
  without concluding (base mean length 570–1,620 tokens per benchmark vs 240–1,070 for the RL
  models; base truncation 4–14%).
- **A self-play-specific "correctness" gain**: AZR turns wrong final answers into right ones
  (−6.2 points wrong), AceCoder barely does (−1.0). **All of AZR's advantage over AceCoder (+5.1) is
  this correctness gain**; their finishing gains are the same.
- Per benchmark the pattern holds: AZR's wrong-answer share falls by 5.0 (GSM8K), 14.2 (MATH-500)
  and 6.2 (OlympiadBench) points, AceCoder's by 2.0, 4.4 and 0.0; on Minerva both mostly fix
  truncation (−11.1 and −12.7).

## 2. Where the gain lands: problems the base can already sometimes solve

| base solve rate (16 samples) | problems | base | AZR | AceCoder | AZR gain | AceCoder gain | share of AZR's total gain |
|---|---|---|---|---|---|---|---|
| 0 | 296 | 0.000 | 0.070 | 0.037 | +0.070 | +0.037 | 13% |
| (0, 0.25] | 196 | 0.145 | 0.379 | 0.234 | **+0.234** | +0.090 | 30% |
| (0.25, 0.5] | 131 | 0.411 | 0.654 | 0.550 | **+0.243** | +0.139 | 21% |
| (0.5, 0.75] | 178 | 0.674 | 0.874 | 0.800 | +0.200 | +0.125 | 23% |
| (0.75, 1) | 337 | 0.897 | 0.967 | 0.950 | +0.071 | +0.054 | 15% |
| 1 | 245 | 1.000 | 0.989 | 0.990 | −0.011 | −0.010 | −2% |

87% of AZR's gain is on problems the base solves at least once in 16 samples: self-play mostly
makes latent ability reliable. Its edge over AceCoder is largest where the base rarely succeeds (base
solve rate up to 0.25: +0.23 vs +0.09), and on the problems the base never solves AZR still gains
twice as much (+0.070 vs +0.037).

## 3. The localized mechanism targets the correctness gain

The 126 decisive tokens (Stage 1) were chosen where the base's greedy continuation from its own token
ends with a wrong answer and from AZR's token with a correct one. In the sampled check (8 continuations
per branch, `sampled_effect/results.jsonl`), AZR's token changes correctness, not finishing:

| continuing from | correct | wrong | no answer | truncated |
|---|---|---|---|---|
| AZR's token | 0.655 | 0.318 | 0.005 | 0.022 |
| the base's token | 0.460 | 0.509 | 0.010 | 0.021 |

By token kind, the largest swing is at the LaTeX-delimiter tokens (" \\(" vs " $"): correct 0.42 →
0.69, wrong 0.54 → 0.28. So the mechanism localized in Stage 2 (16 components; ~1–4k MLP neurons,
[stage2_neurons.md](stage2_neurons.md)) and attributed to training data
([stage2_origins.md](stage2_origins.md)) is the self-play-specific part of the gain, and part of it
sits at a formatting choice that changes how the base's own continuation goes.

**The delimiter marks a better solution mode within a model's own samples (3B, observational).** The
3B pair's Stage 1 samples are on disk (`samples_qwenboxed/{base3b,azr3b}/results.jsonl`, 16 per
problem, 1,383 problems). Among samples that write inline math with only " \\(" or only " $", on the
same problem (problems where both occur among the 16; Mantel–Haenszel over problems):

| model | problems | odds ratio for a correct answer, \\( vs $ | sign test (problems favouring \\( vs $) | without truncated samples |
|---|---|---|---|---|
| Qwen2.5-Coder-3B | 536 | 3.1 | 161 vs 72, p = 5 × 10⁻⁹ | 2.9 |
| AZR-Coder-3B | 526 | 3.8 | 169 vs 80, p = 2 × 10⁻⁸ | 3.6 |

Pooled over styled samples the $-only ones are also more often truncated (7.3% vs 1.2% for the 3B
base) and unanswered (2.2% vs 0.1%), but the odds ratio stays near 3 without truncated samples, so it
is mostly about right vs wrong answers. And at 3B, **self-play did not shift the style** (samples using
" \\(": base 10.1%, AZR 10.7%; using " $": 58.6% vs 57.6%) **and did not improve math** (0.481 vs
0.490). At 7B, AZR's own continuations favour " \\(" (Stage 1) and the re-run's math readout moves
first at exactly these tokens ([stage2_origins.md](stage2_origins.md)). This is observational: the
delimiter may only mark a solution path that is better for other reasons. 4a tests it causally.

## 4. Causal tests on accuracy

All evaluations: held-out split (1,383 problems, not used for any selection), greedy, 4,096 tokens,
outputs stored per problem with style counts (`scripts/stage2_eval_math.py`; results in
`outputs/stage2/eval/<tag>/`), so every comparison is paired by problem (McNemar).

**4a. Format as a mode switch.** `--ban dollar` forbids every token containing "$" in the base's
output (forcing other math delimiters, AZR's " \\(" included); `--ban paren` forbids " \\(" / " \\)"
in AZR's output. Prediction if the delimiter is a cause and not just a marker: the base's accuracy
rises and its wrong-answer share falls with `$` banned; AZR's accuracy falls with `\\(` banned.
Banning tokens is disruptive, so a drop alone is weak evidence and a rise strong evidence.

**4b. Weight grafts** (`scripts/stage2_graft.py`, checkpoints in `/scratch/bwei2/grafts/`): base with
AZR's 13 localized MLPs (layers 12–14, 16–25, with their pre-MLP norms), the same plus the 3 heads, AZR's
top-4,096 neurons (the neuron ranking `md_all`), all 28 MLPs, all attention; AZR with the base's 13 MLPs
(reverse); and a control with AZR's MLPs in 13 other layers (0–11, 26). Prediction if the localized
weights carry the gain: base + AZR MLP13 recovers most of AZR's correctness gain, the control much
less, the reverse graft removes much of AZR's.

**4c. The re-run on the same evaluation** (steps 100 and 200), with the same failure breakdown, to
see whether the 7B self-play re-run gains in correctness, finishing or both.

### Results (runs of 2026-11-26/27)

Held-out split, 1,383 problems, greedy. Accuracy in %, differences in percentage points with a paired
bootstrap 95% CI, gained / lost = problems that flip to correct / to wrong, p = McNemar mid-p. From
`outputs/stage2/analysis/eval_heldout_paired.csv` (`scripts/stage2_eval_analyze.py`); the run summary
is `outputs/stage2/eval/summary.jsonl`.

| model | accuracy | compared with | difference | gained / lost | p | share of the base → AZR gap |
|---|---|---|---|---|---|---|
| base | 56.1 | | | | | |
| AZR (released) | 66.0 | base | +9.9 [7.8, 12.0] | 188 / 51 | 8 × 10⁻²⁰ | 100% |
| AceCoder | 61.5 | base | +5.4 [3.4, 7.4] | 139 / 65 | 2 × 10⁻⁷ | 54% |
| base, `$` banned | 59.6 | base | +3.5 [1.8, 5.2] | 97 / 49 | 7 × 10⁻⁵ | 35% |
| AZR, `\(` banned | 64.5 | AZR | −1.5 [−2.9, −0.1] | 36 / 57 | 0.030 | |
| base + AZR's 13 localized MLPs | 58.7 | base | +2.6 [0.8, 4.4] | 97 / 61 | 0.004 | 26% |
| base + AZR's 13 MLPs + 3 heads | 59.5 | base | +3.4 [1.5, 5.3] | 111 / 64 | 4 × 10⁻⁴ | 34% |
| base + AZR's top-4,096 neurons | 57.1 | base | +1.0 [−0.3, 2.3] | 50 / 36 | 0.13 | 10% |
| base + AZR's MLPs in 13 other layers (control) | 59.9 | base | +3.8 [2.0, 5.5] | 104 / 52 | 3 × 10⁻⁵ | 38% |
| base + all 28 AZR MLPs | 65.4 | base | +9.3 [7.3, 11.4] | 178 / 49 | 1 × 10⁻¹⁸ | 94% |
| base + all AZR attention | 58.9 | base | +2.8 [1.1, 4.6] | 94 / 55 | 0.001 | 28% |
| AZR + the base's 13 MLPs (reverse) | 64.2 | AZR | −1.8 [−3.6, −0.1] | 67 / 92 | 0.048 | |
| re-run, step 100 | 59.4 | base | +3.3 [1.4, 5.1] | 105 / 60 | 4 × 10⁻⁴ | 33% |
| re-run, step 200 | 64.6 | base | +8.5 [6.4, 10.6] | 177 / 60 | 9 × 10⁻¹⁵ | 85% |

- **4a, as predicted.** Banning `$` raises the base's accuracy by 3.5 points and banning `\(` lowers
  AZR's by 1.5.
- **4b, not as predicted.** The 13 localized MLPs carry 26% of the accuracy gap, no more than AZR's
  MLPs in 13 other layers (38%; localized minus control −1.2 [−2.8, 0.4], p = 0.17), and the reverse
  graft costs AZR 1.8 points. All 28 MLPs together carry 94% and are not distinguishable from AZR
  itself (−0.6 [−2.2, 1.1], p = 0.50). The components that carry the readout at the 126 decisive
  tokens are therefore not where most of the held-out accuracy gain sits: most of it appears only
  when the MLPs of all layers are grafted together.
- **4c.** The re-run reaches 85% of the gap by step 200 and is not distinguishable from the released
  AZR on this split (−1.4 [−3.3, 0.4], p = 0.13).
