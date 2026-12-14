# Stage 2: training origins of the math mechanism — when, which samples, which pattern

Status (2026-11-26 evening): done except the token-mask round (section 5, jobs 3936267 / 3936268,
queued for A100-80GB). Numbers are from the 7B re-run (`azr_coder7b_logged`, steps 1–200) and its
attribution scores (`attribution/azr_coder7b_logged_math7b/`). Figure: `paper/fig_origins.pdf`.

**In one paragraph.** The math readout starts to move around step 70 (pooled onset step 80, 95% CI
70–110), led by AZR's LaTeX delimiter (" \\(" over the base's " $"; onset step 70, the fastest
riser), while the solver's own responses contain almost no LaTeX until step 100. The push comes from
the solver's answers, not the proposer's: input prediction (abduction) carries 71% of the first-order
push in steps 71–130, and all three solver tasks share it later. Because the run normalizes
advantages per task, a task acts only through the contrast between its rewarded and penalized
answers. What separates the answers that push math up is presentation, not program content. They lay
out concrete values in inline code and list structure (later also bold and LaTeX). What the task's
program computes is unrelated. Causally, among correct answers matched on task, length and training
step, those without inline code or lists move F far less than random correct answers (k = 80: +0.04
and +0.13 vs +0.23; k = 150: −0.01 and −0.02 vs +0.03, list-rich +0.13). Deleting or replacing the
backticks or list markers in pattern-rich answers removes their effect. A token-mask round that leaves
the text untouched is queued to rule out an editing artifact. Which policy wrote a sample matters
too: correct answers logged before the checkpoint pull F down, those logged after push it up.
Limits: the retraining touches only the 16 components, each hi/lo set is one draw, and F is a
token-preference readout; greedy math accuracy moved late and is noisy (0.57 → 0.63 at step 200).

The question: during AZR self-play, **when** does the model start to move toward AZR's math behaviour,
**because of which samples or kinds of samples**, and is it **a pattern in the data** that explains it,
or something else (reward, task volume, program content)?

Readout F throughout: the mean logit difference of AZR's token over the base's token at the 126
decisive math tokens (Stage 1), read from each checkpoint's own forward pass on fixed traces.

## Tools added for this question

| script | what it does | output |
|---|---|---|
| `scripts/stage2_sample_features.py` (CPU) | per logged rollout: task, outcome, reward, advantage, length, the attribution score, the content alignment c = score / (adv × n), and response features (inline-code backticks, list lines, bold, LaTeX, narration words, arithmetic, program operations, overlap with the decisive tokens) | `analysis/sample_features_<run>.parquet` (git-ignored, 76,800 rows) |
| `scripts/stage2_push_decomposition.py` (CPU) | splits each step's summed score (its first-order push on F) by task and outcome; feature correlations with c within task and step; style rates over training | `analysis/push_<run>_{outcomes,features,style}.csv` |
| `scripts/stage2_token_dynamics.py` (1 GPU) | per-token readout at base, released AZR and every kept checkpoint | `dynamics/tokens.parquet` |
| `scripts/stage2_token_dynamics_analyze.py` (CPU) | per token category (LaTeX delimiter / layout / word / number): gap closed per checkpoint and an onset breakpoint with a bootstrap interval | `analysis/token_dynamics_<run>{,_onsets}.csv` |
| `scripts/stage2_pattern_sets.py` (CPU) + `stage2_counterfactual.py --select-file` | the pattern counterfactuals: retrain from θ_k on hand-picked logged rollouts, optionally with edited text or overridden advantages; F reported per token category (`--probe-group-col category`) | `sets/pattern_k<k>.json`, `counterfactual/azr_coder7b_logged/results.jsonl` |

Token categories (`sets/divergence_tokens_with_category.parquet`): of the 126 decisive tokens, 38 are
LaTeX-delimiter choices (20 of them " \\(" for AZR vs " $" for the base), 28 layout (" **" bold, colons,
paragraph breaks), 56 word choices (" determine" vs " find", " the" vs " this", ...), 4 numbers. The
sampled effect (Stage 2 step 1: how often the base ends correct when continuing from AZR's token vs
its own) is largest for the LaTeX tokens: +0.27 (0.69 vs 0.42), layout +0.15, words +0.15.

## 1. The rollout score factors into reward × length × content

A rollout's score is adv_i × Σ_t ⟨∇F, ∇log π(y_t)⟩, and in this run the advantage is constant over a
response (REINFORCE++ with an outcome reward, γ = 1), so

    score_i = adv_i × n_i × c_i,

with c_i the mean per-token alignment of the rollout's own tokens with ∇F. c_i > 0 means "reinforcing
this response raises F", whatever reward it got.

The run whitens advantages over the response tokens of each task's batch separately (verl's REINFORCE++
inside AZR's per-task `_compute_batch`; checked in the dumps: Σ_i n_i adv_i = 0 per task and step to
3 × 10⁻⁴ relative). So a task's summed score is a pure token-weighted contrast,

    Σ_i score_i = Σ_i n_i adv_i (c_i − c̄),   c̄ = the token-weighted mean c of that task and step:

**a task moves F only through the difference between its rewarded and its penalized responses; how
many rollouts it has, or how well it does on average, does not enter.** For the solver tasks the
advantage is a function of the outcome (correct, reward 1; wrong answer, −0.5; format failure, −1), so
the contrast splits exactly into per-outcome contributions.

## 2. Which samples push F (first order, all 76,672 scored rollouts)

Contribution to the window's summed score (`analysis/push_azr_coder7b_logged_outcomes.csv`):

| task, outcome | steps 1–70 | steps 71–130 | steps 131–200 |
|---|---|---|---|
| abduction (pred_code_i), correct | +17k | **+413k (41%)** | +290k (30%) |
| abduction, format failure | −11k | **+214k (21%)** | +177k (18%) |
| abduction, wrong | +35k | +89k (9%) | +19k (2%) |
| deduction (pred_code_o), correct | +17k | +87k (9%) | +117k (12%) |
| deduction, wrong | −10k | +97k (10%) | +152k (16%) |
| induction (pred_code_f), correct / wrong | −2k / 0k | +6k / +16k | +59k / +86k (6% / 9%) |
| proposer tasks (gen_code_*), all | −31k | +78k (8%) | +66k (7%) |
| total | +32k | +1,012k | +973k |

- Steps 1–70 have no net push (F dips and stays flat there).
- In the rise (steps 71–130), **71% of the push comes from the solver's abduction rollouts**: rewarding
  correct ones (41%) and penalizing two kinds of failures — long malformed responses (21%) and wrong
  answers (9%). The malformed ones are trial-and-error loops: the model guesses an input, computes, finds
  a mismatch and retries, often repeating the same lines until it is cut off (88 rollouts in steps
  71–130, 4,000 tokens on average; under 3% of abduction rollouts but 18% of its tokens).
  These shares are relative to each task's average token (the formula above); they say which outcome
  groups differ from the average, not what training on one group alone would do. Penalizing the loops
  alone does not raise F (section 5).
- In steps 131–200 the push spreads over the three solver tasks (abduction 50%, deduction 28%,
  induction 15%); the proposer tasks stay below 10% in every window.
- Every correct-vs-failed contrast has the same sign: in the rise, correct solver responses are more
  aligned with F than their task's average, failed ones less.

The causal versions of this (top-scored and task-type counterfactuals at eight checkpoints) are in
[stage2.md](stage2.md); they agree: abduction batches beat mixed batches at k = 70, 80 and 120, and not
later.

## 3. What makes a response aligned: presentation, not program content

Spearman correlation of each feature (per 100 tokens) with c, z-scored within task and step (this
removes the checkpoint's overall level and the drift between the ten steps scored at one checkpoint),
**correct solver responses only** (so the reward is held fixed; 1,465–3,012 responses per cell;
`analysis/push_azr_coder7b_logged_features.csv`):

| feature | steps 1–70 (f / i / o) | steps 71–130 | steps 131–200 |
|---|---|---|---|
| inline-code backticks | 0.27 / 0.50 / 0.53 | 0.20 / 0.22 / 0.26 | 0.08 / 0.01 / 0.05 |
| numbered lines | 0.28 / 0.20 / 0.20 | 0.22 / 0.15 / 0.02 | 0.10 / 0.07 / −0.12 |
| bulleted lines | 0.18 / 0.13 / 0.16 | 0.08 / 0.13 / 0.13 | 0.08 / 0.13 / 0.18 |
| bold (**) | −0.04 / 0.06 / 0.05 | 0.04 / 0.04 / 0.08 | 0.12 / 0.13 / 0.31 |
| LaTeX \\( | 0.02 / 0.05 / – | 0.12 / 0.15 / 0.08 | 0.11 / 0.11 / 0.15 |
| "therefore / thus / hence" | 0.00 / 0.12 / 0.09 | 0.05 / 0.10 / 0.13 | 0.01 / 0.06 / 0.06 |
| "determine" | −0.02 / 0.09 / 0.03 | 0.05 / 0.13 / 0.10 | 0.02 / 0.13 / 0.07 |
| code fences ``` | −0.17 / −0.19 / −0.12 | −0.07 / −0.07 / −0.01 | 0.02 / 0.04 / 0.02 |
| "code snippet" | −0.03 / −0.09 / −0.17 | 0.01 / −0.15 / −0.11 | 0.04 / −0.05 / −0.05 |
| program: arithmetic / string / dict / loop operations | all \|ρ\| ≤ 0.06 | all \|ρ\| ≤ 0.03 | all \|ρ\| ≤ 0.04 |

- The aligned responses **present the reasoning in a structured, determinate way**: enumerated steps that
  quote the concrete identifiers and values in inline code, connectives like "therefore", "determine";
  later bold and LaTeX markup. The anti-aligned ones narrate about "the code snippet" and put the work
  in code fences. Example pair (both correct deductions, steps 92 and 71, 254 and 219 tokens):
  "1. The function `f` takes two parameters: `secret_number` and `guess` … 7. Since `guess` is not
  equal to `secret_number`, the function returns `False`. Therefore, …" (c = +4.2) vs "To deduce the
  output … I will follow these steps: 1. Identify the input: The input provided is 7. 2. Analyze the
  code: The code defines a function 'f' …" (c = −5.3).
- **What the program computes does not matter**: arithmetic, string, dict and loop operations in the
  task's program are uncorrelated with alignment in every window and task. Neither does the answer's
  own arithmetic (|ρ| ≤ 0.10).
- The distinguishing feature moves as the population's style moves (solver responses, per 100 tokens,
  `analysis/push_azr_coder7b_logged_style.csv`): backticks 1.6 (steps 1–10) → 2.6 (81–90) → 4.7
  (101–110) → 6.8 (181–190), bullets 0.31 → 1.48, bold 0.07 → 0.35 (rising after step 130), LaTeX \\(
  0.00 until step 100 → 0.18, "code snippet" 0.19 → 0.03, first-person "I" 0.20 → 0.01. Once backticks
  are everywhere (after ~130) they stop distinguishing responses, and bold, LaTeX and bullets take over.

These are correlations within correct responses, so the reward is held fixed, but they are not yet
causal. The pattern counterfactuals below test them.

## 4. When: the LaTeX-delimiter tokens move first (job 3934768)

Per-token readout at every kept checkpoint (`dynamics/tokens.parquet`), averaged per category
(`analysis/token_dynamics_azr_coder7b_logged.csv`); onset = breakpoint of a continuous two-segment
linear fit over steps 0–200, 95% interval from 2,000 bootstrap resamples of tokens
(`_onsets.csv`):

| category (tokens) | onset step [95% CI] | slope after onset, per 10 steps | gap closed at 100 / 150 / 200 | AZR token argmax at 70 / 130 / 200 |
|---|---|---|---|---|
| all (126) | 80 [70, 110] | +0.059 | 0.08 / 0.28 / 0.51 | 0.13 / 0.27 / 0.56 |
| LaTeX delimiter (38) | **70 [50, 70]** | **+0.101** | 0.17 / 0.41 / 0.66 | 0.13 / 0.32 / 0.71 |
| layout (28) | 100 [80, 110] | +0.075 | −0.02 / 0.16 / 0.41 | 0.11 / 0.21 / 0.50 |
| word choice (56) | 110 [60, 120] | +0.033 | 0.05 / 0.20 / 0.37 | 0.12 / 0.29 / 0.48 |
| number (4) | 130 [30, 150] | +0.063 | too few tokens | |

(Slopes are in logit-difference units, the gap shares relative to each category's own base → released
AZR difference: LaTeX −0.83 → +1.24, layout −0.68 → +0.94, word −0.37 → +0.54.)

- **The LaTeX tokens (AZR's " \\(" against the base's " $") move first and fastest.** Their onset is
  step 70, and by step 200 they have closed two thirds of their gap; AZR's delimiter is the argmax at
  71% of these positions (13% at step 70). Layout tokens dip until step 70 (−0.12 of their gap) and
  rise from about step 100; word choices rise slowly from about step 110.
- **The training data cannot have taught the delimiter directly**: the solver's own responses contain
  essentially no LaTeX before step 100 (0.00 \\( per 100 tokens in steps 1–90, 0.02 in 101–110,
  0.18 by 181–190), yet the math LaTeX tokens start moving at step 70.
- The pooled onset (step 80, CI 70–110) agrees with the mean-margin curve in [stage2.md](stage2.md)
  (flat to step 70, rising after).

## 5. Causal tests of the pattern

Protocol as in the other counterfactuals (from θ_k, 3 AdamW updates, lr 1e-6, only the 16 components
trained, fp32), on hand-picked logged rollouts (`stage2_counterfactual.py --select-file`), F reported
per token category (`--probe-group-col category`). Sets from `scripts/stage2_pattern_sets.py`: 384
correct solver responses (128 per solver task, logged advantages, about +1) chosen within task ×
length cells, with the most vs the least inline-code quoting (bt_hi / bt_lo) or list structure
(list_hi / list_lo), and three random draws from the same cells (rand0–2); bt_hi with every inline
backtick deleted and re-tokenized (bt_hi_strip); bt_hi decoded and re-encoded unchanged (bt_hi_round;
127 of 128 test responses re-encode identically).

### First round (`sets/pattern_k{80,150}.json`; jobs 3934815, 3934835)

| condition | ΔF, k = 80 | ΔF, k = 150 |
|---|---|---|
| bt_hi (most inline code) | +0.270 | +0.067 |
| random correct (3 draws, mean ± SD) | +0.222 ± 0.015 | +0.023 ± 0.009 |
| bt_lo (least inline code) | −0.240 | −0.012 |
| list_hi / list_lo | +0.282 / −0.150 | +0.094 / −0.046 |
| bt_hi_strip (same responses, backticks deleted) | +0.044 | −0.064 |
| bt_hi_round (same responses, re-encoded only) | +0.270 | +0.067 |
| loops (52 / 100 malformed abduction rollouts, logged adv ≈ −1) | −0.177 | −0.078 |
| wrong_short (as many short wrong abduction answers, adv ≈ −0.5) | −0.147 | −0.028 |

- **Confound at k = 80, found after the run:** the sets were not matched on training step, and inline
  code became common only around step 90. At k = 80, bt_lo came mostly from steps 71–80 (mean step 75,
  13% after k) and bt_hi from steps 87–104 (mean 95, 87% after k). Reinforcing rollouts written by
  earlier policies pulls θ_80 back toward them, so the k = 80 hi/lo contrast mixes style with the
  policy that wrote the sample. At k = 150 the sets are balanced (mean step 160 vs 162) and the contrast
  stands (bt_hi +5, list_hi +8, list_lo −8 random SDs). The strip test holds the steps fixed (same
  responses) at both checkpoints, so it is unaffected. A step-matched second round is below.
- **Deleting the backticks removes the effect.** At k = 80, deleting the inline backticks from the bt_hi
  responses lowers their effect from +0.270 to +0.044 (re-encoding alone: +0.270). At k = 150 it turns it
  negative (+0.067 → −0.064). The response, its reward, its length and its step are unchanged; only
  the backtick characters differ.
- **The effect is on the formatting tokens of the math readout.** By category, at k = 80, bt_hi moves the
  LaTeX-delimiter tokens by +0.445 and layout by +0.366, word choices by +0.110; stripping takes them to
  +0.070, +0.024 and +0.039. Reinforcing code answers that quote values in backticks makes the model
  prefer AZR's " \\(" over the base's " $" in math.
- **Not an output-embedding coincidence.** In the base's unembedding, " `" is closer to " $" (cos 0.31)
  than to " \\(" (0.22), and its cosine with the direction W_U[" \\("] − W_U[" $"] is −0.06 (random
  tokens: mean +0.05, SD 0.04). So the transfer runs through the trained components' internal
  representation, not through similar output vectors.
- **Penalizing the loops on their own does not raise F**: −0.177 / −0.078, at least as negative as
  penalizing short wrong answers (−0.147 / −0.028). Their positive share in section 2 is relative
  accounting (they are less aligned than their task's average token, and their negative advantage mass
  is balanced by the positive advantages in the same batch); it is not a standalone effect. On their
  own, penalizing any solver rollout lowers F at these checkpoints and reinforcing any correct one
  raises it (random correct: +0.222 / +0.023), so the sign of the reward matters as well as the style.

### Second round, step-matched (jobs 3935345 at k = 80, 3935336 at k = 150)

`sets/pattern2_k{80,150}.json`: the same conditions with cells also split by 5-step bins (bt_hi and
bt_lo now have mean steps 90.9 / 89.8 at k = 80 and 160.9 / 160.8 at k = 150), plus bt_hi_quotes (every
inline backtick replaced by a single quote: an edit of the same size that keeps the quoting),
list_hi_strip (list markers deleted), and rand_pre / rand_post (random correct responses logged at or
before vs after step k: which policy wrote the sample). ΔF, z = (ΔF − random mean) / random SD:

| condition | k = 80: ΔF (z) | k = 150: ΔF (z) |
|---|---|---|
| random correct, 3 draws (mean ± SD) | +0.232 ± 0.010 | +0.034 ± 0.007 |
| bt_hi (most inline code) | +0.249 (+1.6) | +0.041 (+1.0) |
| bt_lo (least inline code) | **+0.038 (−18)** | −0.012 (−6.7) |
| list_hi (most list structure) | +0.261 (+2.8) | **+0.126 (+13)** |
| list_lo (least list structure) | +0.126 (−10) | −0.019 (−7.7) |
| rand_pre (logged at or before step k) | **−0.192 (−40)** | −0.066 (−15) |
| rand_post (logged after step k) | +0.269 (+3.6) | +0.059 (+3.6) |
| bt_hi_strip (backticks deleted) | −0.017 (−24) | −0.075 (−16) |
| bt_hi_quotes (backticks → ') | +0.004 (−22) | −0.024 (−8.4) |
| list_hi_strip (list markers deleted) | +0.025 (−20) | −0.014 (−7.0) |
| bt_hi_round (re-encoded only) | +0.249 | +0.041 |

- **With steps matched, the style contrast holds but shrinks at k = 80**: answers with the least inline
  code move F by +0.038 against +0.232 for random correct answers and +0.249 for the most inline code;
  answers with the least list structure +0.126. The first round's −0.240 for bt_lo was mostly the
  step confound. At k = 150, list structure is the stronger lever (+0.126 vs −0.019; random +0.034).
  Answers *lacking* the pattern stand out more than answers rich in it (bt_lo −18 SDs vs bt_hi +1.6 at
  k = 80): most correct answers already have some of it.
- **Which policy wrote the sample matters as much as the style**: reinforcing correct answers logged
  at or before step k pulls F down (−0.192 at k = 80, −0.066 at k = 150), those logged after step k
  push it up (+0.269, +0.059). Reinforcing a policy's own recent outputs moves the checkpoint toward
  that policy, whose F is lower (earlier) or higher (later). This does not affect the attribution gate:
  in the standard pools (steps k+1..k+10), top- and bottom-scored sets come from the same steps as
  the pool (mean step within 0.5; Spearman of score with step |ρ| ≤ 0.04 at k = 50–180).
- **Every edit of the formatting tokens removes the effect**: deleting the backticks (−0.017 / −0.075),
  replacing them by quotes (+0.004 / −0.024) or deleting list markers (+0.025 / −0.014), from +0.249 /
  +0.041 and +0.261 / +0.126. Re-encoding alone changes nothing. Since replacing backticks by quotes
  (same edit size, quoting kept) is as bad as deleting them, either the backtick token itself matters,
  or any off-policy edit of the response spoils the update (the edited conditions have 5–20% larger
  |Δθ|: unlikely tokens get large gradients). A token-mask test that leaves the text untouched is
  queued to separate the two (below).

### Third round, token masks — pending (jobs 3936267 at k = 80, 3936268 at k = 150)

`sets/pattern3_k{80,150}.json`, same responses as bt_hi / list_hi / rand0 of the second round, text
unchanged, advantage kept only on (only_*) or removed from (except_*) the inline-backtick or
list-marker tokens, or kept on as many random other tokens (random_*); token mean over the tokens that
keep an advantage (`stage2_counterfactual.py`, `mask`). If the formatting tokens carry the effect,
only_backtick ≈ bt_hi, except_backtick ≈ small, random_backtick ≈ small.
