# Stage 2: localization, then training dynamics and data attribution

## Scope after the proposal feedback

The instructor's feedback asked us to stop mixing two questions. We follow option 2: **one lineage,
Qwen2.5-Coder-7B (base) → AZR-Coder-7B**, and ask which components carry AZR's math advantage,
when they change during self-play, and which self-generated training tasks drive that change.

- **AceCoder** stays only as a specificity control (is a component AZR-specific or shared with
  ordinary code RL from the same base?). It is not a second subject of study.
- **CodeI/O is dropped** (decisions.md M3): its model card does not state the exact base checkpoint.
- **Synthetic code/word program pairs, learned gates and steering are dropped.**
  Code-to-math reuse is tested on AZR's own task types instead (step 3 below).
- **Weight grafting was dropped from the original plan and later run** (2026-11-26/27) as the held-out
  accuracy test: `scripts/stage2_graft.py`, with the results in
  [stage2_gain.md](stage2_gain.md) section 4.
- **No intermediate AZR checkpoints or training data were released.** The Hub collection
  (`andrewzh/absolute-zero-reasoner`) has final weights only: every repo has a single `main` branch,
  and neither `andrewzh` nor `andrewzh2` has any dataset. Steps 4–5 therefore need our own logged
  re-run (`scripts/rerun/`).

The quantity that links the steps is one scalar,
F(θ) = mean over the decisive tokens of m_t(θ), the margin of AZR's token on the fixed Stage 1 traces.
It is the patching metric (steps 1–3, where recovery is a ratio of sums) and the quantity tracked
across checkpoints (step 4). Attribution and the counterfactuals (step 5) use its smooth version, the
mean logit difference ℓ_t[y_t] − ℓ_t[b_t] (Notation below). It equals F at the base (−0.584) and is
+0.146 vs +0.133 for F at step 200 of the re-run.

## Notation (fixes the Eq. 1 question)

ℓ_t^M ∈ ℝ^|V| is model M's logit vector at the position that predicts output token t; every model
reads the same AZR prefix. The margin is a scalar:

  m_t^M = ℓ_t^M[y_t] − max_{v ≠ y_t} ℓ_t^M[v]

(the proposal wrote ℓ as z_t, which clashed with the head output z^(h)). We also record the logit
difference ℓ_t^M[y_t] − ℓ_t^M[b_t] against the base's preferred token b_t, which is linear and so
more stable when the runner-up token changes under patching.

## Steps

| step | what | status |
|---|---|---|
| 1 | Clean the probe set: sampled token effect, k = 8 per branch at T = 0.6, on the 258 confirmed + 56 reverse tokens (`scripts/stage2_sampled_effect.py`, `stage2_sampled_summary.py`) | done |
| 2a | Sanity: unpatched base vs Stage 1 m_base; all-component AZR → base patch recovers AZR's margins (`stage2_patch.py --mode sets --sets sanity`) | done |
| 2b | Single-component sweep, 812 components, AZR → base; repeat with AceCoder as source (`--mode sweep`) | done |
| 2c | Top-k sets vs 100 kind-matched random sets per k, any layer and within ±2 layers (`stage2_make_sets.py`, then `--mode sets`; `stage2_topk_analyze.py`) | done |
| 2d | Reverse patching base → AZR at the same sets (`--target azr --source base`) | done |
| 2e | Neuron level: single MLP neurons ranked by attribution patching, patched on held-out problem halves, both directions, math and CRUXEval tokens, AceCoder as a control ([stage2_neurons.md](stage2_neurons.md)) | done |
| 3 | Code reuse: the same localization on divergence tokens from AZR's own task types (CRUXEval output and input prediction ≈ deduction / abduction; `stage2_code_sample.py`, `stage2_code_divergence.py`); overlap of the two component rankings vs a permutation null | done |
| 4 | Dynamics: F, the selected components' patching effect, and math accuracy at each kept checkpoint of the re-run (`stage2_dynamics.py`) | done: 7B re-run, steps 1–200, 20 kept checkpoints |
| 5 | Attribution: MDA's score (Chen, Luo, Pan, arXiv 2601.21996) with Ĥ = I and the policy-gradient loss L_i = −Σ_t A_t log π(y_t) of logged rollout i in place of the LM loss, i.e. ⟨∇F(θ_k), −∇L_i(θ_k)⟩ with F the mean logit difference at the probe tokens, restricted to the selected components' parameters (MLP weights; q_proj rows and bias and o_proj columns of the heads), at the latest kept checkpoint θ_k before the sample's step; validated by short retraining from θ_k on top- vs random- vs bottom-scored logged samples (`stage2_attribution.py`, `stage2_counterfactual.py`); EK-FAC (MDA's curvature) as an ablation (`stage2_ekfac.py`) | done for the 3B control and 7B steps 1–200. Counterfactual gate (top > every random draw > bottom) passed at k = 20, 50, 70, 80, 100, 120 (7B, 16 components trained) and k = 30, 50 (3B, all weights; also components only); k = 150, 180: gate passed. Task-type counterfactuals at k = 50, 70, 80, 120, 150 and 180: a batch's mean score orders its ΔF within each checkpoint (Spearman +0.78 to +0.97); abduction's excess over a random batch, clear at k = 70–120, is gone at k = 150 and not detectable at 180. EK-FAC ranking: counterfactual effect within 10% of the identity ranking's (14 of 16 cells within ±6%; 3B k = 30; 7B k = 80, 120) |

## Patching definition (`src/stage2/patching.py`)

- **Components:** 28 layers × 28 heads (residual contribution W_O^h z^h at `o_proj`) + 28 MLPs = 812.
- **Patch c from source S into target B, at all positions:** head (l, h): B's `o_proj` output gets
  `+ W_O,S[:, h] z_S^h − W_O,B[:, h] z_B^h`, with z_S cached from a clean S run on the same tokens and
  z_B from the patched run. MLP l: B's MLP output is replaced by S's cached MLP output.
- B's embeddings, final norm and lm_head (fp32) are always used. With every component patched, B's
  residual stream equals S's except for the embedding, so the all-component patch is the reference.
- **Recovery** (proposal Eq. 2): r(c) = Σ_t (m_t^{B←S,c} − m_t^B) / Σ_t (m_t^{B←S,all} − m_t^B) over the
  token set, with 95% CIs from 10,000 bootstrap resamples of problems. Raw Δm is always reported too.
- Each trace is cut after the last position read (logits are causal), so the decisive scope needs only
  24.8k tokens per patch set.
- Tests: `tests/test_patching.py` (tiny random Qwen2 models on CPU): patching everything reproduces the
  source exactly when embeddings and head are shared, self-patching is a no-op, batch rows are
  independent, and a last-layer head patch equals adding the source-minus-target head contribution.

## How to run

```bash
source env.sh
sbatch --export=ALL,STAGE=azr_both slurm/stage2.slurm   # sanity sets + 812-component sweep, AZR -> base
sbatch --export=ALL,STAGE=sampled  slurm/stage2.slurm   # step 1
sbatch --export=ALL,STAGE=ace_both slurm/stage2.slurm   # needs $ACECODER_MODEL_DIR (convert_acecoder_gguf.py)
python scripts/stage2_analyze.py --source azr           # CPU: checks, sanity table, sweep ranking, heatmap
python scripts/stage2_make_sets.py --source azr         # top-k + random controls for step 2c
```

Outputs: `outputs/stage2/<target>_from_<source>/<scope>/<run>/<problem>.parquet` (one row per token ×
patch set: margin, logit_diff), `outputs/stage2/analysis/`.

## Results (2026-11-18)

All numbers: decisive tokens (126 in 95 problems) unless stated; recovery = share of the
all-component patch; 95% CIs from 10,000 problem-level bootstrap resamples. Tables in
`outputs/stage2/analysis/`.

**Sanity.** The unpatched base reproduces the Stage 1 margins (corr 0.998, mean |diff| 0.026; sign
agreement 96%, all disagreements are near-ties). The all-component AZR → base patch makes AZR's token
the base's argmax at 94% of decisive tokens (AZR itself: 98%) and reaches 99% of AZR's own margin gain,
so embeddings, final norm and unembedding contribute about 1%.

**Probe-set cleaning (step 1).** Sampled token effect (k = 8 per branch, all 314 confirmed + reverse
tokens): from AZR's token the base ends correct 66% of the time, from its own token 46%, effect
+0.19 [0.14, 0.25]; 49% of decisive tokens (62 in 57 problems) have effect ≥ 0.25
(`decisive_sampled`). The 56 reverse cases are noise (−0.05 [−0.12, 0.02]). Localization is unchanged
on `decisive_sampled` (component-ranking Spearman 0.85 vs all decisive tokens; same top 10).

**Where (AZR → base).** All MLPs together recover 0.97, all heads together 0.89. Layer blocks: layers
0–8 < 0.05 each, layers 12–25 carry the effect (peak layer 19: 0.41, layer 18: 0.35); patching layer
27 alone gives −0.63 (AZR's last layer does not fit the base's residual stream). Single components:
L18.MLP 0.30 [0.27, 0.33], L19.MLP 0.27, L22.MLP 0.23, L23.MLP 0.23, L17.MLP 0.23, L20.MLP 0.20,
L14.MLP 0.20; heads L19.H2 0.18, L13.H6 0.17, L18.H23 0.10. 19 MLPs and 10 heads have CI lower bound
> 0.02. Rankings agree for the margin and logit-difference metrics and on `decisive_sampled`.
Single-component recoveries sum to > 2 (non-additive, overlapping contributions).

**How many (top-k, AZR → base / reverse base → AZR).** Top-k recovery for k = 1, 2, 4, 8, 16, 32, 64:
0.30, 0.46, 0.63, 0.78, 0.90, 0.94, 0.95. Reverse (replacing the same components in AZR with the
base's): 0.34, 0.55, 0.73, 0.88, 0.97, 0.98, 0.99 of the all-component reverse effect. About 16
components (13 MLPs in layers 12–25 + 3 heads) are both sufficient and necessary at the 90% level.
Controls, 100 sets per k, same number of MLPs and heads, disjoint from the top set: drawn from any
layer (`randkind`) or within ±2 layers (`randband`). The top set beats every random set at every
k ≤ 16 in both directions (p = 0.01, the floor with 100 sets). k = 16: top 0.90 vs randband 0.16
[0.09, 0.21] and randkind 0.10 [−0.02, 0.40]; reverse 0.97 vs 0.26 and 0.19. Neighbouring MLPs
carry part of the effect at small k (k = 4: top 0.63 vs randband 0.54 [0.46, 0.57]). k ≥ 32 has no
disjoint control (the top sets contain 21 and 27 of the 28 MLPs). (A first layer-matched control was
degenerate for MLPs, one per layer, and is not used.)

Caveat (2026-11-26): the top-16 set is every MLP in layers 12–25 except L15, plus three heads: 2.65B
of the 6.53B non-embedding weights (41%; one MLP has 204M parameters, 222 times a head's slice). It is
a depth band (peak at L18–19) with three sparse heads, not a sparse circuit. The k = 16 control is
degenerate: disjoint sets can only take MLPs from the 15 left over (L0–L11, L15, L26, L27), so all
100 `randband` sets hold the same 13 MLPs and 94 of 100 `randkind` sets contain L27.MLP (single-component
recovery −0.63). The ±2-layer control is degenerate at k = 8 too (3 distinct MLP subsets in 100 draws,
51 of them with L27.MLP, because the band widens) and coarse below it (4, 6 and 14 distinct MLP subsets
at k = 1, 2 and 4), so its p = 0.01 overstates the resolution; the any-layer `randkind` control has 27,
89, 99 and 100 distinct MLP subsets at k = 1, 2, 4 and 8. The most informative comparison is k = 4 (top
0.63 vs randband 0.54 [0.46, 0.57]). `stage2.analysis.control_diagnostics` now computes these counts:
the controls tables carry them as columns, `stage2_make_sets.py` warns about forced draws, and
`paper/fig_topk.pdf` draws only the usable bands. Selection bias is small: ranking the components on
each half of the problems gives top-16 sets that share 15 of 16 members with this one.

Neuron level (2026-11-26, [stage2_neurons.md](stage2_neurons.md)): a sparse and reproducible set of
MLP neurons carries the effect, most of them in layers 15–19 but also some in L27 and below L12. Ranked on one half of the problems and patched on
the other, 16 neurons (0.17M parameters) give 0.38 and 4,096 neurons (44M) give 0.88, matching the 16
components (2.65B, 0.90); replacing 2,048 of them in AZR by the base's removes 0.99. Random neurons from
the same layers give about 0. The same neurons carry the shift at non-decisive and CRUXEval tokens,
and AceCoder moves them at about 30% of AZR's strength.

**AZR-specific or shared with code RL (AceCoder → base).** AceCoder's all-component patch moves the
base's margin at AZR's token by 0.34 on average versus 1.35 for AZR (AZR's token becomes argmax at
24% vs 94%). The component maps are correlated (r = 0.82; MLPs 0.89, heads 0.63): AceCoder changes
the same MLPs in the same direction but 10–30% as strongly (L17.MLP 0.10, L18.MLP 0.26, L23.MLP 0.17
of AZR's effect). So the locus is shared with ordinary code RL, the magnitude is AZR-specific.

**Code tasks (step 3): the same components.** CRUXEval discovery half (400 functions, 16 samples):
output prediction AZR 0.597 vs base 0.503, input prediction 0.377 vs 0.348; 63 problems with
Δ(AZR − base) ≥ 0.375 → 860 candidates → 92 decisive tokens in 45 problems (44 output, 48 input
prediction). The AZR → base sweep on these code tokens gives the same map as on math: all MLPs 0.98,
all heads 0.80; top components L19.MLP 0.28, L22.MLP 0.25, L20.MLP 0.24, L18.MLP 0.22, L23.MLP 0.22,
L19.H2 0.17, L13.H6 0.15. Agreement with the math map (`maps_comparison.csv`): Spearman 0.60 over all
812 components, 0.95 over MLPs, 0.55 over heads; top-16 overlap 14 of 16 vs 6.5 expected under a
within-kind label permutation (p < 1e-4); output prediction 15/16, input prediction 13/16.
Caveat: this shows AZR's math and code advantages run through the same components, not that they
compute the same thing; see the next paragraph.

**Specificity within the traces: the map is not specific to decisive tokens.** On the same traces,
the 210 non-decisive candidates read in the decisive scope give the same map: inconsequential
disagreements (both branches correct, 77 tokens) top-16 overlap 15/16 with the decisive map, MLP
Spearman 0.97; both-branches-wrong (84 tokens) 16/16, 0.98. So L12–25 MLPs (with L19.H2, L13.H6)
carry AZR's next-token preference shift in general, not a mechanism selected by outcome relevance,
and the math/code overlap is expected from that alone. Component-level localization therefore
cannot separate "reasoning" from "style/policy" changes here; finer tests need directions within
these MLPs (e.g. whether the AZR − base activation difference at decisive tokens differs from the
one at inconsequential tokens) or a non-reasoning text control.

**Re-run (steps 4–5).** Official repo at 484afa4 (= master), venv with the official pip pins
(torch 2.6.0, transformers 4.53.0, vllm 0.8.5, verl 0.4.1, flash-attn 2.7.4.post1); flashinfer JIT
uses CUDA 12.4. Deviations from scripts/selfplay/coder7b.sh: per-step batch dump (no effect on
training), bf16 HF copy of every 10th-step checkpoint, console logging, and extra banned imports
for model-written code (os, shutil, pathlib, socket, glob, requests, urllib, http, ftplib,
importlib, ctypes, signal, tempfile, pickle, builtins). A 2-GPU Coder-3B smoke run validated the
whole pipeline (rollout, execution, update, dump, save, final validation, bf16 conversion).
Run directory: /scratch/bwei2/azr_rerun (`rerun_meta.json`).
Run: `azr_coder7b_logged`, first submitted as job 3805491 and cancelled for the 3B pilot; resubmitted 2026-11-19
as twin jobs 3821056 (QOS gpu) and 3821057 (QOS cs_dept); continuation 3821058 resumes after the 5-day limit.

**Dynamics tool (step 4), validated on the endpoints** (`scripts/stage2_dynamics.py`,
`outputs/stage2/dynamics/`): F (mean margin of AZR's token at the decisive tokens, model's own
forward pass) base −0.58, released AZR +0.78; top-16 patch from the model into the base 1.22 vs
all-component 1.36 (0.90); greedy accuracy on a fixed 300-problem discovery sample (100 each MATH-500,
OlympiadBench, GSM8K) base 0.537, AZR 0.633 (MATH-500 0.59 vs 0.74, OlympiadBench 0.19 vs 0.26,
GSM8K 0.83 vs 0.90). About 3 minutes per checkpoint on one A100.


## 3B attribution pilot (from 2026-11-18 evening)

Decision: build and test attribution on the 3B pair first (Qwen2.5-Coder-3B → AZR-Coder-3B, both
released), and return to 7B once 3B gives a usable finding. The queued 7B re-run was cancelled
(`azr_rerun/azr_coder7b_logged.slurm` is ready to resubmit unchanged).

| piece | what | where |
|---|---|---|
| 3B re-run | official `coder3b.sh` (2 GPUs), same logging / retention / guard as the 7B plan, bf16 HF copy every 10 steps | `/scratch/bwei2/azr_rerun/azr_coder3b_logged/` |
| 3B probes | Stage 1 sampling (`run_stage1_generation.py --model base3b / azr3b`), then `stage2_math_divergence.py` (Stage 1 definitions, Δ ≥ 0.375, clean pool, both-branch greedy continuations) | `outputs/stage2/math3b/` |
| 3B localization | `stage2_patch.py --target base3b --source azr3b` sanity + sweep (36 × 16 heads + 36 MLPs = 612) | `outputs/stage2/base3b_from_azr3b/` |
| attribution | `stage2_attribution.py`: MDA's score with Ĥ = I (first order) and the policy-gradient loss L_i of the rollout, ⟨∇F(θ_k), −∇L_i(θ_k)⟩ per logged training sample, gradients restricted to the localized components; θ_k = latest kept checkpoint before the step (base for steps 1–10) | `outputs/stage2/attribution/` |

F is the mean logit difference of AZR's token over the base's token at the decisive tokens (smooth
version of the patching metric). `tests/test_attribution.py` checks that the score equals the
centered directional derivative of F along the sample's gradient (float64, within 1%, for head,
MLP and combined parameter sets).

Validation plan before any attribution claim:
1. Consistency: per checkpoint interval, summed scores vs the measured change in F
   (`stage2_dynamics.py --base base3b --azr azr3b --div ... --traces ... --tag _3b`).
2. Counterfactual: from θ_k, short training on the top- vs random- vs bottom-scored logged samples
   (same count, same loss); F and then math accuracy must order top > random > bottom.
   (As run, only F is measured; math accuracy after these 3-update runs was not measured.)
3. Only then: which task types (propose/solve × deduction/abduction/induction) and program
   features carry the high scores.

### 3B status (2026-11-19 morning)

**No math transfer at 3B under the shared prompt.** Discovery sampling (16 per problem, qwen-boxed,
harness grader): Qwen2.5-Coder-3B 0.481 vs released AZR-Coder-3B 0.490 pooled (GSM8K 0.729 vs 0.736,
MATH-500 0.460 vs 0.474, Minerva 0.175 vs 0.188, OlympiadBench 0.134 vs 0.145). Problems with
Δ ≥ 0.375: 8 (vs 3 with Δ ≤ −0.375; 152 for the 7B pair); after both-branch continuations, 1 decisive
token. Same failure profile for both (wrong 46%, truncated 4–5%). So the 3B pair has no math
advantage to localize or attribute; whatever the AZR paper reports for Coder-3B does not survive a
neutral shared prompt. Math-transfer attribution has to be done on 7B.

**3B re-run is healthy and learns in-domain.** 76 steps in 6 h (~5 min/step), bf16 copies of steps
10–70 kept, a batch dump per step. Built-in validation (CRUXEval / LiveCodeBench, every 10 steps):
CRUXEval-I 0.401 → 0.468, CRUXEval-O 0.299 → 0.378, LiveCodeBench 0.311 → 0.349 by step ~70. The
34 tracebacks in the log are caught errors in AZR's reward code (eval of model answers).

**3B becomes the positive control for attribution, in-domain.** Probes: CRUXEval divergence tokens
between Qwen2.5-Coder-3B and the re-run's own step-70 checkpoint (`outputs/stage2/code_3b/`), then
localization (`base3b_from_global_step_70_code3b/`) and attribution of steps 1–70. Built-in check:
if the scores mean anything, output-prediction probes should be explained mainly by the run's
deduction tasks (gen/pred_code_o) and input-prediction probes by abduction tasks (gen/pred_code_i),
on top of the consistency and counterfactual tests above.

### 3B status (2026-11-19 afternoon)

**Discovery-half code probes are too few.** CRUXEval discovery half (400 functions, 16 samples), Qwen2.5-Coder-3B
vs the re-run's step 70: input prediction 0.212 → 0.290, output prediction 0.409 → 0.433 (the run's own validation,
with AZR's prompt: CRUXEval-O 0.299 → 0.378; as for 3B math, much of the gain does not survive the shared prompt).
29 problems with Δ ≥ 0.375 (23 input, 6 output) → 105 candidates in 28 problems → 5 decisive tokens in 5 problems
(`outputs/stage2/code_3b/`, sweep in `base3b_from_global_step_70_code3b/decisive/`). Too few to localize or to test the
deduction / abduction split.

**Change of plan for the positive control** (`outputs/stage2/code_3b_full/`, jobs in `outputs/stage2/logs/jobs.txt`):
- Probes from all 800 CRUXEval functions: the held-out half is sampled too (same settings) and appended to copies of
  the discovery samples. The held-out half is therefore no longer held out for the 3B pair.
- F on all candidate tokens, not only decisive ones. The consistency test does not need outcome relevance, and on 7B
  the component map of non-decisive candidates matched the decisive map (top-16 overlap 15/16 and 16/16).
- Localization on the same tokens: sanity + 612-component sweep, scope `candidates`; top-16 by recovery on all
  candidates (`sets/base3b_from_global_step_70_code3b_full_candidates_candidates_topk_controls.json`).
- Attribution, steps 1–70, gradients restricted to that top-16, with three targets per training sample: pooled F and
  F_crux_o / F_crux_i (`--probe-groups benchmark`; one backward pass per sample, scored against each target).
- `--checkpoints-only`: F per target at the base and every kept checkpoint, plus the first-order prediction
  ⟨g_F(θ_k), θ_k' − θ_k⟩ over the top-16 parameters. This checks that F is locally linear in those parameters over a
  10-step interval, independently of the attribution. The bf16 checkpoint copies resolve ~1e-4 relative weight change
  while 10 steps at lr 1e-6 move a weight by a few 1e-5, so only the sum over the ~10^8–10^9 parameters is meaningful.
- `stage2_attribution_check.py` (CPU, chained): per interval, measured ΔF vs the linear prediction and vs the summed
  scores (with an SGD-equivalent scale: lr × Σ score / tokens per mini-batch, 3 mini-batches per step). The run uses
  AdamW and gradient clipping, so only sign and ordering across intervals are expected to agree, not magnitude. Also
  score mass by task type (gen/pred × code_i/o/f) per target, for the built-in deduction/abduction check.

New `slurm/stage2.slurm` stages: `code_sample_one`, `code_div_pair`, `localize` (patch + analyze + make_sets),
`attribution`. `stage2_analyze.py` and `stage2_make_sets.py` take `--div`, `--tag`, `--check-cols`, `--main-tokens`
for probe sets other than the 7B math tokens.

**Re-runs.** The 3B re-run was preempted at 10:41 after 78 steps; it resumed from the step-70 checkpoint, which includes
AZR's task buffer (`datasets.pkl`), so steps 71–78 are redone and their batch dumps overwritten by the new trajectory.
The 7B run waits under two QOS at once. `gpu` caps a user at 8 A100-80GB (4 in use by another project, 2 by the 3B
run, so the 4-GPU job waits for `QOSMaxGRESPerUser`); `cs_dept` has no per-user cap but a department-wide limit of
8 A100-80GB (`QOSGrpGRES`). The same script is queued under both (3821056 gpu, 3821057 cs_dept; listed in
`azr_coder7b_logged/twins.env`). The first to start re-points the continuation (3821058) at itself and cancels the
other; if both start at once, the lower job id runs and the other exits. Only the first segment has a twin.

### Positive-control readout (2026-11-19 evening)

From `attribution_azr_coder3b_logged_code3b_full_*` (steps 1–70, 26,880 scored samples) plus two
follow-up checks:
- **Checkpoint linearity passes.** Across 12 ten-step intervals, the measured change in F tracks the
  first-order prediction from the top-16 weight change (Pearson 0.95 pooled / 0.95 CRUXEval-I /
  0.66 CRUXEval-O; sign agreement 1.0 / 1.0 / 0.92). The top-16 parameters explain about 30% of ΔF.
- **Per-sample scores do not track ΔF.** Summed scores per interval vs measured ΔF: Pearson −0.15,
  Spearman 0.29 (7 intervals).
- **The built-in deduction/abduction check fails.** Score mass by task family is near-uniform
  (output-prediction target: deduction 0.35, abduction 0.41; input-prediction target: abduction
  0.38, deduction 0.42). The two targets' per-sample scores correlate 0.78 (Spearman 0.72), i.e.
  they share one direction. On the difference target (score_o − score_i, per response token),
  deduction samples score *lower* than abduction samples (mean −0.062 vs −0.027, Mann-Whitney
  p = 0.04), the opposite of the expected sign.
- **Magnitude confound.** |score| correlates with |advantage| (Spearman 0.64); the top 1% of samples
  hold 10% of the |score| mass.
Reading: plain gradient alignment recovers a shared direction (consistent with the 7B finding that
the localized MLPs carry a general policy shift) but not task-type specificity. The counterfactual
test (train from θ_k on top- vs random- vs bottom-scored samples) is the remaining gate.

### Counterfactual gate: PASSED (2026-11-19 night)

`scripts/stage2_counterfactual.py`, results in `outputs/stage2/counterfactual/azr_coder3b_logged/results.jsonl`.
From kept checkpoint θ_k, one step's worth of the run's own logged samples (384 from steps k+1..k+10,
3 AdamW updates of 128, lr 1e-6, clip 1.0, fp32 master weights, fresh optimizer), ΔF in fp32:

| condition (all weights trained) | ΔF, k = 30 | ΔF, k = 50 |
|---|---|---|
| top-scored | +0.283 | +0.302 |
| top by score / (length × \|advantage\|) | +0.313 | +0.297 |
| highest mean advantage (reward-only control) | +0.093 | +0.030 |
| 6 random draws (range) | −0.001 … +0.075 | −0.034 … +0.045 |
| lowest mean advantage | −0.053 | +0.023 |
| bottom by score / (length × \|advantage\|) | −0.225 | −0.259 |
| bottom-scored | −0.207 | −0.237 |

Same ordering for both sub-targets (CRUXEval-I / -O), for training only the top-16 components
(k = 30: +0.079 / −0.070 vs random −0.002…+0.022; k = 50: +0.093 / −0.081 vs −0.013…+0.009) and for
the SGD sanity check (+0.295 / −0.305). |Δθ| is equal across conditions (0.10–0.12), so the
difference is direction, not size. The pre-registered gate (top > every random > bottom, pooled F,
both checkpoints, AdamW, all weights) passes with top/bottom about 7–8 random-SDs from the random
mean, and the scores carry far more than the reward signal.

What separates top from bottom samples is not task type: both extremes have a near-uniform task
mix (solver `pred_*` samples slightly over-represented in both, induction under-represented in both);
advantage sign only partly predicts score sign (P(score>0 | adv>0) = 0.63, | adv<0 = 0.39). The
per-sample signal is in the response content, so the 7B characterization should be content-level
(token / phrase enrichment in top vs bottom responses) in addition to role and task type.

**Content of top vs bottom samples (3B, `scripts/stage2_content.py`, `analysis/content_azr_coder3b_logged.csv`).**
Top vs bottom 5% by normalized score (1,340 samples each), weighted log-odds with an informative
prior over response tokens. Counting only samples with positive advantage (the update promotes
their own tokens): bottom-scored samples promote narrated step-by-step text (" I" z −8, "First" −7,
" understand" −6, " step" −5, " determine" −4, " follow" −4, " need" −3); top-scored samples promote
code-like tokens ("0" 6, " return" 4, "def" 4, " =" 4, " for" 4, "python" 3). Suggestive (moderate z),
in-domain only.

**Mixed precision does not work for the counterfactual.** A bf16 model with fp32 trainable tensors
under bf16 autocast rounds the updated weights back to bf16 in every matmul, so 1e-6 updates never
reach the forward pass (3B, k = 30, components only: top +0.007 vs +0.079 in fp32). The rows are in
`counterfactual/azr_coder3b_logged/invalid_mixed_precision.jsonl`, excluded from all tables and
figures. The 7B counterfactual therefore runs in fp32, components only, split over 2 GPUs
(`--device-map auto`), after the 7B run ends.

## 7B re-run and the attribution method (from 2026-11-19 night)

### 7B plan (from 2026-11-19 night)

- The 3B run was stopped at step 128 (checkpoints 10–120 kept); the 7B run is queued under `gpu`
  (3821056) and `cs_dept` (3821057), 36 h time limit, estimated start Nov 20 ~14:30.
- Step cap: `trainer.total_training_steps=${AZR_MAX_STEPS:-201}` was added to the run copy of
  `scripts/selfplay/coder7b.sh` (trains steps 1–200, checkpoint at 200; constant LR, no warmup, so
  the cap only sets where the run stops). Recorded in `azr_rerun/rerun_meta.json`.
- The per-user caps (8 A100-80GB, 12 GPUs of any type) are filled by the 7B run plus FaithEvo, so
  the 7B analysis runs on the run's own GPUs after it ends: dynamics (F on the 126 math decisive
  tokens and greedy accuracy per checkpoint), attribution of the steps where F rises (7B top-16,
  math decisive probes), counterfactual at one or two checkpoints, then role / task-type / content.
- Report figures so far (`scripts/stage2_figures.py`): `paper/fig_topk.pdf`, `paper/fig_maps.pdf`,
  `paper/fig_counterfactual_3b.pdf`.

### 7B run status (2026-11-20 midday)

- Started 10:22 under `gpu` (job 3821056; the `cs_dept` twin was cancelled by the twin logic, the
  unneeded continuation 3821058 by hand). Cap confirmed ("Total training steps: 201"). ~5.5 min per
  step, so step 200 ≈ Nov 21 06:00–08:00. First validation (step 10): CRUXEval-O 0.525,
  CRUXEval-I 0.490, LiveCodeBench 0.363.
- Early dynamics (step 10, `outputs/stage2/dynamics/`): F (mean margin at the 126 math decisive
  tokens) −0.611 vs base −0.584 and released AZR +0.784; AZR's token argmax at 0.8% of decisive
  tokens (base 0%, AZR 98%); greedy accuracy on the 300-problem sample 0.567 (base 0.537, AZR 0.633;
  100 problems per benchmark, noisy). No movement of the mechanism yet.
- 7B attribution validated on a pilot (step 1, k = 0): F = −0.584 (matches Stage 1), gradient over
  2.65e9 component parameters, 0.34 s per sample. Fixes: chunked float dot (`long_dot`, cuBLAS dot
  is limited to 2^31 − 1 elements) and a device-safe `sample_loss` for models split over GPUs.
- Queued to start when the run ends (all `afterok:3821056`, ids in `outputs/stage2/logs/jobs.txt`):
  attribution of steps 1–200 in four chunks (`attribution/azr_coder7b_logged_math7b/`),
  `--checkpoints-only` linearity pass, dynamics for every kept checkpoint, counterfactuals at k = 50
  and k = 100 (components only, fp32, 2 GPUs, samples ≤ 10,240 tokens), then the CPU check and
  content analysis. A 2-GPU counterfactual pilot (k = 10, 16 samples) is queued for ~17:30 today.

### 7B run status (2026-11-20 afternoon)

- 32 steps by 13:58 (~6.7 min per step since the start; step 200 ≈ Nov 21 08:30–09:00, within the
  36 h limit). Kept checkpoints: steps 10, 20, 30.
- The run learns in-domain quickly (training-batch metrics, steps 1 → 32): solver accuracy on its
  own tasks pred_code_o 0.14 → 0.48, pred_code_i 0.27 → 0.55, pred_code_f 0.13 → 0.22–0.34; mean
  reward −0.93 → −0.11 (mostly format penalties disappearing); mean response length 700 → 390 tokens;
  entropy 0.72 → 0.64. Built-in validation at steps 10 / 20 / 30: CRUXEval-O 0.525 / 0.527 / 0.534,
  CRUXEval-I 0.490 / 0.505 / 0.519, LiveCodeBench 0.363 / 0.395 / 0.399.
- 7B counterfactual pilot (job 3826526; k = 10, components only, fp32, 2 GPUs, 16 samples = 1
  update): ΔF top +0.0175 vs one random draw +0.0038 (|Δθ| equal, 0.051), F at θ_10 = −0.606 in fp32
  (the dynamics tool's bf16 read: −0.611). Pipeline check only (one random draw, one update), but the
  direction matches 3B. 33 s per condition, so the full runs (384 samples, 12 conditions) take ~3 h
  of their 6 h limit.
- Dynamics at steps 10 / 20 / 30 (job 3827193): F −0.611 / −0.633 / −0.639 (base −0.584, released
  AZR +0.784), i.e. a small, steady drift *away* from AZR's math preference (−0.055 by step 30, 4% of
  the base → AZR gap), while AZR's token becomes argmax at 1 / 3 / 6 of 126 decisive tokens. The
  change that does happen passes through the same 16 components (mediation; see the steps 1–200
  section): patch_S / patch_all = −0.032 / −0.027,
  −0.057 / −0.049, −0.057 / −0.054 (S share 1.05–1.18). The pilot scores at θ_10 sum negative over
  steps 11–12 (−4,526 and −104), the same sign as the measured change from step 10 to 20 (one
  interval, a sign check only). Among the 96 pilot samples, rewarded ones (adv > 0) score positive
  6 / 19 times vs 41 / 77 for adv < 0 (binomial p = 0.17; too few to read).
- Greedy math accuracy on the fixed 300-problem sample, steps 10 / 20 / 30: 0.567 / 0.570 / 0.570
  (base 0.537, released AZR 0.633; MATH-500 0.57 / 0.57 / 0.62, OlympiadBench 0.28 / 0.27 / 0.26,
  GSM8K 0.85 / 0.87 / 0.83). Flat, about +0.03 over the base, which is within the noise of 300
  problems (per-problem results are not stored, so no paired test).

### 7B dynamics, steps 10–100 (2026-11-21, job 3833028)

| step | F | AZR token argmax | patch_S | patch_all | S share | greedy acc |
|---|---|---|---|---|---|---|
| base | −0.584 | 0.000 | −0.003 | 0.000 | – | 0.537 |
| 10 | −0.611 | 0.008 | −0.032 | −0.027 | 1.18 | 0.567 |
| 20 | −0.633 | 0.024 | −0.057 | −0.049 | 1.17 | 0.570 |
| 30 | −0.639 | 0.048 | −0.057 | −0.054 | 1.05 | 0.570 |
| 40 | −0.632 | 0.063 | −0.047 | −0.048 | 0.98 | 0.570 |
| 50 | −0.610 | 0.079 | −0.024 | −0.025 | 0.96 | 0.570 |
| 60 | −0.607 | 0.111 | −0.022 | −0.022 | 1.00 | 0.570 |
| 70 | −0.620 | 0.127 | −0.033 | −0.035 | 0.94 | 0.573 |
| 80 | −0.546 | 0.198 | +0.037 | +0.039 | 0.95 | 0.603 |
| 90 | −0.497 | 0.198 | +0.083 | +0.088 | 0.94 | 0.577 |
| 100 | −0.472 | 0.230 | +0.105 | +0.113 | 0.93 | 0.580 |
| released AZR | +0.784 | 0.976 | +1.216 | +1.355 | 0.90 | 0.633 |

- F dips for 30 steps, is flat to step 70, then rises from step 70 to 100 (+0.15 in 30 steps; by
  step 100 the re-run has closed 8% of the base → AZR gap in F).
- AZR's token becomes the argmax at a steadily growing share of decisive tokens from the start
  (0 → 23%, 29 of 126), including the steps where mean F falls: some tokens flip toward AZR while
  others move away. Per-token tracking is the next check.
- The change passes through (is mediated by) the 16 localized components throughout (patch_S ≈
  0.93–1.0 of patch_all once the change is non-trivial; mediation, not where the weights changed, see
  the steps 1–200 section), so the re-run builds up the same pathway as the released model, not a
  different one.
- Accuracy on the 300-problem sample stays within 0.57–0.60 (noisy).
- Consequence for attribution: the steps where F rises (71–100) are the interval to attribute;
  counterfactuals at k = 70 or 80 are more informative than k = 50.

### 7B math attribution: counterfactual gate PASSED at k = 50 and k = 80 (2026-11-21)

Run state: the 7B run was preempted at 06:48 on Nov 21 during step 131 and requeued (same job
3821056, resumes from the step-130 checkpoint; estimated start Nov 22 ~12:15). Kept checkpoints
10–130, batch dumps 1–131 (step 131 will be redone). The analysis of steps 101–130 no longer waits
for the run (jobs of "2026-11-21 noon" in `outputs/stage2/logs/jobs.txt`); the original chain jobs
fill in the remaining steps when the run ends (`afterany`).

Counterfactual (`outputs/stage2/counterfactual/azr_coder7b_logged/results.jsonl`; from θ_k, 384 of
the 3,840 samples logged in steps k+1..k+10, 3 AdamW updates, lr 1e-6, only the 16 localized
components trained, fp32). ΔF = change in the mean logit difference at the 126 math decisive tokens:

| condition | ΔF, k = 50 | ΔF, k = 80 |
|---|---|---|
| top-scored | +0.283 | +0.336 |
| top by score / (length × \|advantage\|) | +0.291 | +0.336 |
| highest mean advantage (reward only) | +0.002 | +0.148 |
| 6 random draws: mean (range) | +0.015 (−0.005 … +0.038) | +0.054 (−0.002 … +0.092) |
| lowest mean advantage | −0.016 | −0.122 |
| bottom by score / (length × \|advantage\|) | −0.284 | −0.311 |
| bottom-scored | −0.282 | −0.304 |

Top / bottom are +15 / −16 random-SDs from the random mean at k = 50 and +8 / −11 at k = 80; the
same ordering holds for each benchmark's tokens (GSM8K, MATH-500, Minerva, OlympiadBench); |Δθ| is
0.10–0.12 in every condition. So scores computed from self-generated *code* samples predict, causally,
the movement of the *math* mechanism. Caveat: components only (all-weight training in fp32 needs
more than 2 GPUs at 7B); the 3B gate used all weights and gave the same ordering in both modes.

Two things the 3B control did not show:
- **Summed scores track the measured dynamics.** Per 10-step interval (10 intervals, steps 1–100),
  Σ score vs measured ΔF: Pearson 0.93, Spearman 0.95 (3B, code target: −0.15 / 0.29). The three
  rise intervals (70–100) have sums 5–10× larger than any earlier interval. The random-draw mean of
  the counterfactual also follows the run (k = 50, flat: +0.015; k = 80, rising: +0.054).
- **The reward's relation to the math mechanism changes sign during training.** P(score > 0) for
  rewarded (advantage > 0) vs penalized samples: steps 1–30 (F dips) 0.37–0.49 vs 0.55–0.58 in every
  task type; steps 31–70 (flat) ≈ 0.5 vs 0.5; steps 71–100 (F rises) 0.56–0.65 vs 0.35–0.45. The
  reward-only counterfactual agrees: no effect of the highest-advantage samples at k = 50 (the
  lowest-advantage ones: −0.016, just below the random range), +0.148 / −0.122 at k = 80. Early on, what
  the reward promotes moves the model away from AZR's math behaviour; from about step 70 it moves
  toward it.

Which samples carry the rise (steps 71–100, 11,520 samples; descriptive, scores only):
- Share of the net summed score by task: pred_code_i (solver, abduction) 0.73 [0.57, 0.98]
  (bootstrap over steps), pred_code_o (solver, deduction) 0.15 [0.00, 0.29], pred_code_f (solver,
  induction) 0.01, the three proposer tasks 0.01–0.06 each (CIs include 0). pred_code_i leads in each
  of the three rise intervals (153k, 181k, 152k of 256k, 248k, 162k).
- Not outlier-driven (top 1% of samples hold 5.7% of |score|), but it is a net of large opposing
  terms: P(score > 0) is ≈ 0.5 for every task; for pred_code_i rewarded samples sum to +774k and
  penalized ones to −288k.
- Causal check queued (job 3843388): 384 random samples of a single task type at k = 80 and k = 50
  (`type_<task>` conditions).
Also queued: counterfactuals at k = 20 (dip; prediction: highest-advantage samples lower F), 70,
100, 120; attribution of steps 101–130; dynamics for 110–130; linearity check; content analysis.

### 7B results through step 130 (2026-11-21 afternoon)

Run: still requeued after the preemption at step 131; estimated restart slipped to Nov 23 ~10:30.

**Dynamics, steps 100–130** (`outputs/stage2/dynamics/`): F −0.472 / −0.446 / −0.432 / −0.362 at steps
100 / 110 / 120 / 130 (16% of the base → AZR gap closed by step 130); AZR's token argmax at 23 / 22 /
25 / 27% of decisive tokens; patch_S / patch_all 0.105 / 0.113, 0.134 / 0.138, 0.142 / 0.152,
0.210 / 0.223 (S share 0.93–0.97); greedy accuracy 0.580 / 0.583 / 0.567 / 0.587 (flat, noisy).

**Counterfactual at six checkpoints** (components only, 384 samples, ΔF):

| condition | k = 20 | 50 | 70 | 80 | 100 | 120 |
|---|---|---|---|---|---|---|
| top-scored | +0.189 | +0.283 | +0.336 | +0.336 | +0.347 | +0.375 |
| highest mean advantage | +0.019 | +0.002 | +0.184 | +0.148 | +0.011 | +0.102 |
| random mean (6 draws) | +0.006 | +0.015 | +0.031 | +0.054 | +0.011 | +0.052 |
| random min … max | −0.015 … +0.022 | −0.005 … +0.038 | −0.002 … +0.063 | −0.002 … +0.092 | −0.011 … +0.046 | −0.024 … +0.097 |
| lowest mean advantage | −0.009 | −0.016 | −0.155 | −0.122 | −0.052 | −0.033 |
| bottom-scored | −0.190 | −0.281 | −0.319 | −0.304 | −0.317 | −0.337 |

The gate (top > every random > bottom) passes at all six. The prediction made before the k = 20 run
(highest-advantage samples lower F in the dip) FAILED: +0.019, inside the random range. So the
reward has no detectable effect on F at k = 20, 50 and 100, and a clear one at k = 70 and 80
(weaker at 120). "The reward's relation to F changes sign" is too strong; what holds is that the
reward is unrelated to the math mechanism early and aligned with it around steps 70–90.
(Corrected in the steps 1–200 section: "no detectable effect" holds for both conditions at k = 20 and
for the highest-advantage condition at k = 50 and 100; the lowest-advantage samples lower F below
every random draw at every k ≥ 50, and the highest-advantage samples raise it above every random draw
at k = 70, 80, 120, 150 and 180.)

**Checks over 13 intervals (steps 1–130;** `analysis/attribution_azr_coder7b_logged_math7b_*.csv`**):**
measured ΔF vs first-order prediction from the 16 components' weight change: Pearson 0.98, sign
agreement 0.92, and the components' weights account for 0.117 of the 0.229 total ΔF (about half; the
rest is non-linearity and the other weights). Measured ΔF vs summed scores: Pearson 0.91, Spearman
0.95, sign agreement 0.85. Net score by task over steps 71–130: pred_code_i 0.71, pred_code_o 0.19,
others −0.01…+0.05.

**Task-type counterfactual (384 random samples of one task type, one draw each, seed 0):**

| task | ΔF, k = 50 | ΔF, k = 80 |
|---|---|---|
| pred_code_i (solver, abduction) | +0.027 | +0.145 |
| pred_code_o (solver, deduction) | −0.022 | −0.072 |
| pred_code_f (solver, induction) | −0.045 | +0.018 |
| gen_code_i / o / f (proposer) | −0.045 / +0.007 / −0.030 | −0.037 / +0.018 / +0.022 |
| mixed random draws (range) | −0.005 … +0.038 | −0.002 … +0.092 |

At k = 80, input-prediction samples raise F more than every mixed random draw (z ≈ +2.7), which
agrees with the scores; output-prediction samples lower it (z ≈ −3.8), which the summed scores do
not predict (their net score at k = 80 is positive). One draw per type, so replication with seeds
1 and 2 at k = 70, 80, 120 is queued (jobs of "task-type replication" in jobs.txt; results rows now
carry `seed`).

**Content (top vs bottom 5% by normalized score, 2,489 per side, of which the 1,633 top and 1,404
bottom rewarded samples are counted; `analysis/content_azr_coder7b_logged_steps1-130.csv`, re-created
on 2026-11-26 with `--steps 1 130` after the steps 1–200 run overwrote the untagged CSV).** Top-scored
samples promote inline code (" &#96;" z 38, "&#96;" 30, "&#96;.\n" 19, " &#96;[" 16), digits, "sum",
" For", " step", " **"; bottom-scored samples write code without backticks (" f" −15, " [" −11, the
counterparts of the top's "f" and " &#96;[") and narrate more (" code" −13, " snippet" −11, " I" −11,
" can" −11, " To" −8, "The" −8, " defines" −8). The answer/think tags, "<|endoftext|>" (z −7 to −12)
and " we" (−10; 1.51 per response in both groups) are bottom-enriched because rewarded bottom-scored
responses are shorter (210 vs 280 tokens; see the length offset in the steps 1–200 section). Much
stronger than at 3B (max |z| 38 vs 8), still descriptive.

### Relation to Mechanistic Data Attribution (MDA; Chen, Luo, Pan, arXiv 2601.21996, ICML 2026)

MDA is the reference method for our attribution (the paper cited in the proposal feedback). Read
on 2026-11-21: abstract, Sec. 3 to 4.1 and Appendices F.2.2 to L verbatim; Sec. 4.2 to 6 and
Appendices A to E not yet read verbatim (damping, per-sample normalization, Algorithm 1 details
still to check against the PDF and the released code, github.com/chenjianhuii/Mechanistic-Data-Attribution).
The EK-FAC settings were later taken from that code (commit faa0890; see the EK-FAC section).

MDA's score (their Eq. 2): I_MDA(z_train, D_probe) = −∇_θsub L(z_train)ᵀ Ĥ_θsub⁻¹ ∇_θsub f_probe(θ, D_probe),
with Ĥ the EK-FAC approximation of the Hessian inside the unit's parameter subspace θ_sub, defined by
a triple (monitoring metric μ, subspace projection π, probe function f_probe on D_probe).

| MDA | this project |
|---|---|
| unit: induction / previous-token head | the 16 components localized by cross-model patching |
| μ: prefix-matching score over training | F (margin of AZR's token at the 126 decisive tokens) per checkpoint |
| π: the head's parameters | the 13 MLPs' weights + q_proj rows and bias / o_proj columns of the 3 heads (`component_slices`) |
| f_probe: head's logit contribution on synthetic repeated sequences | mean logit difference (AZR's token vs the base's) at the decisive tokens |
| L(z_train): LM loss of a training sequence | policy-gradient loss −Σ_t A_t log π(y_t) of one logged rollout |
| Ĥ⁻¹: EK-FAC | identity (our score is MDA's Eq. 2 with Ĥ = I, i.e. first order) |
| critical window [t_start, t_end] where the unit forms, all training data in it | steps 71–200, where F rises (69% of the rise after step 130; all 3,840 samples per 10 steps); all 200 steps scored |
| validation: delete or repeat top-influence samples in training vs the same number of random samples; emergence slows / speeds up | short retraining from θ_k on top / bottom / random / reward-only subsets; F moves up / down / not |
| models: Pythia 14M–160M retrained (causal), OLMo-2 1B / 7B (tracing only) | Qwen2.5-Coder-7B under AZR self-play (causal tests at 7B), 3B control |

Differences to state in the paper: (1) no curvature correction; (2) RL objective with logged
advantages instead of the LM loss; (3) the unit comes from cross-model patching of a behavioural
difference, not from a known circuit type; (4) our causal test is local (a few updates from a
checkpoint), MDA's is a full re-training with data removed or repeated; (5) the unit's subspace is
large: 13 MLPs and 3 heads, about 41% of the non-embedding weights, where MDA's unit is one head. A
neuron-level unit of 1,024–4,096 neurons (0.2–0.7% of the weights) now exists (stage2_neurons.md); the
attribution has not been rerun on it yet.
Added as an ablation: an
EK-FAC-preconditioned score on the same subspace at k = 80 and k = 120 (and 3B k = 30), compared to
the identity version by rank correlation and by the same counterfactual (results in the EK-FAC section).

### Task-type counterfactual, replicated (2026-11-21 evening)

384 random samples of one task type, seeds 0 / 1 / 2 (ΔF; components only):

| task | k = 70 | k = 80 | k = 120 |
|---|---|---|---|
| pred_code_i (solver, abduction) | +0.104 / +0.138 / +0.107 | +0.145 / +0.139 / +0.165 | +0.123 / +0.071 / +0.110 |
| pred_code_o (solver, deduction) | +0.063 / +0.024 / +0.087 | −0.072 / +0.039 / +0.016 | +0.049 / +0.074 / +0.104 |
| pred_code_f (solver, induction) | −0.023 / −0.027 / −0.034 | +0.018 / +0.055 / +0.045 | +0.019 / +0.057 / +0.045 |
| gen_code_i | +0.029 / +0.025 / −0.005 | −0.037 / +0.006 / −0.024 | −0.058 / +0.008 / +0.007 |
| gen_code_o | +0.068 / −0.026 / −0.054 | +0.018 / +0.027 / +0.014 | +0.022 / −0.017 / −0.027 |
| gen_code_f | +0.008 / +0.101 / +0.093 | +0.022 / +0.032 / −0.006 | −0.020 / −0.005 / −0.024 |
| mixed random, 6 draws: mean (min … max) | +0.031 (−0.002 … +0.063) | +0.054 (−0.002 … +0.092) | +0.052 (−0.024 … +0.097) |

Input prediction replicates: 8 of 9 draws are above every mixed random draw at the same checkpoint
(means +0.116 / +0.149 / +0.101 vs +0.031 / +0.054 / +0.052). The negative effect of output
prediction at k = 80 (seed 0) does not replicate; output prediction is at the mixed random level on
average (means +0.058 / −0.006 / +0.075 vs +0.031 / +0.054 / +0.052: above at k = 70 and 120, below
at k = 80; 3 of 9 draws above every mixed random draw, 1 below every one). Proposer tasks are at or
below the random mean except gen_code_f at k = 70 (mean +0.067; seeds 1 and 2 above every mixed random
draw). So at k = 70, 80 and 120 the solver's abduction task is the only task type that moves the
math mechanism more than a random batch at every checkpoint, in the scores and causally (output
prediction, gen_code_f and, in one draw at k = 70, gen_code_o exceed the random level only at some
checkpoints or seeds). At k = 150 this no longer holds causally, and at k = 180 abduction cannot be told
apart from the mixed random draws, although its scores stay above the pool mean at both: see the
task-type results in the steps 1–200 section.

### EK-FAC variant of the score (MDA's curvature term)

`src/stage2/ekfac.py` (tests: `tests/test_ekfac.py`, 5 passing), `scripts/stage2_ekfac.py`,
`stage2_counterfactual.py --score-col score_ekfac`. Settings follow the MDA authors' code
(github.com/chenjianhuii/Mechanistic-Data-Attribution, commit faa0890): block-diagonal EK-FAC per
linear map, Fisher with labels sampled from the model, token-level A and S with 1e-6 jitter,
sequence-level eigenvalue fit, damping λ + 0.1·mean(λ) clamped at 1e-5. Ours: response positions
only, head slices as blocks (bias as an input column), eigendecomposition in float64, 512 logged
rollouts per pass from steps k+1..k+10. As of Nov 21: run on 3B first (k = 30, job 3847745) to
validate the pipeline; the 7B runs (k = 80, 120; 68.5 GB of factors, 2 A100-80GB) waited for the
per-user A100 cap, which the 7B training run (restarted Nov 21 17:32 from step 130) and FaithEvo
filled. All of these finished; results below.

**EK-FAC on 3B, k = 30 (code target; job 3847745, 54 min on one 40 GB slice).** 45 blocks, 21.6 GB
of factors, 512 rollouts (573,621 tokens) per pass; no eigenvalue is clamped (mean λ ≈ 1e-3 per
block); cos(∇F, H⁻¹∇F) = 0.48. The identity score recomputed in this run matches the earlier one
(Pearson 0.999). EK-FAC vs identity score over 3,840 samples: Spearman 0.68, sign agreement 0.78;
overlap of the top / bottom 384: 219 / 188 (38 expected by chance). EK-FAC ranks more solver
input-prediction samples at the top (146 vs 86 of 384).

Counterfactual at k = 30, components only, same protocol (jobs 3848521, 3848544):

| ranking | top | top (normalized) | bottom | bottom (normalized) |
|---|---|---|---|---|
| identity (H = I) | +0.0786 | +0.0894 | −0.0698 | −0.0776 |
| EK-FAC (MDA) | +0.0776 | +0.0885 | −0.0685 | −0.0781 |
| 6 random draws | −0.002 … +0.022 | | | |

The two rankings select different samples (about 45% of each set differs) and move F by the same
amount, within 2% (random-draw SD 0.009). On this test the curvature term neither helps nor hurts.
The all-weights version (3848522, on an 80 GB GPU) is in the results below. Fixed since: `target_value` indexed
the last hidden state on the lm_head's device, which failed when a model is split over GPUs with
the two on different devices (the committed version moves the hidden states to the lm_head's device).

**EK-FAC results (2026-11-22).** Counterfactual ΔF, 384 samples, same protocol, ranking by the identity
score vs by the EK-FAC (MDA) score:

| model, k, trained | ranking | top | top (norm.) | bottom | bottom (norm.) | random (6 draws) |
|---|---|---|---|---|---|---|
| 3B, 30, all weights | identity | +0.283 | +0.313 | −0.207 | −0.225 | −0.001 … +0.075 |
| | EK-FAC | +0.267 | +0.282 | −0.197 | −0.227 | |
| 3B, 30, components | identity | +0.079 | +0.089 | −0.070 | −0.078 | −0.002 … +0.022 |
| | EK-FAC | +0.078 | +0.088 | −0.069 | −0.078 | |
| 7B, 80, components | identity | +0.336 | +0.336 | −0.304 | −0.311 | −0.002 … +0.092 |
| | EK-FAC | +0.343 | +0.356 | −0.313 | −0.322 | |
| 7B, 120, components | identity | +0.375 | +0.394 | −0.337 | −0.348 | −0.024 … +0.097 |
| | EK-FAC | +0.393 | +0.391 | −0.356 | −0.374 | |

7B fits (jobs 3848557, 3848559): 512 rollouts (636k / 719k tokens), ~1 h each on 2 A100-80GB, no
eigenvalue clamped, cos(∇F, H⁻¹∇F) = 0.47. Identity vs EK-FAC scores at 7B: Spearman 0.78 / 0.79,
sign agreement 0.81 / 0.82, top-384 overlap 233 / 244, bottom 240 / 230 (38 by chance). Net share of
pred_code_i in the summed score: 0.73 → 0.65 (k = 80), 0.60 → 0.54 (k = 120) under EK-FAC.

Reading: the curvature term changes which samples rank highest (35–50% of each set) but not how much
the selected sets move F: EK-FAC is within 10% of the identity score in every comparison (within
±6% in 14 of 16), slightly better at 7B (+2–7% in 7 of 8 cells), slightly worse at 3B with all
weights (−10% to +1%). The findings (gate,
abduction share) do not depend on the curvature approximation.

Run state: preempted a second time at 22:24 on Nov 21 during step 161 (kept checkpoints up to 150;
verl checkpoint at 160 exists but its bf16 copy was not made before the kill; the sidecar converts it
on restart). Requeued; waiting for the per-user A100 cap (12 A100s in use by FaithEvo jobs under the
`gpu` and `cs_dept` QOS); Slurm's estimated start Nov 22 22:28.

### 7B run complete: steps 1–200 (2026-11-25)

**Run.** Job 3821056 was preempted three times (during steps 131 and 161, and once more 46 min
after a restart on Nov 22, 12:58–13:44). Its last segment resumed from the step-160 verl checkpoint
on Nov 22 at 15:51 and finished at 23:00 (exit 0): 200 steps, bf16 HF copies of steps 10–200 (every
10 steps) and a batch dump per step. Built-in validation (greedy) at step 200: CRUXEval-O 0.645,
CRUXEval-I 0.589, LiveCodeBench 0.516. The final validation of the same weights gave 0.632 / 0.586 /
0.526, so these numbers move by about ±0.01 between runs (step 10, from the earlier log segment, since
overwritten: 0.525 / 0.490 / 0.363). The jobs chained after the run (attribution of the remaining
steps, `--checkpoints-only`, dynamics, the CPU check and the content analysis; ids in
`outputs/stage2/logs/jobs.txt`) finished on Nov 23. The chained k = 100 counterfactual (3826565)
found its conditions already done by 3843383 and exited.

**Dynamics, steps 100–200** (`outputs/stage2/dynamics/`; F = mean margin of AZR's token at the 126
decisive tokens, as in the steps 10–100 table. The attribution checks and counterfactuals below use
the mean logit difference instead, which rises +0.730 from the base to step 200 against +0.717 here.
Gap closed = (F − F_base) / (F_AZR − F_base)):

| step | F | gap closed | AZR token argmax | patch_S | patch_all | S share | greedy acc |
|---|---|---|---|---|---|---|---|
| 100 | −0.472 | 0.08 | 0.230 | +0.105 | +0.113 | 0.93 | 0.580 |
| 110 | −0.446 | 0.10 | 0.222 | +0.134 | +0.138 | 0.97 | 0.583 |
| 120 | −0.432 | 0.11 | 0.246 | +0.142 | +0.152 | 0.93 | 0.567 |
| 130 | −0.362 | 0.16 | 0.270 | +0.210 | +0.223 | 0.94 | 0.587 |
| 140 | −0.268 | 0.23 | 0.341 | +0.303 | +0.317 | 0.96 | 0.610 |
| 150 | −0.192 | 0.29 | 0.381 | +0.370 | +0.394 | 0.94 | 0.593 |
| 160 | −0.117 | 0.34 | 0.429 | +0.442 | +0.468 | 0.95 | 0.593 |
| 170 | −0.090 | 0.36 | 0.437 | +0.463 | +0.494 | 0.94 | 0.593 |
| 180 | −0.029 | 0.41 | 0.484 | +0.524 | +0.555 | 0.94 | 0.613 |
| 190 | +0.054 | 0.47 | 0.524 | +0.604 | +0.639 | 0.95 | 0.613 |
| 200 | +0.133 | 0.52 | 0.556 | +0.675 | +0.717 | 0.94 | 0.630 |
| released AZR | +0.784 | 1.00 | 0.976 | +1.216 | +1.355 | 0.90 | 0.633 |

- F rises faster after step 130: +0.071 per 10 steps over steps 130–200 vs +0.043 over steps
  70–130, so 69% of the rise from the base to step 200 (+0.717) comes after step 130. At step 200
  the re-run has closed 52% of the base → AZR gap in F, and AZR's token is the argmax at 70 of the 126
  decisive tokens.
- The change in F still passes through the 16 localized components: patching only their outputs
  from each checkpoint into the base gives 0.94–0.96 of the all-component patch (S share) at every
  checkpoint from step 130 on. This measures mediation, not where the weights changed: the 16
  components' own weight change predicts 0.32 of the 0.73 total ΔF (linearity check below).
- Greedy accuracy on the fixed 300-problem sample moves up late: 0.567–0.603 at steps 10–130,
  0.593–0.630 at steps 140–200. At step 200 it is within one problem of the released AZR (189 vs 190
  of 300) while F has closed about half the gap. But step 200 is still below AZR on GSM8K (0.87 vs
  0.90) and MATH-500 (0.70 vs 0.74); the pooled match comes from OlympiadBench (0.32 vs 0.26), where
  even step 10 (0.28) scores above the released model. With 100 problems per benchmark and no stored
  per-problem results, this is suggestive only.

**Attribution checks over all 20 intervals** (steps 1–200; F is the logit-difference target, ΔF its
measured change per 10-step interval). Correlations and linearity are from
`analysis/attribution_azr_coder7b_logged_math7b_{intervals,summary}.csv`. Task shares, CIs, interval
leaders and reward alignment are from `scripts/stage2_attribution_windows.py`, which writes
`analysis/attribution_azr_coder7b_logged_math7b_{windows,window_diffs,interval_tasks}.csv` from the
per-step scores in `attribution/azr_coder7b_logged_math7b/` (on /scratch only, not in git).
- Linearity: measured ΔF vs the first-order prediction from the 16 components' weight change,
  Pearson 0.97, Spearman 0.95, sign agreement 0.95. The components' weight change predicts 0.32 of
  the 0.73 total ΔF (44%; steps 1–130: 0.117 of 0.229).
- Summed scores vs measured ΔF over the 20 intervals: Pearson 0.72, Spearman 0.78, sign agreement
  0.90 (16 of the 20 ΔF and 16 of the 20 sums are positive, so always predicting a rise would give
  0.80). Steps 1–130 (13 intervals): 0.91 / 0.95 / 0.85. Steps 131–200 (7 intervals): every ΔF and
  every summed score is positive, so the sign agreement there (1.00) carries no information, and the
  size is not tracked (Pearson 0.53, p = 0.22; Spearman 0.64, p = 0.12). Steps 131–140 have the
  largest summed score of the run (389k, ΔF +0.094), while steps 141–150 and 151–160 (ΔF +0.077 and
  +0.075) sum to 50k and 48k.
- Share of the net summed score by task. 95% bootstrap CIs (20,000 resamples) over steps, then over
  whole 10-step intervals (the steps of an interval share one checkpoint; there are only 6 and 7
  intervals in the two windows and 20 in steps 1–200, so the interval CIs are rough). Steps 1–70 get
  no column of their own (they are in the steps 1–200 column): their net sum is near zero (32k, 95% CI
  [−127k, +193k], against about 1M in each later window), so per-task shares there are meaningless.

  | task | steps 71–130 | steps 131–200 | steps 1–200 |
  |---|---|---|---|
  | pred_code_i (solver, abduction) | 0.71 [0.57, 0.92] / [0.63, 0.83] | 0.50 [0.36, 0.68] / [0.34, 0.65] | 0.62 [0.51, 0.76] / [0.51, 0.76] |
  | pred_code_o (solver, deduction) | 0.19 [0.06, 0.33] / [0.03, 0.35] | 0.28 [0.15, 0.43] / [0.21, 0.46] | 0.24 [0.14, 0.34] / [0.13, 0.36] |
  | pred_code_f (solver, induction) | 0.03 [−0.13, 0.15] / [−0.08, 0.12] | 0.15 [0.01, 0.27] / [−0.03, 0.34] | 0.09 [−0.02, 0.18] / [−0.02, 0.21] |
  | gen_code_i (proposer) | 0.04 [−0.07, 0.14] / [−0.06, 0.17] | 0.08 [−0.04, 0.19] / [−0.01, 0.19] | 0.03 [−0.06, 0.10] / [−0.07, 0.10] |
  | gen_code_o (proposer) | −0.01 [−0.14, 0.09] / [−0.13, 0.06] | 0.01 [−0.09, 0.10] / [−0.12, 0.10] | −0.02 [−0.11, 0.05] / [−0.13, 0.04] |
  | gen_code_f (proposer) | 0.05 [−0.08, 0.18] / [−0.08, 0.20] | −0.03 [−0.16, 0.09] / [−0.23, 0.08] | 0.05 [−0.04, 0.14] / [−0.05, 0.17] |

  The point estimates move from abduction toward deduction and induction in steps 131–200, but the
  changes between the two windows are marginal for abduction and inside the noise for the others
  (131–200 minus 71–130, step / interval bootstrap: pred_code_i −0.21 [−0.46, +0.02] / [−0.40, −0.04],
  pred_code_o +0.09 [−0.10, +0.29] / [−0.09, +0.32], pred_code_f +0.12 [−0.06, +0.33] / [−0.08, +0.34];
  `analysis/attribution_azr_coder7b_logged_math7b_window_diffs.csv`). Abduction keeps the largest share and leads in 4 of the 7 late intervals; the other
  3 leads are narrow (deduction by 7k over gen_code_i in steps 151–160 and by 4k over abduction in
  191–200; gen_code_i by 1k over gen_code_o in 161–170). In steps 161–170, the late interval with the
  smallest ΔF (+0.027) and the smallest summed score (+40k), abduction's net score is negative (−17k).
- Reward alignment by the scores: P(score > 0) for rewarded vs penalized samples is 0.47 vs 0.54
  (steps 1–70), 0.57 vs 0.44 (71–130) and 0.61 vs 0.40 (131–200), with rewarded samples ahead in 6 of
  the 7 late intervals. In steps 161–170 the relation reverses (0.49 vs 0.55; rewarded samples' scores
  sum to −69k, penalized ones' to +108k), and in steps 191–200 it narrows (0.55 vs 0.45). This is
  first-order and descriptive; for the causal reward-only control see the late-phase counterfactuals
  below.

**Content of top- vs bottom-scored samples** (`scripts/stage2_content.py`, view "promoted": response
tokens of positive-advantage samples only; `analysis/content_azr_coder7b_logged.csv` for steps 1–200,
`content_azr_coder7b_logged_steps1-130.csv` and `_steps131-200.csv` for the two windows). Top vs bottom
5% by normalized score of the 76,672 samples with a non-zero score (the 128 zero-advantage samples
score 0 and are dropped): 3,833 per side, of which the 2,591 top and 2,061 bottom samples with
positive advantage are counted.
- Length offset first: counted bottom-scored responses are shorter than top-scored ones (232 vs 311
  tokens pooled, 210 vs 280 in steps 1–130, 296 vs 385 in steps 131–200). The log-odds compares each
  token's share of all tokens, so any token used about equally often per response comes out
  bottom-enriched: the answer/think tags and "<|endoftext|>" (exactly 1 or 2 per response in both
  groups; z −9 to −14 pooled) and " we" (1.64 vs 1.65 per response, z −13). Bottom-side z values are
  inflated and top-side ones deflated by the same offset, so per-response rates are the safer read.
- Steps 1–200 pooled: the ranking resembles the steps 1–130 one, partly by construction (the pooled
  sets contain every sample of the steps 1–130 analysis, 65% of each side). Top-scored samples quote
  code inline far more often (" &#96;" z 42, "&#96;" 31, "&#96;.\n" 21, " &#96;[" 17; 6.4 vs 2.5 " &#96;"
  per response) and use more list, bold and LaTeX markup (" -" 20, " **" 20, " \\(" 12). Bottom-scored
  samples write code without backticks (" [" −15, " f" −14, the counterparts of the top's " &#96;[" and
  "f") and narrate more (" code" −14, " I" −13, " can" −13, " snippet" −12); per response they use these
  tokens 1.2–1.3 times as often and " I" twice as often, so about half of each z is the length offset.
- Steps 131–200 alone (1,344 per side; 1,005 top and 631 bottom counted): markup leads the top list
  (double space 18, " **" 17, " -" 15), ahead of inline code (" &#96;" 13; 9.1 vs 5.5 per response) and
  LaTeX (" \\(" 11). Against steps 1–130 the inline-code contrast weakens (" &#96;" z 38 → 13), the list
  and bold formatting already enriched there (double space 14, " -" 12, " **" 8) moves to the top, and
  LaTeX joins it (z 3 → 11). On the bottom side, " code", " snippet" and " I" are no longer enriched
  (z −1.5, −1.5, −2.6; per response 0.47 vs 0.41, 0.41 vs 0.36, 0.05 vs 0.06), and the tokens that now
  lead it (" we" −8, " string" −7, the answer tags) occur as often per response in both groups
  (" we" 1.97 vs 2.03, " string" 2.15 vs 2.14), so they reflect the length offset, not content.

**Late-phase counterfactuals.** The last tested checkpoint was k = 120, but 69% of the rise in F,
and the weaker score tracking, come after step 130. Same protocol at k = 150 (steps 151–160: summed
score 48k for ΔF +0.075) and k = 180 (steps 181–190: 167k for ΔF +0.085 in the logit difference,
+0.084 in the margin table): per condition, 384 of the 3,840 samples logged in steps k+1..k+10, 3
AdamW updates on mini-batches of 128, lr 1e-6, only the 16 components trained (fp32 weights and
optimizer state, bf16 autocast in the training passes, F evaluated in fp32); the 12 standard
conditions, then the six task types with seeds 0, 1 and 2. Jobs 3920074 (k = 150) and 3920075
(k = 180) on dgx001 (`gpuq`), 4 A100-40GB each (`--device-map auto`; the same total GPU memory as the
earlier 2 × A100-80GB runs; about 195 s per condition); submit scripts in
`outputs/stage2/logs/submit_s2_cf7b_k{150,180}_late.sh`. Results:
`counterfactual/azr_coder7b_logged/results.jsonl`.

**Results, standard conditions** (seed 0; ΔF of the logit-difference target; the six earlier
checkpoints repeated for comparison):

| condition | k = 20 | k = 50 | k = 70 | k = 80 | k = 100 | k = 120 | k = 150 | k = 180 |
|---|---|---|---|---|---|---|---|---|
| top-scored | +0.189 | +0.283 | +0.336 | +0.336 | +0.347 | +0.375 | +0.303 | +0.265 |
| top by score / (length × \|advantage\|) | +0.205 | +0.291 | +0.336 | +0.336 | +0.355 | +0.394 | +0.311 | +0.278 |
| highest mean advantage (reward only) | +0.019 | +0.002 | +0.184 | +0.148 | +0.011 | +0.102 | +0.102 | +0.125 |
| random mean | +0.006 | +0.015 | +0.031 | +0.054 | +0.011 | +0.052 | +0.015 | +0.042 |
| random min … max | −0.015 … +0.022 | −0.005 … +0.038 | −0.002 … +0.063 | −0.002 … +0.092 | −0.011 … +0.046 | −0.024 … +0.097 | −0.004 … +0.038 | +0.002 … +0.086 |
| lowest mean advantage | −0.009 | −0.016 | −0.155 | −0.122 | −0.052 | −0.033 | −0.093 | −0.123 |
| bottom by score / (length × \|advantage\|) | −0.204 | −0.284 | −0.324 | −0.311 | −0.311 | −0.348 | −0.302 | −0.265 |
| bottom-scored | −0.190 | −0.281 | −0.319 | −0.304 | −0.317 | −0.337 | −0.295 | −0.261 |
| top / bottom in random SDs | +13 / −14 | +15 / −16 | +13 / −15 | +8 / −11 | +13 / −13 | +7 / −8 | +15 / −16 | +6 / −9 |

- The gate (top > every random draw > bottom) passes at k = 150 and 180, for pooled F and for each
  benchmark's tokens, as at the six earlier checkpoints; |Δθ| is 0.10–0.12 in every condition. The
  top-scored samples move F by +0.303 at k = 150 although steps 151–160 had a small summed score
  (48k for ΔF +0.075), so the per-sample ranking still works where interval sums track ΔF poorly.
  Random draws from those steps also move F little (mean +0.015, as at k = 50), and over steps
  131–200 the summed scores follow the 16 components' own first-order weight-change prediction
  (Spearman 0.93, Pearson 0.77) better than the measured ΔF (0.64, 0.53); for steps 151–160 that
  prediction is 0.025 of the +0.075. So the weak tracking more likely reflects the part of ΔF that
  the components' first-order change does not carry (other weights, non-linearity, the run's own
  optimizer state) than an artifact of summing scores.
- The reward-only control is aligned with F in the late phase: the highest-advantage samples beat
  every random draw at k = 150 (+0.102) and 180 (+0.125), and the lowest-advantage samples fall below
  every random draw (−0.093, −0.123). Over all eight checkpoints the highest-advantage condition is
  above the random range at k = 70, 80, 120 (barely), 150 and 180 and inside it at 20, 50 and 100,
  while the lowest-advantage condition is below the random range at every checkpoint from k = 50 on
  (at k = 50 and 100 only by 1.7 and 2.5 random SDs). So the earlier reading "no detectable effect at
  k = 20, 50 and 100" holds for both conditions at k = 20 and for the highest-advantage condition at
  50 and 100. At k = 180 the reward-only effect is about half the top-scored one in raw ΔF (+0.125 vs
  +0.265) and about a third of it beyond the random mean (+0.083 vs +0.223); the raw ratio is highest
  at k = 70 (0.55).
- Task types at k = 150 and 180: below.

**Results, task types** (384 random samples of one task type logged in steps k+1..k+10, seeds 0, 1
and 2, same protocol; k = 70, 80 and 120 repeated from the replicated table above;
`scripts/stage2_cf_tasks.py` writes `analysis/cf_task_types_azr_coder7b_logged.csv`):

| task | k = 70 | k = 80 | k = 120 | k = 150 | k = 180 |
|---|---|---|---|---|---|
| pred_code_i (solver, abduction) | +0.104 / +0.138 / +0.107 | +0.145 / +0.139 / +0.165 | +0.123 / +0.071 / +0.110 | −0.006 / +0.007 / −0.011 | +0.060 / +0.037 / +0.024 |
| pred_code_o (solver, deduction) | +0.063 / +0.024 / +0.087 | −0.072 / +0.039 / +0.016 | +0.049 / +0.074 / +0.104 | +0.049 / +0.047 / −0.007 | +0.042 / +0.007 / +0.026 |
| pred_code_f (solver, induction) | −0.023 / −0.027 / −0.034 | +0.018 / +0.055 / +0.045 | +0.019 / +0.057 / +0.045 | −0.012 / +0.001 / −0.014 | +0.027 / −0.034 / −0.030 |
| gen_code_i (proposer) | +0.029 / +0.025 / −0.005 | −0.037 / +0.006 / −0.024 | −0.058 / +0.008 / +0.007 | +0.032 / +0.018 / +0.017 | +0.027 / +0.019 / +0.029 |
| gen_code_o (proposer) | +0.068 / −0.026 / −0.054 | +0.018 / +0.027 / +0.014 | +0.022 / −0.017 / −0.027 | +0.052 / −0.046 / −0.029 | +0.028 / +0.025 / +0.015 |
| gen_code_f (proposer) | +0.008 / +0.101 / +0.093 | +0.022 / +0.032 / −0.006 | −0.020 / −0.005 / −0.024 | −0.006 / +0.002 / −0.023 | +0.039 / −0.011 / +0.016 |
| mixed random, 6 draws: mean (min … max) | +0.031 (−0.002 … +0.063) | +0.054 (−0.002 … +0.092) | +0.052 (−0.024 … +0.097) | +0.015 (−0.004 … +0.038) | +0.042 (+0.002 … +0.086) |

- Abduction's excess over a random batch, clear at k = 70, 80 and 120 (8 of 9 draws above every mixed
  random draw), is gone at k = 150 and not detectable at k = 180. At k = 150 its three draws (−0.006,
  +0.007, −0.011) are below the mixed random mean (+0.015; difference −0.018, Welch 95% CI −0.041 to
  +0.004). At k = 180 its mean (+0.040) equals the mixed random mean (+0.042; 95% CI of the difference
  −0.044 to +0.041), but that baseline is high: the six mixed batches' own mean scores average +74
  against a pool mean of +44 (two of them +157 and +150), and those two give the two largest mixed ΔF.
  At k = 150 output prediction has the highest mean (+0.030: +0.049 and +0.047, above every mixed
  random draw, and −0.007), 0.007 above gen_code_i (+0.023); one gen_code_o draw (+0.052) is also
  above every mixed random draw. So the earlier conclusion that abduction is the one task type above a
  random batch holds at k = 70, 80 and 120 (at k = 50 its single draw, +0.027, is inside the random
  range).
- The scores order these effects within each checkpoint (a post-hoc check;
  `analysis/cf_task_types_azr_coder7b_logged.csv` and `_checkpoints.csv`). Per batch: a trained batch's
  own mean score against its ΔF, over the single-task and mixed random batches of a checkpoint (24
  batches; 12 at k = 50), gives Spearman +0.97, +0.96, +0.89, +0.95, +0.90 and +0.78 at k = 50, 70, 80,
  120, 150 and 180. Per task: a task's mean score in the pool minus the pool's mean, against its mean
  ΔF minus the mixed random mean, gives +0.37 (one seed), +1.00, +0.60, +0.77, +0.94 and +0.83; pooled
  over the 30 three-seed cells +0.87 (one-sided permutation p < 10⁻⁴ with task labels permuted within
  each checkpoint; +0.83 with ranks taken within each checkpoint). The task with the highest mean score
  also has the highest mean ΔF at every checkpoint (abduction; output prediction at k = 150), but this
  is one persistent pattern plus one switch, and the leads at k = 50, 150 and 180 (+0.020 from one
  seed, +0.007, +0.015) are within seed noise (SE of a difference between two 3-seed means 0.023). The
  scores order the batches but do not give the size of their effect: at k = 180 abduction's pool mean
  score is 3.1 times the pool's, yet its ΔF is at the mixed level, and with AdamW the update size is
  nearly the same for every batch (|Δθ| 0.10–0.12).
