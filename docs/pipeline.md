# Stage 1 pipeline

All commands run from the repo root after `source env.sh` (see [setup.md](setup.md)). Fixed settings
(models, prompt, stop strings and ids, sampling, vLLM) come from
[`configs/stage1.yaml`](../configs/stage1.yaml); the sections below name the block they use. Runtimes
are Slurm wall-clock times of the Stage 1 jobs on one A100-80GB (`sacct`), or the GPU times recorded
in the reports. "OneDrive" marks outputs that aren't in git (contents in
[`PACKAGING_INVENTORY.md`](../PACKAGING_INVENTORY.md) §7). For why each choice was made, see
[decisions.md](decisions.md).

The instructions each step was built from are in [`docs/specs/`](specs/) (listed, in issue order, in
[specs/README.md](specs/README.md)). Later specs supersede parts of earlier ones; where they disagree,
[decisions.md](decisions.md) and this file describe what was actually run. Each section below links its specs.

```mermaid
flowchart TD
    S0["S0 splits, weight audit, AceCoder<br/>splits/discovery.jsonl, weight_diff*, acecoder-base-rule-bf16/"]
    S1["S1 greedy reproduction + GSM8K gate<br/>reports/qwenboxed_results.md"]
    S2["S2 discovery sampling, p̂, selection<br/>samples_qwenboxed/ (OneDrive), phat_qwenboxed.csv,<br/>selected_problems_qwenboxed.jsonl (152)"]
    S3a["3a traces<br/>step3_traces.jsonl"]
    S3b["3b margins (3 models)<br/>margins/ (OneDrive)"]
    S3cd["3c/3d candidates + base-branch continuations<br/>step3_continuations/ (OneDrive)"]
    S3e["3e statistics<br/>divergence_tokens.parquet (1,044 rows), step3/*.csv"]
    S3f["3f matched control (AZR branch)<br/>decisive column (126), step3/step3f_*.csv"]
    SK["Skill analysis + follow-ups<br/>skill/, skill/followups/"]
    S0 --> S1 --> S2 --> S3a --> S3b --> S3cd --> S3e --> S3f
    S2 --> SK
```

GPU steps: S0 AceCoder validation, S1, S2 sampling, 3b, 3c/3d, 3f. Everything else runs on CPU.

## S0: splits, weight audit, AceCoder

**Purpose:** fix the discovery / held-out split, recover AceCoder, and measure how far each RL model moved
from the base.

**Specs:** [`stage1_agent_instructions.md`](specs/stage1_agent_instructions.md) (Step 0, AceCoder recovery; the split is under its Step 2).

**Commands:**
```bash
python scripts/build_stage1_splits.py          # CPU, seconds
python scripts/convert_acecoder_gguf.py        # CPU, ~32 GB RAM (see setup.md §4)
python scripts/weight_audit.py                 # CPU, streams tensors; ~2 min
python scripts/validate_acecoder.py            # GPU, ~1.5 min
```
Stage 1 ran these as one-off jobs (`sbatch --wrap` / `srun`), not from a `slurm/` script.

**Inputs → outputs:**
- the AZR-repo benchmark files (`$AZR_REPO_DIR`, `configs/stage1.yaml: azr_repo`) →
  `outputs/stage1/splits/{discovery,heldout}.jsonl`, `split_meta.json`. Seed 0, 50/50 stratified by
  benchmark: 1,383 / 1,383 problems (GSM8K 659, MATH-500 250, Minerva 136, OlympiadBench 338 in discovery).
- the pinned GGUF → `$ACECODER_MODEL_DIR` with `conversion_meta.json` (not in git or OneDrive; rebuild it this way).
- base, AZR, AceCoder checkpoints → `outputs/stage1/weight_diff.csv`, `weight_diff_special.csv`,
  `weight_diff_summary.json`, `weight_diff_{azr,acecoder}_heatmap.png`.
- converted AceCoder vs base → `outputs/stage1/acecoder_functional_check.json`.

**Settings:** `models` block.

**Output:** [`reports/stage1_summary.md`](../reports/stage1_summary.md), section "Step 0". Mean
relative Frobenius change per tensor: AZR 6.17e-4, AceCoder 1.69e-4.

## S1: greedy reproduction and GSM8K gate

**Purpose:** check that the shared prompt and the unmodified harness reproduce the published numbers
(base and AceCoder within 3 points), and that the base is above 70% on GSM8K.

**Specs:** [`stage1_agent_instructions.md`](specs/stage1_agent_instructions.md), [`stage1_resume_instructions.md`](specs/stage1_resume_instructions.md), [`qwen_boxed_switch_instructions.md`](specs/qwen_boxed_switch_instructions.md); the last one is current (prompt, grader, reproduction, gate; stop strings per decisions.md P3).

**Commands:**
```bash
# OlympiadBench (675 problems), greedy; one job per model
sbatch -J qb_repro_base --export=ALL,MODEL=base,MODE=repro slurm/stage1_qwenboxed.slurm
#   ... same with MODEL=acecoder and MODEL=azr
# GSM8K discovery problems (659), greedy
sbatch -J qb_gate_base --export=ALL,MODEL=base,MODE=gate slurm/stage1_qwenboxed.slurm
#   ... same with MODEL=acecoder and MODEL=azr
python scripts/report_qwenboxed.py             # CPU; writes the summary section
```

**MATH-500 is different.** The MATH-500 greedy numbers come from an earlier qwen-boxed run made by the
now-archived `elicitation` mode (`archive/slurm/stage1_elicitation.slurm`,
`archive/scripts/run_stage1_generation_azrboxed.py --mode elicitation --benchmarks math500`). It was
re-graded on CPU with the pure harness:
```bash
python scripts/regrade_harness.py              # default --run prompt_elicitation
```
That run set no stop token ids; it made no difference, because none of its 1,500 outputs emitted
`<|im_end|>` (`reports/qwenboxed_results.md`). To redo MATH-500 with the current script, use
`python scripts/run_stage1_generation.py --mode repro --model <m> --benchmarks math500`. This hasn't been
run, so it's untested against the reported numbers.

**Inputs → outputs:** benchmark files (`$AZR_REPO_DIR`), `splits/discovery.jsonl` (gate) →
`outputs/stage1/repro_qwenboxed/<model>/`, `gsm8k_gate_qwenboxed/<model>/`,
`prompt_elicitation/<model>/{results,grades_harness}.jsonl`. The `results.jsonl` files are on OneDrive;
each `run_meta.json` is in git.

**Settings:** `prompt`, `stop`, `sampling.greedy` (T = 0, max 16,000 tokens), `vllm`
(`max_model_len_generation`).

**Runtime:** OlympiadBench 1.9 (base) + 1.6 (AceCoder) + 1.3 (AZR) A100-h; GSM8K gate 0.4 A100-h for
all three; MATH-500 elicitation 2.4 A100-h for all three.

**Output:** [`reports/qwenboxed_results.md`](../reports/qwenboxed_results.md) ("Reproduction check",
"GSM8K gate") and `reports/stage1_summary.md` ("Switch to qwen-boxed + harness grader").

## S2: discovery sampling, p̂, selection

**Purpose:** estimate each model's per-problem success probability p̂ on the discovery split, and select
the problems where AZR clearly beats the base.

**Specs:** [`stage1_agent_instructions.md`](specs/stage1_agent_instructions.md), [`stage1_resume_instructions.md`](specs/stage1_resume_instructions.md), [`qwen_boxed_switch_instructions.md`](specs/qwen_boxed_switch_instructions.md); the last one is current for sampling.

**Commands:**
```bash
# 16 samples per problem on all 1,383 discovery problems; one job per model
sbatch -J qb_sample_base --export=ALL,MODEL=base,MODE=sample slurm/stage1_qwenboxed.slurm
#   ... same with MODEL=acecoder and MODEL=azr  (MODE=sample,LIMIT=20 gives the 20-problem pilot)
python scripts/analyze_sampling.py             # CPU; default --samples_dir samples_qwenboxed
python scripts/report_qwenboxed.py             # CPU; refreshes the summary section
python scripts/select_discovery.py --samples_dir samples_qwenboxed --cutoff 0.375 --pool clean --max_n 200
```

**Inputs → outputs:**
- `splits/discovery.jsonl` → `samples_qwenboxed/<model>/results.jsonl` (22,128 rows per model; OneDrive)
  and `run_meta.json` (git).
- samples → `phat_qwenboxed.csv`, `sampling_performance_qwenboxed.csv`,
  `delta_threshold_counts_qwenboxed.csv`, `clean_filter_counts_qwenboxed.csv`,
  `truncation_flags_qwenboxed.csv`, `reports/figures/*_qwenboxed.png`.
- p̂ → `selected_problems_qwenboxed.jsonl` (152 problems: Δ(AZR − base) ≥ 0.375, clean pool) and
  `reverse_problems.jsonl` (15 problems with Δ ≤ −0.25).

**Settings:** `prompt`, `stop`, `sampling.sample` (n = 16, T = 0.6, top-p = 0.95, max 8,192 tokens, seed 0).

**Runtime:** 5.8 (base) + 3.0 (AceCoder) + 4.4 (AZR) = 13.2 A100-h; pilots about 0.6 A100-h.

**Output:** `reports/qwenboxed_results.md` ("Discovery-split resampling") and
`reports/stage1_summary.md` ("Step 5: discovery resampling under qwen-boxed").

## S3: divergence tokens

**Purpose:** find the positions in AZR's correct solutions where AZR prefers its token and the base
prefers another one, and test whether the base's choice there leads it to a wrong answer.

**Specs:** [`step3_divergence_tokens_spec.md`](specs/step3_divergence_tokens_spec.md).

**Commands:**
```bash
python scripts/step3_traces.py                                    # 3a, CPU
sbatch -J s1_step3 --export=ALL,STAGE=pilot slurm/step3.slurm     # 3b margins (3 models) + 3c/3d on 20 problems
python scripts/step3_analyze.py --pilot                           # pilot summary, cost projection
sbatch -J s1_step3 --export=ALL,STAGE=full slurm/step3.slurm      # 3c/3d on all 152 problems (resumes)
python scripts/step3_analyze.py                                   # 3e, CPU
```

- **3a traces.** `selected_problems_qwenboxed.jsonl` + AZR samples → `step3_traces.jsonl`: AZR's
  lowest-index correct sample per problem, with prompt and output token ids. 8 of 152 traces had one
  trailing stop-string token removed.
- **3b margins.** Teacher-force the exact saved token ids through each model (HF transformers, bf16,
  `lm_head` in fp32). m_t = ℓ_t[y_t] − max_{v≠y_t} ℓ_t[v] → `margins/<model>/<problem>.npz` (OneDrive),
  with per-position margin, log-prob and top-5 ids and logits.
- **3c/3d candidates and continuations.** Candidate: m_AZR > 0 > m_base. For each one, the base continues
  greedily from `prompt + y_<t + (its own top token)` → `step3_continuations/results.jsonl` (OneDrive).
  The continuation is graded with the harness: `continuation_label`.
- **3e statistics.** Builds `divergence_tokens.parquet` (one row per candidate), `outputs/stage1/step3/*.csv`
  (all files without the `step3f_` prefix), `step3_pilot.json`, `step3_run_meta.json`,
  `reports/figures/step3_*.png`, and the report sections.

**Settings:** `sampling.continuation` (greedy, total output capped at 8,192 tokens), `stop`, `vllm`
(`max_model_len_continuation`).

**Runtime:** 0.80 A100-h for margins and continuations together (pilot job 0.13 h, full job 0.75 h
wall-clock).

**Output:** [`reports/step3_divergence_tokens.md`](../reports/step3_divergence_tokens.md): 1,044 candidates
in 152 problems, 258 confirmed (base branch ends `wrong`).

**Rerun hazard:** `step3_analyze.py` rewrites `divergence_tokens.parquet` without the 3f columns and
rewrites `reports/step3_divergence_tokens.md` without the 3f section. If you rerun it, rerun
`step3f_analyze.py` afterwards.

## S3f: matched control

**Purpose:** separate tokens that matter from greedy noise: continue the base from AZR's own token too,
and call a token *decisive* when that branch is correct and the base's own branch is wrong.

**Specs:** [`step3f_matched_control_instructions.md`](specs/step3f_matched_control_instructions.md).

**Commands:**
```bash
sbatch -J s1_step3 --export=ALL,STAGE=azr slurm/step3.slurm       # step3_continuations.py --branch azr
python scripts/step3f_analyze.py                                  # CPU
```

**Inputs → outputs:** `step3_traces.jsonl`, the parquet → `step3_continuations_azr/results.jsonl`
(OneDrive); `azr_branch_*` and `decisive` columns added to `divergence_tokens.parquet`;
`outputs/stage1/step3/step3f_*.csv`; `reports/figures/step3f_*.png`; and the "Step 3f" sections of
`reports/step3_divergence_tokens.md` and `reports/stage1_summary.md`.

**Settings:** same as 3d (`sampling.continuation`).

**Runtime:** 0.54 A100-h (job wall-clock 0.57 h).

**Output:** `reports/step3_divergence_tokens.md`, "Step 3f: Matched control": 126 decisive tokens in 95
problems; 56 reverse cases (AZR branch wrong, base branch correct).

## Skill analysis and follow-ups

**Purpose:** describe which kinds of problems AZR gains on (subject, difficulty, length, code use,
failure type), against the base and AceCoder. Hypotheses H1–H4 were pre-registered in
[`reports/skill_hypotheses.md`](../reports/skill_hypotheses.md) (commit `a3d75d3`).

**Specs:** [`skill_analysis_instructions.md`](specs/skill_analysis_instructions.md), [`skill_followups_instructions.md`](specs/skill_followups_instructions.md) (pre-registered H1–H4, then the post-hoc follow-ups).

**Commands:** run the notebook (CPU, about 2 minutes):
```bash
jupyter nbconvert --to notebook --execute --inplace reports/skill_analysis.ipynb
```

**Code:** [`src/stage1/skill.py`](../src/stage1/skill.py) (analyses A–F, H2/H3) and
[`src/stage1/skill_followups.py`](../src/stage1/skill_followups.py) (GSM8K step bins, three-model
subject fit with τ, leave-one-out robustness, OlympiadBench subfield × length).

**Inputs → outputs:** `samples_qwenboxed/<model>/results.jsonl` (OneDrive), the benchmark files and
`phat_qwenboxed.csv` → `outputs/stage1/skill/*.csv`, `skill/problem_features.parquet`, `skill/forest_*.png`,
`skill/followups/*`. The notebook needs the OneDrive samples.

**Settings:** none from the config. Statistical choices are in [decisions.md](decisions.md) A1–A4.

**Output:** [`reports/skill_analysis.md`](../reports/skill_analysis.md).

## Paper figures and appendix numbers

**Purpose:** build the Appendix B figures and recompute every number the appendix quotes.

**Commands** (CPU, seconds):
```bash
python scripts/make_paper_figures.py     # paper/fig_subject_gains.pdf, paper/fig_divergence.pdf
python scripts/appendix_numbers.py       # paper/appendix_numbers.csv
```

The figures use committed files only. `appendix_numbers.py` also reads a few OneDrive files for the
greedy accuracies and the margin agreement (`prompt_elicitation/`, `repro_qwenboxed/`,
`gsm8k_gate_qwenboxed/`, `margins/`); each row's `source_file` says which. Rows whose recomputed value
differs from the text start `how_computed` with `MISMATCH` or `AMBIGUOUS`.
