# Interpreting code-to-math transfer in self-play LLMs

AZR-Coder-7B was trained with self-play RL on code only (Absolute Zero), yet it beats its base model
Qwen2.5-Coder-7B, and AceCoder (the same base, trained with ordinary code RL on verifiable test rewards),
on math. We want to know which internal changes make this possible. Stage 1 measures where AZR's math
advantage shows up, behaviorally and token by token. Stage 2 locates the components responsible with
cross-model activation patching, tracks them through a logged re-run of AZR's self-play, and attributes
their change to the self-generated training samples. This is a CS795 course project at George Mason
University (GMU).

## Status

- **Stage 1** (behavioral analysis and divergence tokens) is complete.
- **Stage 2** is in progress. Cross-model activation patching places AZR's margin gain at the
  decisive math tokens in a depth band: the MLPs of layers 12–25 (13 of the 28 MLPs, about 41% of the
  non-embedding weights) plus 3 attention heads carry 90% of the all-component effect. At neuron
  resolution the effect is sparse: on problems not used to rank them, 4,096 MLP neurons (0.7% of the
  weights, most in layers 15–19) carry 88% of it and 16 neurons carry 38%, against about 0 for random
  neurons from the same layers ([docs/stage2_neurons.md](docs/stage2_neurons.md)). Largely the
  same components carry AZR's shift on code and on non-decisive tokens too (top-16 overlap 14 of 16 on code tokens, 15–16 of 16 on non-decisive ones). A logged
  200-step re-run of AZR tracks them during self-play. Data attribution (MDA's score with identity
  curvature) ranks the logged self-play samples by how much a gradient step on each, through these
  components' weights, would raise AZR's margin at those tokens; short retraining on the top- vs
  bottom-ranked samples moves it up vs down beyond every random draw. Methods, results and status:
  [docs/stage2.md](docs/stage2.md).

## Results at a glance

- **Our setup reproduces the paper's numbers.** With one shared prompt and the unmodified Qwen2.5-Math
  harness, greedy accuracy for the base and AceCoder is within 1.2 points of the published numbers: base 54.6 / 21.6, AceCoder
  61.8 / 28.6 on MATH-500 / OlympiadBench, vs 54.0 / 21.9 and 62.8 / 27.4 in the paper
  ([`reports/qwenboxed_results.md`](reports/qwenboxed_results.md), "Reproduction check").
- **AZR leads on every benchmark of the discovery split** (1,383 problems × 16 samples, T = 0.6).
  Sampled accuracy for base / AceCoder / AZR:
  GSM8K 0.799 / 0.853 / 0.875, MATH-500 0.538 / 0.610 / 0.710, Minerva 0.171 / 0.269 / 0.301,
  OlympiadBench 0.193 / 0.245 / 0.323. That is +7.6 to +17.2 points over the base and +2.2 to +10.0 over
  AceCoder ([`outputs/stage1/sampling_performance_qwenboxed.csv`](outputs/stage1/sampling_performance_qwenboxed.csv)).
- **152 problems were selected** where AZR clearly beats the base: Δ(AZR − base) ≥ 0.375, after removing
  problems where the base mostly fails on format
  ([`outputs/stage1/selected_problems_qwenboxed.jsonl`](outputs/stage1/selected_problems_qwenboxed.jsonl)).
- **Divergence tokens.** Teacher-forcing AZR's correct solutions gave **1,044 candidate tokens** (AZR prefers
  its token, the base prefers another). For **258** of them, the base continuing from its own choice
  answers wrong. For **126**, in **95 problems**, it is additionally right when it continues from AZR's token
  instead: these are the *decisive* tokens. There are **56 reverse cases**, where AZR's token makes the base
  wrong ([`outputs/stage1/step3/step3f_outcomes.csv`](outputs/stage1/step3/step3f_outcomes.csv),
  [`reports/step3_divergence_tokens.md`](reports/step3_divergence_tokens.md), "Step 3f").
- **Decisive tokens are early near-ties.** Their median relative position in the trace is 0.086, and the
  median margins are only m_AZR 0.49 and m_base −0.37
  ([`outputs/stage1/step3/step3f_profile.csv`](outputs/stage1/step3/step3f_profile.csv)).
- **AceCoder's gains are uniform across subjects; AZR's are subject-specific.** On MATH-500, the
  between-subject SD of log-odds gains is τ = 0.00 [0.00, 0.08] for AceCoder − base and
  0.29 [0.10, 0.74] for AZR − base. Against the base, AZR gains most in Precalculus, Number Theory and
  Counting & Probability; against AceCoder, the most robust self-play-specific gain is Number Theory.
  Precalculus is shared with AceCoder, and the Counting & Probability gain rests on a few problems
  (follow-up 3). Sources: [`reports/skill_analysis.md`](reports/skill_analysis.md), follow-ups 2 and 3;
  [`outputs/stage1/skill/followups/subject_heterogeneity_logodds.csv`](outputs/stage1/skill/followups/subject_heterogeneity_logodds.csv).

## Repo map

| path | contents |
|---|---|
| [`configs/`](configs/) | `stage1.yaml`: models and revisions, prompt, stop strings and ids, sampling, vLLM settings |
| [`src/stage1/`](src/stage1/) | Library code: config loader, harness wrapper, grading, Step 3 helpers, skill analysis |
| [`src/stage2/`](src/stage2/) | Stage 2 library: cross-model patching, attribution score, EK-FAC, CRUXEval task helpers |
| [`scripts/`](scripts/) | One script per pipeline step (`stage2_*.py` for Stage 2, `rerun/` for the logged AZR re-run), plus `smoke_check.py` and the paper-figure scripts |
| [`slurm/`](slurm/) | Batch jobs for generation (`stage1_qwenboxed.slurm`), Step 3 (`step3.slurm`) and Stage 2 (`stage2.slurm`) |
| [`tests/`](tests/) | `pytest` tests: harness, grading, Step 3 helpers, skill features, Stage 2 patching, attribution, EK-FAC and code tasks |
| [`outputs/stage1/`](outputs/stage1/) | Small committed outputs: splits, p̂, selected problems, traces, divergence tokens, tables |
| [`outputs/stage2/`](outputs/stage2/) | Small Stage 2 outputs: analysis tables and sweep heatmaps, top-k sets, dynamics, counterfactual results, the job ledger and submit scripts (raw outputs: see Large files) |
| [`reports/`](reports/) | Write-ups, analysis notebooks and figures |
| [`paper/`](paper/) | Appendix figures (PDF) and `appendix_numbers.csv` |
| [`notebooks/`](notebooks/) | `02_inspect_outputs.ipynb`: browse saved generations, regenerate on a GPU |
| [`docs/`](docs/) | Setup, pipeline, decisions, results index, Stage 2 hand-off, Stage 2 methods and results (`stage2.md`) |
| [`archive/`](archive/) | Superseded code (azr_boxed prompt, v2 extractor, one-off diagnoses); see its README |
| [`PACKAGING_INVENTORY.md`](PACKAGING_INVENTORY.md) | Inventory of code, outputs and the OneDrive bundle |

## Quickstart

```bash
git clone git@github.com:mehrdadfazli/InterpretSelfPlayLLM.git
cd InterpretSelfPlayLLM
conda create -n azr python=3.11 -y && conda activate azr
pip install -r requirements.txt
# harness and benchmark files, at the pinned commit (anywhere; its path goes into env.sh)
git clone https://github.com/LeapLabTHU/Absolute-Zero-Reasoner.git ../Absolute-Zero-Reasoner
git -C ../Absolute-Zero-Reasoner checkout 484afa480c8f6fd77faa3d35451f24f287f58ee1
cp env.example.sh env.sh               # fill in SCRATCH_DIR, CONDA_ROOT, AZR_REPO_DIR
source env.sh
pytest
```

**No-GPU check.** This uses only committed files plus the AZR repo clone; no weights and no OneDrive
files. It loads `step3_traces.jsonl` and `divergence_tokens.parquet`, checks that they agree, and
re-grades a few saved answers with the harness. It takes about 2 seconds:

```bash
python scripts/smoke_check.py
```

Expected output ends with `smoke check passed`.

**Models.** `python scripts/download.py` fetches the base and AZR checkpoints. AceCoder's original repo
is gone from the Hub; build it from the pinned GGUF with `python scripts/convert_acecoder_gguf.py`
(CPU, about 32 GB RAM; it downloads the 15 GB GGUF, converts it to bf16 and checks it against the base).
Copying an already converted folder from a teammate is an optional shortcut. Details, and Slurm, in
[docs/setup.md](docs/setup.md).

## Most important files for Stage 2

| file | what it is |
|---|---|
| [`outputs/stage1/step3_traces.jsonl`](outputs/stage1/step3_traces.jsonl) | AZR's correct solution for each of the 152 problems, as exact prompt and output token ids |
| [`outputs/stage1/divergence_tokens.parquet`](outputs/stage1/divergence_tokens.parquet) | One row per candidate token: position, margins under the three models, both continuation outcomes, `decisive`. Column meanings: [docs/results_index.md](docs/results_index.md#divergence_tokensparquet) |
| [`outputs/stage1/selected_problems_qwenboxed.jsonl`](outputs/stage1/selected_problems_qwenboxed.jsonl) | The 152 problems with question, gold answer, p̂ and Δ |
| [`configs/stage1.yaml`](configs/stage1.yaml) | Model revisions, prompt, stop strings and ids, sampling settings |

## Large files

Raw generations (all samples with token ids), per-position margins, continuation token ids and the
superseded azr_boxed runs are on OneDrive: **ONEDRIVE_LINK_TBD**. Contents and sizes are in [`PACKAGING_INVENTORY.md`](PACKAGING_INVENTORY.md) §7.
Stage 2's raw outputs (patching parquets, per-step attribution scores, CRUXEval samples, job logs) are only
on the cluster's /scratch: under `outputs/stage2/`, plus the 3B sampling runs in
`outputs/stage1/samples_qwenboxed/{base3b,azr3b}/`. The logged AZR re-run (bf16 checkpoints every 10 steps,
per-step batch dumps) is under `/scratch/bwei2/azr_rerun/`; neither is in the OneDrive bundle yet.
Each archive is one `.tar.gz` with repo-relative paths; the bundle's `MANIFEST.md` says which steps need which archive.

**Restoring the bundle:**

```bash
# download SHA256SUMS and the .tar.gz files you need from ONEDRIVE_LINK_TBD into $BUNDLE
(cd "$BUNDLE" && sha256sum -c --ignore-missing SHA256SUMS)
cd <repo root>
for f in "$BUNDLE"/*.tar.gz; do tar -xzf "$f" -C .; done
```

## Documentation

- [docs/setup.md](docs/setup.md): environment, `env.sh`, AZR repo, models (including AceCoder), Slurm.
- [docs/pipeline.md](docs/pipeline.md): every step with commands, inputs, outputs and cost.
- [docs/decisions.md](docs/decisions.md): design decisions, alternatives and dead ends. Read it before
  changing the pipeline.
- [docs/results_index.md](docs/results_index.md): every committed output, with data dictionaries.
- [docs/handoff.md](docs/handoff.md): the Stage 1 → Stage 2 hand-off (Stage 1 state and the original Stage 2 plan).
- [docs/stage2.md](docs/stage2.md): Stage 2 scope, methods, results and current status.
- [docs/stage2_neurons.md](docs/stage2_neurons.md): neuron-level localization.
- [docs/stage2_origins.md](docs/stage2_origins.md): training dynamics and data attribution in the logged re-run.
- [docs/stage2_gain.md](docs/stage2_gain.md): held-out accuracy, weight grafts and banned-token decoding.

### Final report: where each result's code is

| Report part | Code | Committed outputs |
|---|---|---|
| Cross-model activation patching (components) | `src/stage2/patching.py`, `scripts/stage2_patch.py`, `stage2_make_sets.py`, `stage2_topk_analyze.py` | `outputs/stage2/analysis/*_controls.csv`, `outputs/stage2/sets/` |
| Neuron-level attribution patching (530,432 MLP neurons, 2-fold cross-fitting, top-k up to 4,096) | `src/stage2/neurons.py`, `scripts/stage2_neuron_scores.py`, `stage2_neuron_sets.py`, `stage2_neuron_analyze.py`, `stage2_neuron_acecoder.py`; tests in `tests/test_neurons.py`, `tests/test_neuron_pipeline.py`; Slurm stage `neurons` in `slurm/stage2.slurm` | `outputs/stage2/analysis/neurons_*.csv` |
| Logged re-run, readout per checkpoint and per token | `scripts/rerun/`, `scripts/stage2_dynamics.py`, `stage2_token_dynamics.py`, `stage2_token_dynamics_analyze.py` | `outputs/stage2/dynamics/`, `outputs/stage2/analysis/token_dynamics_*.csv` |
| Data attribution and the retraining test | `scripts/stage2_attribution.py`, `stage2_counterfactual.py`, `stage2_sample_features.py`, `stage2_push_decomposition.py`, `stage2_pattern_sets.py` | `outputs/stage2/counterfactual/`, `outputs/stage2/analysis/push_*.csv` |
| Weight grafts (MLPs, heads, top-k neurons between checkpoints) | `scripts/stage2_graft.py`; the 7 grafts: `outputs/stage2/logs/build_grafts.sh` | `outputs/stage2/eval/queue_grafts.txt` |
| Held-out accuracy (1,383 problems), `$` vs `\\(` decoding interventions | `scripts/stage2_eval_math.py` (`--ban dollar`, `--ban paren`), `stage2_eval_analyze.py`; worker `outputs/stage2/logs/eval_worker.sh` | `outputs/stage2/eval/summary.jsonl`, `outputs/stage2/analysis/eval_heldout_{summary,paired}.csv` |
| Figures | `scripts/stage2_figures.py` | `paper/fig_*.pdf` |
- Reports: [`reports/qwenboxed_results.md`](reports/qwenboxed_results.md),
  [`reports/step3_divergence_tokens.md`](reports/step3_divergence_tokens.md),
  [`reports/skill_analysis.md`](reports/skill_analysis.md), and the chronological run log
  [`reports/stage1_summary.md`](reports/stage1_summary.md).
