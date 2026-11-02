# Packaging inventory (Stage 1 hand-off)

Status as of 2026-11-01. Committed and pushed as `main` to the private repo `mehrdadfazli/InterpretSelfPlayLLM`. Nothing was deleted: superseded code was moved to `archive/`, and superseded outputs and reports are ignored by git and go to the OneDrive `azr_boxed_superseded` bundle.

**Statuses:**
- **current:** used by the final qwen-boxed pipeline.
- **superseded:** azr_boxed runs, the v2 extractor, old analyses and one-off diagnoses.
- **utility:** a helper that isn't one pipeline step.

**Stage 1 steps** (as in `reports/stage1_summary.md`):
- **S0:** checkpoint recovery and weight audit.
- **S1:** greedy reproduction.
- **S2:** discovery sampling, p̂ and problem selection.
- **S3:** divergence tokens (3a traces, 3b margins, 3c/3d candidates and continuations, 3e statistics).
- **S3f:** the matched control.
- **Skill:** the skill analysis and its follow-ups.

## 1. Code

### `src/stage1/`

| file | what it does | step | status |
|---|---|---|---|
| `__init__.py` | Package marker | all | current |
| `config.py` | Loads `configs/stage1.yaml`, reads machine paths from env vars (`SCRATCH_DIR`, `AZR_REPO_DIR`, `ACECODER_*`), exposes model specs, prompt, stops and sampling | all | current |
| `harness.py` | The Qwen2.5-Math harness as vendored in the AZR repo: stop-word trimming, `extract_answer`, `math_verify` equality, failure labels | S1–S3f | current |
| `grading.py` | Loads AZR-repo benchmarks (`load_azr_benchmark`, `prepare_example`), `failure_label`, puts the vendored eval dir on `sys.path`. Also holds the azr_boxed AZR extractor (`grade_text`, `extract_azr_prediction`, `math_equal`), now used only by tests and the inspection notebook | S1–S2 | current (shared) |
| `step3.py` | Step 3 paths and constants, model resolution, trace and margin loaders, stop-token helpers, token-type classifier | S3, S3f | current |
| `skill.py` | Skill analysis: per-problem feature table, code-like detector, analyses A–F, H2/H3 statistics | Skill | current |
| `skill_followups.py` | Skill follow-ups: GSM8K step bins, three-model subject fit with τ, leave-one-out robustness, Olympiad subfield × length | Skill | current |

### `scripts/`

| file | what it does | step | status |
|---|---|---|---|
| `build_stage1_splits.py` | Builds the fixed benchmark-stratified discovery / held-out split → `outputs/stage1/splits/` | S0 | current |
| `weight_audit.py` | Streams checkpoint tensors; per-tensor relative Frobenius change vs base → `weight_diff*` | S0 | current |
| `convert_acecoder_gguf.py` | Downloads (if missing) and converts the pinned AceCoder f16 GGUF to bf16 HF safetensors, with structural checks; `--check-only` re-runs the checks | S0 | current |
| `validate_acecoder.py` | GPU sanity check of the converted AceCoder vs base (generations, teacher-forced NLL) → `acecoder_functional_check.json` | S0 | utility |
| `download.py` | Downloads the pinned base and AZR checkpoints into `$HF_HOME` | setup | utility |
| `run_stage1_generation.py` | Resumable vLLM generation with qwen-boxed: `repro` (greedy), `gate` (greedy, GSM8K discovery), `sample` (16 samples); harness-graded | S1, S2 | current |
| `regrade_harness.py` | CPU re-grade of saved outputs with the harness → `grades_harness.jsonl` sidecar (used for the MATH-500 greedy run) | S1 | utility |
| `report_qwenboxed.py` | Writes the "Switch to qwen-boxed + harness grader" section of `stage1_summary.md` | S1, S2 | current |
| `analyze_sampling.py` | p̂ per problem, Δ distributions, cutoff tables, clean filter → `*_qwenboxed.csv`, `reports/figures/*_qwenboxed.png` | S2 | current |
| `select_discovery.py` | Selects the problems for Step 3 (Δ_base ≥ cutoff, pool, max_n) and the reverse controls | S2 | current |
| `step3_traces.py` | 3a: AZR's lowest-index correct sample per selected problem, trimmed of stop-string tokens → `step3_traces.jsonl` | S3 | current |
| `step3_margins.py` | 3b: HF teacher forcing of the traces; per-position margin, log-prob, top-5 → `margins/<model>/` | S3 | current |
| `step3_continuations.py` | 3c/3d candidates and greedy base continuations; `--branch azr` is the 3f matched control | S3, S3f | current |
| `step3_analyze.py` | 3e: builds `divergence_tokens.parquet`, statistics, figures, the Step 3 report sections; `--pilot` gives the pilot summary | S3 | current |
| `step3f_analyze.py` | 3f: merges the AZR branch into the parquet, adds `decisive`, tables, figures, report section | S3f | current |

### `slurm/`

| file | what it does | step | status |
|---|---|---|---|
| `stage1_qwenboxed.slurm` | `MODEL=… MODE=repro\|gate\|sample [LIMIT=]` → `run_stage1_generation.py` | S1, S2 | current |
| `step3.slurm` | `STAGE=pilot` (margins for 3 models + 20-problem pilot), `full [CAP=]`, `azr` (3f) | S3, S3f | current |

### `tests/` (`pytest` runs only `tests/`, set in `pytest.ini`)

| file | what it covers | status |
|---|---|---|
| `test_harness.py` | Harness round trip on each benchmark, stop-word trimming like `math_eval.py`, batch scoring | current |
| `test_stage1_grading.py` | math_verify equivalences, failure labels, benchmark loading; also the azr_boxed extractor | current |
| `test_step3.py` | Chunked margins vs full logits, token types, stop detection | current |
| `test_skill.py` | Code-like detector (5 positive / 5 negative), answer types, Minerva units, GSM8K features | current |

### Notebooks

| file | what it does | status | outputs |
|---|---|---|---|
| `notebooks/02_inspect_outputs.ipynb` | Browse saved generations under any grader; regenerate with an editable prompt (GPU) | utility | kept (154 KB) |
| `reports/stage1_analysis.ipynb` | Step 2 and Step 3 plots and tables. One pre-existing Step 2 cell refers to the renamed `delta_base_histograms.png` and fails | current | cleared |
| `reports/skill_analysis.ipynb` | Full skill analysis and follow-ups; reruns top to bottom on CPU in about 2 min | current | kept (1.3 MB) |

### New or changed in this step

| file | change |
|---|---|
| `configs/stage1.yaml` | **New.** The one place for model repos/revisions, AceCoder GGUF pin, AZR repo commit, the qwen-boxed template, stop words and ids, sampling parameters (greedy / sample / continuation), vLLM settings. The azr_boxed template is under `superseded:` for the archive and the inspection notebook. |
| `src/stage1/config.py` | Reads the YAML and env vars; same exported names as before. Checked: every value is identical to the old constants, and to the `run_meta.json` of all 9 qwen-boxed runs and both continuation runs. |
| `src/stage1/harness.py`, `src/stage1/step3.py`, `scripts/step3_continuations.py` | Stop words/ids, the 8,192 cap and the continuation sampling parameters now come from the config. |
| `scripts/run_stage1_generation.py` | Qwen-boxed only, with parameters from the config. The azr_boxed prompt and the `elicitation` mode were removed; the full original is `archive/scripts/run_stage1_generation_azrboxed.py`. |
| `scripts/analyze_sampling.py` | The v2 grades and the azr_boxed branch that rewrote `stage1_summary.md` were removed. Defaults to `samples_qwenboxed`. Re-run: all five `*_qwenboxed.csv` outputs are byte-identical. |
| `scripts/select_discovery.py` | Default `--samples_dir samples_qwenboxed`. |
| `scripts/convert_acecoder_gguf.py` | Downloads the GGUF if missing and the base if not cached, has a module docstring with usage, adds `--check-only`. |
| `scripts/download.py` | Pinned revisions from the config. Dropped the `/scratch` assertion and the unused MATH-500 HF download (benchmarks come from the AZR repo). |
| `notebooks/02_inspect_outputs.ipynb` | Launch instructions without cluster paths; cache paths from `env.sh`; imports the v2 grader from `archive/src`. |
| `env.sh` / `env.example.sh` | `env.sh` now defines `SCRATCH_DIR`, `PROJECT_DIR`, `AZR_REPO_DIR`, `ACECODER_GGUF_DIR`, `ACECODER_MODEL_DIR` and is git-ignored. `env.example.sh` has placeholders. |
| `requirements.txt` | Pinned to the versions in the env (§4). It was missing statsmodels, scipy, PyYAML, timeout-decorator, pytest. |
| `pytest.ini`, `.gitignore`, `archive/` | New; see §6. |

## 2. Outputs

Producer abbreviations: `gen` = `run_stage1_generation.py`, `samp` = `analyze_sampling.py`, `sel` = `select_discovery.py`. Destination: **git**, **onedrive**, or **drop**.

### `outputs/stage1/`: current

| entry | size | rows | produced by | status | destination |
|---|---:|---:|---|---|---|
| `splits/discovery.jsonl` | 2.0 MB | 1,383 | `build_stage1_splits.py` | current | git (already tracked) |
| `splits/heldout.jsonl` | 2.0 MB | 1,383 | `build_stage1_splits.py` | current | git (already tracked) |
| `splits/split_meta.json` | 0.5 KB | – | `build_stage1_splits.py` | current | git (already tracked) |
| `selected_problems_qwenboxed.jsonl` | 302 KB | 152 | `sel --samples_dir samples_qwenboxed --cutoff 0.375 --pool clean --max_n 200` | current | git |
| `reverse_problems.jsonl` | 28 KB | 15 | `sel` (Δ_base ≤ −0.25, controls) | current | git |
| `step3_traces.jsonl` | 956 KB | 152 | `step3_traces.py` | current | git. **These are the AZR traces for patching:** `problem_id`, `sample_idx`, `prompt_token_ids`, trimmed `output_token_ids`, `T`, `text`, `gold_answer`, p̂/Δ. No separate extract needed. |
| `divergence_tokens.parquet` | 787 KB | 1,044 | `step3_analyze.py` + `step3f_analyze.py` | current | git. Under 20 MB with the continuation texts, so no slim version is needed and this is also the "full" file. |
| `phat_qwenboxed.csv` | 151 KB | 1,383 | `samp` | current | git |
| `sampling_performance_qwenboxed.csv` | 1.4 KB | 12 | `samp` | current | git |
| `delta_threshold_counts_qwenboxed.csv` | 4.1 KB | 100 | `samp` | current | git |
| `clean_filter_counts_qwenboxed.csv` | 0.1 KB | 5 | `samp` | current | git |
| `truncation_flags_qwenboxed.csv` | 0.1 KB | 1 | `samp` | current | git |
| `step3/` (22 CSV) | 22 KB | – | `step3_analyze.py` (3e), `step3f_analyze.py` (`step3f_*`) | current | git |
| `step3_pilot.json` | 1.8 KB | – | `step3_analyze.py --pilot` | current | git |
| `step3_run_meta.json` | 3.2 KB | – | `step3_margins.py`, `step3_continuations.py` | current | git |
| `skill/` (25 files + `followups/` 14 files, including `problem_features.parquet`) | 905 KB | 1,383 problems | `reports/skill_analysis.ipynb` | current | git |
| `weight_diff.csv`, `weight_diff_special.csv`, `weight_diff_summary.json`, `weight_diff_{azr,acecoder}_heatmap.png` | 881 KB total | 3,814 / 118 | `weight_audit.py` | current | git (already tracked) |
| `acecoder_functional_check.json` | 2.9 KB | – | `validate_acecoder.py` | current | git (already tracked) |
| `samples_qwenboxed/<model>/results.jsonl` | 418 MB | 22,128 × 3 | `gen --mode sample` | current | onedrive (`run_meta.json` → git) |
| `repro_qwenboxed/<model>/results.jsonl` | 28 MB | 675 × 3 | `gen --mode repro` (OlympiadBench, greedy) | current | onedrive (`run_meta.json` → git) |
| `gsm8k_gate_qwenboxed/<model>/results.jsonl` | 6.5 MB | 659 × 3 | `gen --mode gate` (GSM8K discovery, greedy) | current | onedrive (`run_meta.json` → git) |
| `prompt_elicitation/<model>/{results,grades_harness}.jsonl` | 14 MB | 500 × 3 | old `elicitation` mode + `regrade_harness.py`. These are the MATH-500 qwen-boxed greedy numbers in the summary | current | onedrive (`run_meta.json` → git; its `grades_v2.jsonl` is superseded) |
| `margins/<model>/` (152 `.npz` + `timings.json` each) | 16.2 MB | 152 × 3 | `step3_margins.py` | current | onedrive |
| `step3_continuations/{results.jsonl,timings.json}` | 5.7 MB | 1,044 | `step3_continuations.py` (base branch) | current | onedrive |
| `step3_continuations_azr/{results.jsonl,timings.json}` | 5.3 MB | 1,044 | `step3_continuations.py --branch azr` | current | onedrive |

### `outputs/stage1/`: superseded

| entry | size | rows | produced by | destination |
|---|---:|---:|---|---|
| `samples/<model>/{results,grades_v2}.jsonl` | 360 MB | 22,128 × 3 | azr_boxed sampling, `regrade_v2.py` | onedrive (azr_boxed bundle) |
| `repro/<model>/{results,grades_v2}.jsonl` | 39 MB | 1,175 × 3 | azr_boxed greedy repro | onedrive (azr_boxed bundle) |
| `pilot/` | 4.6 MB | 320 × 3 | azr_boxed pilot | onedrive (azr_boxed bundle) |
| `pilot_qwenboxed/`, `pilot_qwenboxed_idstops/` | 5.2 / 6.1 MB | 320 × 3 each | qwen-boxed pilots before and after adding stop ids | onedrive (azr_boxed bundle) |
| `phat.csv`, `phat_v2.csv` | 151 / 150 KB | 1,383 | `samp` (azr_boxed / v2) | onedrive (azr_boxed bundle) |
| `sampling_performance{,_v2}.csv`, `delta_threshold_counts{,_v2}.csv`, `clean_filter_counts{,_v2}.csv` | < 5 KB each | 5–100 | `samp` (azr_boxed / v2) | onedrive (azr_boxed bundle) |
| `repro_table{,_v2}.csv`, `repro_gains{,_v2}.csv`, `repro_failure_labels{,_v2}.csv`, `repro_status{,_v2}.json` | < 1 KB each | 3–22 | `archive/scripts/analyze_reproduction.py` | onedrive (azr_boxed bundle); the v1 files are tracked in git now (see §6) |
| `prompt_elicitation.csv`, `prompt_elicitation_meta.json`, `prompt_elicitation_v2.csv`, `prompt_elicitation_meta_v2.json` | < 1 KB each | 6 | `archive/scripts/analyze_prompt_elicitation.py` | onedrive (azr_boxed bundle); the v1 files were untracked |
| `regrade_{anchors,flags,flips,rule_shares,text_golds}.csv`, `prompt_start_v2.csv` | < 3 KB each | 3–21 | `archive/scripts/regrade_report.py` | onedrive (azr_boxed bundle) |
| `inspect_hypothesis_table{,_v2}.csv` | 2 KB each | 12 | `notebooks/02_inspect_outputs.ipynb` (Part 2) | onedrive (azr_boxed bundle) |
| `../format_check.jsonl` (`outputs/`) | 66 KB | 60 | `archive/notebooks/01_format_check.ipynb` | onedrive (azr_boxed bundle); untracked |
| `logs/` (Slurm logs), `../logs/`, `../download.log` | 3.6 MB | – | Slurm, `download.py` | drop |
| `*.lock` (21 empty files) | 0 | – | `flock` in the slurm scripts | drop |

### `reports/`

| entry | size | produced by | status | destination |
|---|---:|---|---|---|
| `stage1_summary.md` | 86 KB | several scripts + hand edits | current (also documents the superseded azr_boxed / v2 history) | git |
| `step3_divergence_tokens.md` | 37 KB | `step3_analyze.py`, `step3f_analyze.py` | current | git |
| `qwenboxed_results.md` | 10 KB | by hand | current | git |
| `skill_hypotheses.md` | 0.8 KB | by hand, committed `a3d75d3` | current | git (tracked) |
| `skill_analysis.md` | 20 KB | by hand from the notebook | current | git |
| `skill_analysis.ipynb` | 1.3 MB | – | current | git (outputs kept) |
| `stage1_analysis.ipynb` | 9 KB | – | current | git (outputs cleared) |
| `regrade_audit.md`, `regrade_known_errors.md` | 27 / 2 KB | `archive/scripts/regrade_report.py`, by hand | superseded | onedrive (azr_boxed bundle). `stage1_summary.md` still links them, so those links don't resolve in git |
| `figures/*_qwenboxed.png` (5), `figures/step3_*.png` (3), `figures/step3f_*.png` (3) | 0.9 MB | `samp`, `step3_analyze.py`, `step3f_analyze.py` | current | git |
| `figures/*.png` without suffix (5), `figures/*_v2.png` (5) | 0.9 MB | `samp` (azr_boxed / v2) | superseded | onedrive (azr_boxed bundle). `stage1_summary.md` still links them, so those links don't resolve in git |

## 3. Paths and secrets

| where | what | action |
|---|---|---|
| `src/stage1/config.py` (old) | `/scratch/mfazli/gguf/acecoder`, `/scratch/mfazli/models/acecoder-base-rule-bf16` | **fixed:** now `$ACECODER_GGUF_DIR`, `$ACECODER_MODEL_DIR` (fallback `$SCRATCH_DIR/...`, then `<repo>/local/...`) |
| `src/stage1/config.py` | `<repo>/../.upstream/Absolute-Zero-Reasoner` (relative) | **fixed:** `$AZR_REPO_DIR`, with the relative path as fallback |
| `env.sh` | `CONDA_ROOT=/projects/zzhu20/Mehrdad/miniforge`, `/scratch/$USER` | kept (machine-specific); `env.sh` is now git-ignored and `env.example.sh` has placeholders |
| `scripts/download.py` (old) | asserted `HF_HOME` starts with `/scratch/` | **fixed** |
| `notebooks/02_inspect_outputs.ipynb` (code / markdown) | `/projects/zzhu20/Mehrdad/miniforge`, `/projects/zzhu20/Mehrdad/InterpLLM/azr-interp`, `/scratch/{USER}/…` | **fixed** |
| `notebooks/02_inspect_outputs.ipynb` (saved outputs) | 9 printed paths / tracebacks with `/projects/zzhu20/...` and `/scratch/mfazli/models/...` | open: outputs kept as instructed |
| `reports/skill_analysis.ipynb` (saved outputs) | 1 warning path `/projects/zzhu20/Mehrdad/miniforge/...` | open: outputs kept as instructed |
| `outputs/stage1/*/<model>/run_meta.json` (12, git-bound) | `resolved_model_path` under `/scratch/mfazli/hf_cache/...` or `/scratch/mfazli/models/...` | open: provenance. Keep as is, or redact before the commit? |
| `outputs/stage1/step3_run_meta.json` (git-bound) | 5 model paths under `/scratch/mfazli/...` | open: same question |
| `slurm/*.slurm` | `--partition=contrib-gpuq`, `--qos=gpu`, `--gres=gpu:A100.80gb:1` (GMU Hopper) | kept: `#SBATCH` lines can't read env vars. Teammates on another cluster override with `sbatch -p … --qos … --gres …` |
| `README.md`, `PROJECT_SUMMARY.md` | Hopper paths, `mfazli@hopper.orc.gmu.edu`, node `gpu029` | not touched (README is the next step) |
| HF token | None in code, configs, notebooks or git-bound outputs (searched for `hf_…`). The token is in `~/.cache/huggingface/token`, outside the repo. | – |
| usernames | `mfazli` appears only in the files above (`env.sh` via `$USER`, run_meta paths, notebook outputs, README) | – |

## 4. Environment

| component | version |
|---|---|
| Python | 3.11.17 (conda env `azr`) |
| torch | 2.5.1+cu124 |
| vLLM | 0.7.3 (xformers 0.0.28.post3) |
| transformers | 4.48.3 |
| math-verify | 0.7.0 (`[antlr4_11_0]`), with latex2sympy2_extended 1.10.1, sympy 1.13.1 |
| timeout-decorator | 0.5.0 |
| Pebble | 5.2.3 (harness process pool) |
| huggingface-hub / datasets / safetensors / gguf | 0.28.1 / 3.5.0 / 0.8.0 / 0.10.0 |
| numpy / pandas / pyarrow / scipy / statsmodels | 1.26.4 / 3.0.6 / 19.0.1 / 1.17.1 / 0.15.0 |
| matplotlib / seaborn / PyYAML / pytest | 3.11.2 / 0.13.2 / 6.0.3 / 9.1.1 |
| Vendored harness and benchmarks | `LeapLabTHU/Absolute-Zero-Reasoner` @ `484afa480c8f6fd77faa3d35451f24f287f58ee1` (clean checkout); harness `evaluation/math_eval/eval/{parser,evaluate,grader}.py`; data `evaluation/math_eval/eval/data/{gsm8k,math500,minerva_math,olympiadbench}/test.jsonl` (53 MB for all datasets). **Not copied into this repo.** |
| Hardware | 1× A100-80GB per job (GMU Hopper) |

`requirements.txt` is pinned to these versions.

## 5. AceCoder checkpoint

The original `TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Base-Rule` is no longer public: the Hub returns `RepositoryNotFoundError`, checked today.

| item | value |
|---|---|
| GGUF source | `mradermacher/AceCoder-Qwen2.5-Coder-7B-Base-Rule-GGUF` @ `3c66f4f4898082f5acacfb0ded01109e967dfebc` (still reachable today) |
| file | `AceCoder-Qwen2.5-Coder-7B-Base-Rule.f16.gguf`, 15,237,854,272 bytes |
| SHA256 | `d5e9f7b2a1134e881478d85e191c272cd880d7b29b16893910dcea7bd52039dc` |
| conversion | `source env.sh && python scripts/convert_acecoder_gguf.py` (CPU, about 32 GB RAM; downloads the GGUF to `$ACECODER_GGUF_DIR` if missing, writes `$ACECODER_MODEL_DIR`) |
| converted folder | `acecoder-base-rule-bf16/`, **15 GB**: 4 safetensors shards + index, config, generation config, tokenizer files, `conversion_meta.json` |
| structural checks | (1) GGUF SHA256 matches; (2) config fields equal the pinned base (`model_type`, hidden/intermediate size, layers, heads, KV heads, `rope_theta`, `vocab_size`, `tie_word_embeddings`); (3) every base-tokenizer token has the same id in the GGUF vocab, and the 399 extra GGUF entries are `[PADn]`; (4) all 339 tensor names and shapes equal the base checkpoint. `conversion_meta.json` records `structural_checks_passed: true`. The functional check (`validate_acecoder.py`) compares generations and teacher-forced NLL with base. |
| re-check today | `convert_acecoder_gguf.py --check-only` on the existing folder, 2026-11-01 (Slurm job 3083788, 65 s on CPU): **all checks passed** (SHA256, config, tokenizer, 339 tensors match the base) |
| OneDrive | Not in the bundle. The default path is to download the pinned GGUF and convert it (`docs/setup.md` §4); a shared copy of the converted folder is only an optional shortcut. |

## 6. Cleanup done

- **Archive:** 17 files in `archive/` (`scripts/`, `src/`, `tests/`, `slurm/`, `notebooks/`), one line each in `archive/README.md`. 15 were moved and 2 copied. These are the azr_boxed generation and analysis paths, the v2 extractor and its tests, and the one-off diagnosis and migration scripts. The 2 copies are the partly superseded scripts, saved whole before being trimmed.
- **Config:** `configs/stage1.yaml`, as described in §1.
- **Paths:** see §3. `env.example.sh` was added.
- **`.gitignore`:**
  - Python and tool caches, `*.log`, `*.lock`, `.ipynb_checkpoints`, `env.sh`.
  - Weights and caches (`*.safetensors`, `*.gguf`, `*.bin`, `*.pt`, `*.npz`, `hf_cache/`, `local/`).
  - `outputs/*` except a whitelist of the git rows in §2 and the qwen-boxed `run_meta.json` files. The whitelisted files that are new to git come to about 3.2 MB.
- **Superseded reports and figures:** `reports/regrade_{audit,known_errors}.md` and the 10 azr_boxed / v2 figures are ignored (kept on disk, OneDrive bundle).
- **Untracked (`git rm --cached`, still on disk):** the 8 tracked files that are now ignored. `env.sh` is machine-specific (replaced by `env.example.sh`); the rest are small superseded azr_boxed outputs:
  - `env.sh`
  - `outputs/format_check.jsonl`
  - `outputs/stage1/prompt_elicitation.csv` and `prompt_elicitation_meta.json`
  - `outputs/stage1/repro_{table,gains,failure_labels}.csv` and `repro_status.json`
- **Notebooks:** outputs cleared in `reports/stage1_analysis.ipynb` and `archive/notebooks/01_format_check.ipynb`. Kept in `reports/skill_analysis.ipynb` (1.3 MB) and `notebooks/02_inspect_outputs.ipynb` (154 KB).
- **Checks:**
  - `pytest`: **55 passed**. The other 44 of the earlier 99 were v2 extractor tests, now archived.
  - Every current script compiles and loads its `--help`; every `stage1` module imports.
  - Harness smoke test: re-graded 10 saved qwen-boxed samples (all three models, all benchmarks except Minerva). All 10 match the stored answer, `correct` and label.
  - `analyze_sampling.py` re-run: all five `*_qwenboxed.csv` outputs are byte-identical. Its figures were restored from backup.
  - The inspection notebook's setup cells run and load the samples.

## 7. OneDrive bundle

Nothing has been uploaded. Paths are relative to `outputs/stage1/` unless noted.

| bundle | contents | size |
|---|---|---:|
| `samples_qwenboxed` | `samples_qwenboxed/{base,acecoder,azr}/{results.jsonl,run_meta.json}` (16 samples × 1,383 discovery problems × 3 models) | 418 MB |
| `greedy_reproduction` | `repro_qwenboxed/` (OlympiadBench), `gsm8k_gate_qwenboxed/` (GSM8K discovery), `prompt_elicitation/` (MATH-500, with `grades_harness.jsonl`) | 48 MB |
| `margins` | `margins/{base,acecoder,azr}/` (152 `.npz` + `timings.json` each) | 16 MB |
| `divergence_tokens_full` | `divergence_tokens.parquet`. It includes the continuation texts and is the same file as in git, so this is optional. | 0.8 MB |
| `continuations` | `step3_continuations/` (base branch) and `step3_continuations_azr/` (AZR branch, 3f), with token ids | 11 MB |
| `azr_boxed_superseded` (one archive) | `samples/`, `repro/`, `pilot/`, `pilot_qwenboxed/`, `pilot_qwenboxed_idstops/`, the superseded CSV/JSON in §2, `outputs/format_check.jsonl`, `reports/regrade_{audit,known_errors}.md`, the 10 superseded figures in `reports/figures/` | 414 MB |
| optional | `logs/` (Slurm logs) | 3.6 MB |

**Total** without the optional logs: about 0.9 GB. The converted AceCoder checkpoint is not in the bundle: teammates download the pinned GGUF and convert it (`docs/setup.md` §4).

## Decisions (2026-11-01)

1. **`run_meta.json` paths:** kept as recorded (`/scratch/mfazli/...`), for provenance.
2. **Untracking:** the 8 tracked-but-ignored files were untracked with `git rm --cached` (§6).
3. **Branch:** pushed as `main`.
4. **Superseded reports and figures:** not in git; they go to the OneDrive `azr_boxed_superseded` bundle.

The broken Step 2 cell in `reports/stage1_analysis.ipynb` was fixed in packaging step 2 (it now reads the `_qwenboxed` files). Docs for teammates are in `README.md` and `docs/`.
