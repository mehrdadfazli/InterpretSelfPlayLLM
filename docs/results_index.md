# Results index

Every output file in git, followed by data dictionaries for the files Stage 2 will use. Paths are
relative to the repo root. Producing scripts are described in [pipeline.md](pipeline.md). The raw
generations, margins and continuations are not in git; see the last section.

Conventions used throughout:
- **Models:** `base` = Qwen2.5-Coder-7B, `acecoder` = AceCoder-Qwen2.5-Coder-7B-Base-Rule, `azr` = AZR-Coder-7B.
- **Benchmarks:** `gsm8k`, `math500`, `minerva_math`, `olympiadbench`.
- **`problem_id`:** `<benchmark>/<index>`, where `index` is the 0-based row in the AZR repo's
  `evaluation/math_eval/eval/data/<benchmark>/test.jsonl`.
- **p̂:** the share of the 16 discovery samples graded correct. Δ_base = p̂_AZR − p̂_base,
  Δ_ace = p̂_AZR − p̂_AceCoder.
- **Labels** (harness grader): `correct`, `wrong` (an extracted answer that doesn't match), `no_answer`
  (nothing extracted), `truncated` (hit the token limit).

## Files

### `outputs/stage1/`: splits, sampling, selection

| path | contents | rows | producer |
|---|---|---:|---|
| `splits/discovery.jsonl` | Discovery half of the four benchmarks: `problem_id`, `benchmark`, `index`, `question`, `gold_answer`, `source` (raw benchmark row), `split` | 1,383 | `build_stage1_splits.py` |
| `splits/heldout.jsonl` | Held-out half, same fields. **Untouched so far; reserved for final evaluation.** | 1,383 | `build_stage1_splits.py` |
| `splits/split_meta.json` | Seed 0, stratified by benchmark, counts per benchmark | – | `build_stage1_splits.py` |
| `phat_qwenboxed.csv` | p̂ and label counts per problem and model, Δ, clean-pool flag (dictionary below) | 1,383 | `analyze_sampling.py` |
| `sampling_performance_qwenboxed.csv` | Per benchmark × model: sampled accuracy, mean output tokens, label shares | 12 | `analyze_sampling.py` |
| `delta_threshold_counts_qwenboxed.csv` | Number of problems with Δ ≥ cutoff, by pool (all/clean), comparison (base/ace), benchmark and cutoff | 100 | `analyze_sampling.py` |
| `clean_filter_counts_qwenboxed.csv` | Problems removed by the clean-pool filter, per benchmark | 5 | `analyze_sampling.py` |
| `truncation_flags_qwenboxed.csv` | Benchmark × model cells with truncation > 10% (base on Minerva, 14.2%) | 1 | `analyze_sampling.py` |
| `selected_problems_qwenboxed.jsonl` | The 152 Step 3 problems (dictionary below) | 152 | `select_discovery.py` |
| `reverse_problems.jsonl` | Problems with Δ_base ≤ −0.25, kept for later controls; same fields as the selected file, with `reverse_cutoff` instead of the selection fields | 15 | `select_discovery.py` |
| `{samples_qwenboxed,repro_qwenboxed,gsm8k_gate_qwenboxed,prompt_elicitation}/<model>/run_meta.json` | Settings and versions of each generation run (prompt, sampling parameters, stop words and ids, vLLM version, GPU, resolved model path). The `results.jsonl` next to them is on OneDrive. | – | `run_stage1_generation.py` (prompt_elicitation: archived generator) |

### `outputs/stage1/`: S0 checkpoints

| path | contents | rows | producer |
|---|---|---:|---|
| `weight_diff.csv` | Relative and absolute Frobenius change vs base (and max abs change) per tensor and per attention head, for AZR and AceCoder | 3,814 | `weight_audit.py` |
| `weight_diff_special.csv` | The tensor rows for embeddings, `lm_head` and all norm weights | 118 | `weight_audit.py` |
| `weight_diff_summary.json` | Per model: tensor count, mean and max relative change, zero-change tensors | – | `weight_audit.py` |
| `weight_diff_{azr,acecoder}_heatmap.png` | Layer × module heatmaps of the change | – | `weight_audit.py` |
| `acecoder_functional_check.json` | Converted AceCoder vs base: sample generations and teacher-forced NLL | – | `validate_acecoder.py` |

### `outputs/stage1/`: Step 3 and 3f

| path | contents | rows | producer |
|---|---|---:|---|
| `step3_traces.jsonl` | AZR's correct trace per selected problem, with exact token ids (dictionary below) | 152 | `step3_traces.py` |
| `divergence_tokens.parquet` | One row per candidate token, with margins, both continuation branches, `confirmed`, `decisive` (dictionary below) | 1,044 | `step3_analyze.py` + `step3f_analyze.py` |
| `step3_pilot.json` | 20-problem pilot: candidates per problem, outcomes, GPU seconds, cost projection | – | `step3_analyze.py --pilot` |
| `step3_run_meta.json` | Settings and versions of the margin runs (3 models), the base-branch and AZR-branch continuations | – | `step3_margins.py`, `step3_continuations.py` |
| `step3/counts_per_problem.csv` | Candidates and confirmed tokens per problem: count, mean, median, min, max, by benchmark | 10 | `step3_analyze.py` |
| `step3/continuation_outcomes.csv` | Base-branch label counts by benchmark | 5 | `step3_analyze.py` |
| `step3/segment.csv` | Share of tokens before the first `\boxed`, mean relative position; all vs confirmed | 10 | `step3_analyze.py` |
| `step3/token_types.csv` | Token-type shares of AZR's and the base's token; all vs confirmed | 4 | `step3_analyze.py` |
| `step3/token_types_azr_by_benchmark.csv` | AZR token-type shares by benchmark | 10 | `step3_analyze.py` |
| `step3/top_azr_confirmed.csv`, `top_base_confirmed.csv` | 30 most frequent AZR / base tokens at confirmed positions | 30 each | `step3_analyze.py` |
| `step3/top_pairs_all.csv`, `top_pairs_confirmed.csv` | 30 most frequent (AZR token, base token) pairs | 30 each | `step3_analyze.py` |
| `step3/early_stopping.csv` | How often the base's token is end-of-text, a stop token, or starts a stop string | 10 | `step3_analyze.py` |
| `step3/margins.csv` | m_AZR and m_base quantiles (p10, median, p90); all vs confirmed | 10 | `step3_analyze.py` |
| `step3/acecoder_side.csv` | Confirmed tokens where m_AceCoder > 0, and where AceCoder's argmax is AZR's token | 15 | `step3_analyze.py` |
| `step3/step3f_outcomes.csv` | AZR-branch × base-branch label table, pooled and by benchmark | 20 | `step3f_analyze.py` |
| `step3/step3f_per_problem.csv` | Candidates, confirmed and decisive tokens per problem | 152 | `step3f_analyze.py` |
| `step3/step3f_problem_counts.csv` | Problems with confirmed and decisive tokens; decisive mean, median, max per problem | 5 | `step3f_analyze.py` |
| `step3/step3f_decisive_distribution.csv` | Number of problems with 0, 1, 2, … decisive tokens | 5 | `step3f_analyze.py` |
| `step3/step3f_pair_decisive_rates.csv` | For the top confirmed token pairs: confirmed, decisive, decisive rate | 12 | `step3f_analyze.py` |
| `step3/step3f_top_pairs_decisive.csv` | 30 most frequent token pairs among decisive tokens | 30 | `step3f_analyze.py` |
| `step3/step3f_profile.csv` | 3e statistics (position, segment, token types, margins, AceCoder agreement) for all, confirmed and decisive tokens | 23 | `step3f_analyze.py` |
| `step3/step3f_segment_by_benchmark.csv` | Position and segment by benchmark for each subset | 10 | `step3f_analyze.py` |
| `step3/step3f_reverse.csv` | Reverse cases (AZR branch wrong, base branch correct) and branch accuracies by benchmark | 5 | `step3f_analyze.py` |
| `step3/step3f_branch_lengths.csv` | Continuation lengths of the two branches for decisive tokens, the decisive `\(` → `$` pair, and candidates where both branches are correct or both wrong | 4 | `step3f_analyze.py` |

### `outputs/stage1/skill/`: skill analysis

All from [`reports/skill_analysis.ipynb`](../reports/skill_analysis.ipynb) (`src/stage1/skill.py`,
`src/stage1/skill_followups.py`). Contrasts are AZR − base, AZR − AceCoder and AceCoder − base.
Sections are in [`reports/skill_analysis.md`](../reports/skill_analysis.md).

| path | contents | rows |
|---|---|---:|
| `problem_features.parquet` | One row per discovery problem: metadata, p̂, code use, lengths, failure rates (dictionary below) | 1,383 |
| `metadata_inventory.csv` | Which metadata fields each benchmark has | 22 |
| `A_category_means.csv` | Mean Δ with bootstrap CI per category value (subject, level, course, …) | 222 |
| `B_logit_category_gains.csv` | Log-odds gain per category value, sample-level logistic with problem-clustered SE | 192 |
| `B_logit_heterogeneity.csv` | Wald test of equal log-odds gains across a category | 48 |
| `B_math_subject_by_level.csv` | MATH-500 mean Δ by subject × level | 21 |
| `C_winset_enrichment.csv` | Enrichment of category values among "win" problems (Fisher test, BH q) | 222 |
| `D_gsm8k_bins.csv`, `D_gsm8k_trend_tests.csv` | GSM8K Δ by step count, largest number and number count bins; Spearman and logistic trend tests (H1) | 42 / 9 |
| `E_rates.csv`, `E_paired.csv`, `E_enrichment.csv`, `E_within_azr.csv` | Code-use rates (spec detector), paired model differences, enrichment on win sets, AZR accuracy with vs without code | 15 / 10 / 10 / 5 |
| `E_*_strict.csv` | The same with the strict detector (code fences or keywords). Use these; see [decisions.md](decisions.md), "Dead ends". | 15 / 10 / 10 / 5 |
| `detector_rule_breakdown.csv` | Share of flagged samples by detector rule, per model | 3 |
| `F_failure_profile.csv` | On win problems: the losing model's wrong / truncated / no-answer shares and lengths | 10 |
| `H2_subject_contrasts.csv` | H2: pre-registered high-gain subjects vs the rest, raw and log-odds | 6 |
| `H3_flatness.csv` | H3: spread of category means for each contrast | 4 |
| `forest_{gsm8k,math500,minerva_math,olympiadbench}.png` | Forest plots of category means | – |
| `followups/gsm8k_step_accuracy.csv`, `gsm8k_short_vs_long.csv`, `gsm8k_steps.png` | Follow-up 1: GSM8K accuracy by step bin; short (1–3 or 0–3) vs long (4+) gains, raw and log-odds | 9 / 6 |
| `followups/subject_logodds_joint.csv` | Follow-up 2: per-subject log-odds gains from the three-model joint fit (MATH-500, OlympiadBench) | 33 |
| `followups/subject_heterogeneity_logodds.csv`, `subject_heterogeneity_raw.csv` | Follow-up 2: Wald test, Cochran Q, I², DerSimonian–Laird τ with Q-profile CI | 6 each |
| `followups/subject_gains_{math500,olympiadbench}.png` | Follow-up 2 figures | – |
| `followups/subject_robustness.csv`, `h2_drop_top3.csv` | Follow-up 3: leave-one-out and drop-top-3 for Precalculus, Number Theory, C&P; H2 after dropping the top 3 | 9 / 3 |
| `followups/olympiad_subfield_lengths.csv`, `olympiad_subfield_by_length.csv`, `olympiad_accuracy.csv`, `olympiad_algebra_length_model.csv` | Follow-up 4: OlympiadBench subfield × problem-length tertile; joint Algebra + length model | 4 / 12 / 7 / 33 |

### Figures and paper

| path | contents | producer |
|---|---|---|
| `reports/figures/{all,clean}_delta_{base,ace}_histograms_qwenboxed.png` | Δ histograms per benchmark, all and clean pools | `analyze_sampling.py` |
| `reports/figures/phat_base_vs_azr_qwenboxed.png` | p̂_base vs p̂_AZR scatter | `analyze_sampling.py` |
| `reports/figures/step3_counts_per_problem.png`, `step3_relative_position.png`, `step3_margins.png` | Candidates per problem; t/T of all vs confirmed tokens; margin distributions | `step3_analyze.py` |
| `reports/figures/step3f_outcomes.png`, `step3f_relative_position.png`, `step3f_decisive_per_problem.png` | Branch outcome table; t/T of all / confirmed / decisive; decisive tokens per problem | `step3f_analyze.py` |
| `paper/fig_subject_gains.pdf` | Forest plot of per-subject MATH-500 log-odds gains, three contrasts, from the joint fit | `make_paper_figures.py` |
| `paper/fig_divergence.pdf` | (a) 1,044 → 258 → 126 funnel with 56 reverse cases; (b) t/T of decisive tokens vs all candidates | `make_paper_figures.py` |
| `paper/appendix_numbers.csv` | Every number quoted in the paper's Appendix B: `id, value, source_file, how_computed` | `appendix_numbers.py` |

## Data dictionaries

### `divergence_tokens.parquet`

One row per **candidate**: a position t in an AZR trace where m_AZR > 0 > m_base (AZR's argmax is the
trace token y_t, the base's is not). 1,044 rows in 150 of the 152 problems.

| column | type | meaning |
|---|---|---|
| `problem_id`, `benchmark` | str | Problem (join key with `step3_traces.jsonl`). |
| `t` | int | 0-based index into the trace's `output_token_ids` (prompt excluded). The model predicts y_t from `prompt + y_<t`. |
| `T` | int | Trace length in output tokens (`len(output_token_ids)`). Use `df["T"]`, since `df.T` is the pandas transpose. |
| `rel_pos` | float | t / T. |
| `y_t`, `y_t_str` | int, str | AZR's trace token at t (id and decoded string). |
| `base_token`, `base_token_str` | int, str | The base's argmax token at t. |
| `m_azr`, `m_base`, `m_acecoder` | float32 | Margin of y_t under each model: m = ℓ[y_t] − max_{v≠y_t} ℓ[v], logits from `lm_head` in fp32. m_azr > 0 and m_base < 0 by construction; m_acecoder > 0 means AceCoder also prefers y_t. |
| `logprob_azr`, `logprob_base` | float32 | log p(y_t) under AZR and base. |
| `acecoder_argmax` | int | AceCoder's argmax token at t. |
| `continuation_label` | str | **Base branch:** the base continues greedily from `prompt + y_<t + base_token`; harness label of `prefix + continuation`: correct / wrong / truncated / no_answer. |
| `continuation_answer` | str | Answer the harness extracted from the base branch. |
| `continuation_tokens` | int | Generated tokens in the base branch (forced prefix excluded). |
| `finish_reason`, `stop_reason` | str | vLLM finish reason (`stop` / `length`) and the stop string that ended it (null when a stop token id ended it). |
| `generated` | bool | False if the forced token already stopped generation, so the prefix was graded as is (all True here). |
| `harness_trimmed` | bool | The harness's stop-word cut changed the text (all False). |
| `continuation_text` | str | Base-branch generated text (without the forced prefix). |
| `azr_branch_label`, `azr_branch_answer`, `azr_branch_tokens`, `azr_branch_finish_reason`, `azr_branch_stop_reason`, `azr_branch_generated`, `azr_branch_text` | | **AZR branch (3f):** the same, but the base continues from `prompt + y_<t + y_t` (AZR's own token). |
| `confirmed` | bool | `continuation_label == "wrong"` (258). |
| `decisive` | bool | `confirmed` and `azr_branch_label == "correct"` (126 tokens in 95 problems). **The Stage 2 patching targets.** |
| `segment` | str | `before_box` / `after_box`: whether t is before the first `\boxed` token of the trace. |
| `token_type_azr`, `token_type_base` | str | Rule-based class of y_t / base_token (`stage1.step3.token_type`): `word`, `format` (newline, `$`, `\[`, `\boxed`, chat tokens, markdown), `operator_math` (LaTeX commands, operators), `number`, `punct_space`, `end_of_text`. |
| `base_stops_early` | bool | The base's token is a stop token or starts a stop string. |
| `n_candidates_total` | int | Candidates in this problem. |
| `capped` | bool | The problem's candidates were subsampled by `--cap` (never; all False). |
| `delta_base`, `delta_ace` | float | Δ_base and Δ_ace of the problem (from `phat_qwenboxed.csv`). |

Reverse cases (AZR's token hurts the base): `azr_branch_label == "wrong"` and `continuation_label == "correct"` (56).

### `step3_traces.jsonl`

One line per selected problem (152). Teacher-force `prompt_token_ids + output_token_ids` exactly; don't
re-tokenize `text`.

| field | meaning |
|---|---|
| `problem_id`, `benchmark`, `gold_answer` | Problem and reference answer. |
| `sample_idx` | Which of AZR's 16 discovery samples this is: the lowest-index sample graded correct. |
| `prompt_token_ids` | The qwen-boxed prompt as token ids (`configs/stage1.yaml: prompt`). |
| `output_token_ids` | AZR's generated token ids, trimmed of stop-string tokens. Length `T`. |
| `T` | `len(output_token_ids)`. |
| `tokens_trimmed` | Trailing tokens removed because they formed a stop string (1 for 8 traces that ended on `assistant`, else 0). |
| `kept_stop_token` | The stop token id that ended generation and is kept as the last token (151643, `<|endoftext|>`), or null for the 8 trimmed traces. |
| `finish_reason`, `stop_reason` | From vLLM (`stop` for all; `stop_reason` is `assistant` for the 8 trimmed traces). |
| `text` | AZR's saved text (stop string already removed by vLLM). Re-grading it with the harness gives `correct`. |
| `phat_base`, `phat_acecoder`, `phat_azr`, `delta_base`, `delta_ace` | p̂ and Δ of the problem. |

### `selected_problems_qwenboxed.jsonl`

One line per selected problem (152): Δ_base ≥ 0.375 in the clean pool, up to `max_n` = 200.

| field | meaning |
|---|---|
| `problem_id`, `benchmark`, `index`, `question`, `gold_answer`, `source`, `split` | From `splits/discovery.jsonl`. |
| `phat_*`, `correct_*`, `wrong_*`, `no_answer_*`, `truncated_*`, `delta_base`, `delta_ace`, `base_format_failure_share`, `clean` | From `phat_qwenboxed.csv` (below). |
| `selection_cutoff`, `selection_pool`, `selection_samples_dir` | The selection arguments: 0.375, `clean`, `samples_qwenboxed`. |

### `phat_qwenboxed.csv`

One row per discovery problem (1,383), from the 16 qwen-boxed samples per model.

| column | meaning |
|---|---|
| `problem_id`, `benchmark` | Problem. |
| `phat_{base,acecoder,azr}` | p̂: correct samples / 16. |
| `{correct,wrong,no_answer,truncated}_{model}` | Label counts out of 16. |
| `delta_base` | p̂_AZR − p̂_base. |
| `delta_ace` | p̂_AZR − p̂_AceCoder. |
| `base_format_failure_share` | (no_answer_base + truncated_base) / (16 − correct_base); empty when the base never fails. |
| `clean` | `base_format_failure_share` ≤ 0.5 or empty: the base mostly fails with real wrong answers rather than format failures. The selection used the clean pool. |

### `skill/problem_features.parquet`

One row per discovery problem (1,383). Benchmark-specific columns are empty for other benchmarks.

| column | meaning |
|---|---|
| `problem_id`, `benchmark`, `gold_answer` | Problem. |
| `answer_type` | From the gold answer (`stage1.skill.answer_type`): integer, decimal, fraction, expression, tuple_or_set, interval, text |
| `problem_len_tokens`, `problem_len_tertile` | Question length in base-tokenizer tokens; tertile within the benchmark. |
| `math_subject`, `math_level` | MATH-500 subject (7) and level 1–5. |
| `minerva_course`, `answer_has_units` | Minerva course and whether the reference answer has a unit. |
| `olympiad_subfield`, `olympiad_answer_type`, `olympiad_multiple_answer` | OlympiadBench metadata. |
| `n_calc_steps`, `max_number`, `n_numbers` | GSM8K: `<<…>>` calculator annotations in the reference solution, largest number and count of numbers in the question. |
| `phat_{model}` | p̂ per model. |
| `code_use_rate_{model}` | Share of the 16 samples flagged by the original (loose) code-like detector, `stage1.skill.is_code_like`. The strict-detector rates are in `E_*_strict.csv`, not here. |
| `mean_len_{model}` | Mean output tokens. |
| `trunc_rate_{model}`, `noans_rate_{model}` | Share of truncated and no-answer samples. |
| `delta_base`, `delta_ace`, `delta_acebase` | AZR − base, AZR − AceCoder, AceCoder − base. |

## Not in git (OneDrive only)

Contents and sizes are in [`PACKAGING_INVENTORY.md`](../PACKAGING_INVENTORY.md) §7.

- **Current pipeline, large files:** `samples_qwenboxed/*/results.jsonl` (all 16 × 1,383 samples per model,
  with token ids), `repro_qwenboxed/`, `gsm8k_gate_qwenboxed/`, `prompt_elicitation/` (greedy outputs),
  `margins/<model>/*.npz` (per-position margins, log-probs and top-5 for all 152 traces),
  `step3_continuations/` and `step3_continuations_azr/` (continuation token ids). The converted AceCoder
  checkpoint is not in the bundle; build it from the GGUF ([setup.md](setup.md) §4).
- **Superseded** (bundle `azr_boxed_superseded`): the azr_boxed and v2-regrade runs and tables (`samples/`,
  `repro/`, `pilot*/`, `phat.csv`, `phat_v2.csv`, `repro_table*.csv`, `regrade_*.csv`, `prompt_elicitation*.csv`,
  `inspect_hypothesis_table*.csv`, `outputs/format_check.jsonl`), `reports/regrade_audit.md`,
  `reports/regrade_known_errors.md`, and the figures in `reports/figures/` without the `_qwenboxed` suffix or
  with `_v2`. `reports/stage1_summary.md` still links some of them.
