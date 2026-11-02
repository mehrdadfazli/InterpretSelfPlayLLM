# Stage 1 status: stopped after reproduction check

> **How to read this file.** This is the chronological Stage 1 run log. It includes the superseded
> `azr_boxed` prompt and the v2 re-grade, which were later replaced by the `qwen-boxed` prompt and the
> standard harness grader (section "Switch to qwen-boxed + harness grader" onward). The current pipeline
> and results are documented in [`docs/`](../docs/) and the [README](../README.md). Some links below point
> to superseded files (`reports/regrade_*.md`, figures without the `_qwenboxed` suffix, azr_boxed CSVs) that
> are not in git; they are in the OneDrive `azr_boxed_superseded` bundle (`PACKAGING_INVENTORY.md` §7).

## Step 0: checkpoint recovery and weight audit

The AceCoder f16 GGUF was pinned at revision `3c66f4f4` with SHA256
`d5e9f7b2a1134e881478d85e191c272cd880d7b29b16893910dcea7bd52039dc`,
converted to bf16 safetensors, and structurally checked against the Qwen base.
All 339 tensor names and shapes match. Every defined tokenizer ID matches; the
GGUF's remaining 399 entries are explicitly named padding slots.

Mean tensor-wise relative Frobenius change was `6.17e-4` for AZR and `1.69e-4`
for AceCoder. AceCoder's changes are distributed across attention and MLP
weights and are substantially smaller than AZR's. Nine LayerNorm tensors round
exactly back to the base in bf16; the other 330 tensors are nonzero. The
functional check produced fluent outputs, and mean absolute teacher-forced NLL
difference from the base was only `0.0072`.

Outputs:
- `outputs/stage1/weight_diff.csv`
- `outputs/stage1/weight_diff_{azr,acecoder}_heatmap.png`
- `outputs/stage1/acecoder_functional_check.json`

## Step 1: published-number reproduction

| model    | benchmark     |   n |   reported_accuracy |   observed_accuracy |   difference_points |   truncation_rate |   extraction_failure_rate |   mean_output_tokens |
|:---------|:--------------|----:|--------------------:|--------------------:|--------------------:|------------------:|--------------------------:|---------------------:|
| acecoder | math500       | 500 |              62.800 |              48.400 |             -14.400 |             0.020 |                     0.016 |              702.852 |
| azr      | math500       | 500 |              72.600 |              74.400 |               1.800 |             0.006 |                     0.004 |              686.160 |
| base     | math500       | 500 |              54.000 |              40.800 |             -13.200 |             0.046 |                     0.038 |             1096.696 |
| acecoder | olympiadbench | 675 |              27.400 |              19.111 |              -8.289 |             0.059 |                     0.059 |             1579.861 |
| azr      | olympiadbench | 675 |              38.200 |              36.296 |              -1.904 |             0.018 |                     0.019 |             1204.462 |
| base     | olympiadbench | 675 |              21.900 |              18.815 |              -3.085 |             0.087 |                     0.092 |             2035.676 |

- Revised AZR reproduction criterion: **PASS**.
- AceCoder is retained in all later steps.

### Gains over the shared-prompt base

| model    | benchmark     |   observed_gain |   paper_gain |
|:---------|:--------------|----------------:|-------------:|
| azr      | math500       |          33.600 |       18.600 |
| acecoder | math500       |           7.600 |        8.800 |
| azr      | olympiadbench |          17.481 |       16.300 |
| acecoder | olympiadbench |           0.296 |        5.500 |

AceCoder's MATH-500 gain (+7.6) is close to the paper's +8.8. Its OlympiadBench gain (+0.3) is below the paper's +5.5; this is a caveat, not a fallback trigger.

### Failure-label shares

| model    | benchmark     | failure_label   |   share |
|:---------|:--------------|:----------------|--------:|
| acecoder | math500       | wrong           |  0.4960 |
| acecoder | math500       | correct         |  0.4840 |
| acecoder | math500       | truncated       |  0.0200 |
| acecoder | olympiadbench | wrong           |  0.7467 |
| acecoder | olympiadbench | correct         |  0.1911 |
| acecoder | olympiadbench | truncated       |  0.0593 |
| acecoder | olympiadbench | no_answer       |  0.0030 |
| azr      | math500       | correct         |  0.7440 |
| azr      | math500       | wrong           |  0.2500 |
| azr      | math500       | truncated       |  0.0060 |
| azr      | olympiadbench | wrong           |  0.6163 |
| azr      | olympiadbench | correct         |  0.3630 |
| azr      | olympiadbench | truncated       |  0.0178 |
| azr      | olympiadbench | no_answer       |  0.0030 |
| base     | math500       | wrong           |  0.5460 |
| base     | math500       | correct         |  0.4080 |
| base     | math500       | truncated       |  0.0460 |
| base     | olympiadbench | wrong           |  0.7126 |
| base     | olympiadbench | correct         |  0.1881 |
| base     | olympiadbench | truncated       |  0.0874 |
| base     | olympiadbench | no_answer       |  0.0119 |

The paper does not state which prompts were used for its baseline rows. Per-model prompt choices are the likely explanation for the absolute base and AceCoder discrepancies. The official `run.sh` entry for `andrewzh2/Absolute_Zero_Reasoner-Base-7b` is another AZR-trained model, not evidence of how the Qwen baseline was prompted.

## Prompt elicitation on MATH-500

The second prompt is copied byte-for-byte from the official AZR evaluation `PROMPT_TEMPLATES["qwen-boxed"]`. The shared prompt for later stages remains `azr_boxed`.

| model    | prompt     |   accuracy |   mean_output_tokens |   correct_share |   wrong_share |   no_answer_share |   truncated_share |
|:---------|:-----------|-----------:|---------------------:|----------------:|--------------:|------------------:|------------------:|
| acecoder | azr_boxed  |     0.4840 |             702.8520 |          0.4840 |        0.4960 |            0.0000 |            0.0200 |
| acecoder | qwen-boxed |     0.6140 |             914.7500 |          0.6120 |        0.3540 |            0.0060 |            0.0280 |
| azr      | azr_boxed  |     0.7440 |             686.1600 |          0.7440 |        0.2500 |            0.0000 |            0.0060 |
| azr      | qwen-boxed |     0.7120 |            1060.6120 |          0.7120 |        0.2580 |            0.0000 |            0.0300 |
| base     | azr_boxed  |     0.4080 |            1096.6960 |          0.4080 |        0.5460 |            0.0000 |            0.0460 |
| base     | qwen-boxed |     0.5400 |            1311.1200 |          0.5380 |        0.4020 |            0.0040 |            0.0560 |

- Elicitation share: **0.393**.
- Base accuracy change: **+13.20 points**.
- AZR accuracy change: **-3.20 points** (drops under the Qwen prompt).

# Discovery-split sampling

Setup: discovery split only (**1,383** problems), **16** samples/problem, T=0.6,
top-p=0.95, max 8,192 tokens, shared `azr_boxed` prompt. All three models finished.

## Sampled accuracy (p̂)

| benchmark | base | acecoder | azr |
|:---|---:|---:|---:|
| gsm8k | 0.322 | 0.346 | 0.874 |
| math500 | 0.394 | 0.432 | 0.736 |
| minerva_math | 0.188 | 0.201 | 0.321 |
| olympiadbench | 0.179 | 0.206 | 0.366 |

AZR leads on every benchmark. AceCoder is near the base except a modest edge on
MATH-500 (+0.04). Mean Δ_base = p̂_AZR − p̂_base is **+0.384** overall
(+0.552 GSM8K, +0.343 MATH-500, +0.133 Minerva, +0.187 OlympiadBench). Mean
Δ_ace is **+0.358**. About **79%** of problems have Δ_base > 0.

## Divergence cutoffs (all pool)

Counts with Δ ≥ cutoff (of 1,383 problems):

| comparison | c=0.25 | 0.375 | 0.50 | 0.625 | 0.75 |
|:---|---:|---:|---:|---:|---:|
| AZR − base | 913 | 791 | 610 | 412 | 224 |
| AZR − AceCoder | 870 | 715 | 548 | 354 | 184 |

Per-benchmark Δ_base counts (all pool):

| benchmark | n | c=0.25 | 0.375 | 0.50 | 0.625 | 0.75 |
|:---|---:|---:|---:|---:|---:|---:|
| gsm8k | 659 | 592 | 548 | 460 | 324 | 179 |
| math500 | 250 | 166 | 131 | 82 | 45 | 22 |
| minerva_math | 136 | 32 | 24 | 13 | 11 | 8 |
| olympiadbench | 338 | 123 | 88 | 55 | 32 | 15 |

## Clean pool

Problems where base format-failure share (`no_answer`+`truncated` among failures)
> 0.5 are dropped. Only **6 / 1,383** removed (GSM8K 0, MATH-500 1, Minerva 4,
OlympiadBench 1). Clean-pool cutoff counts differ by ≤3 from the all-pool table.

## Diagnostics

- Base truncation under the 8K sample budget stays **below 5%** on every
  benchmark (max 4.8% on OlympiadBench). No >10% truncation flag.
- Base format failures are rare outside Minerva (`no_answer` 2.7% there).
- Figures: `reports/figures/{all,clean}_delta_{base,ace}_histograms.png`,
  `reports/figures/phat_base_vs_azr.png`.
- Tables: `outputs/stage1/phat.csv`, `sampling_performance.csv`,
  `delta_threshold_counts.csv`, `clean_filter_counts.csv`.

**STOP:** choose the discovery cutoff and pool (`all` or `clean`) before running
`scripts/select_discovery.py`.

## Re-grade (v2 extractor)

All saved outputs (Step 1 greedy under both prompts, Step 2 discovery samples) were re-graded on CPU with `src/stage1/extract_v2.py`; no new generation. v1 grades are untouched in `results.jsonl`; v2 grades sit beside them in `grades_v2.jsonl`.

Extraction order (first that yields an answer wins): `boxed_answer` (last box in or after the last `<answer>` block) → `answer_math` (whole block, if math and no words) → `answer_inline_math` (last `$…$` / `\(…\)` / `\[…\]` in the block; a list of segments separated only by commas/and/or is joined) → `answer_rhs` (right-hand side of the last `=`, if math, else the number right after it) → `answer_number` (last number in the block) → `boxed_any` (last box anywhere, only if the block yields nothing) → `tail_number` (only with no box, no block, and not truncated) → `none`. Grading is math_verify; GSM8K also accepts comma-free numeric equality. `truncated` labels are unchanged.

### Accuracy v1 → v2 and label flips

10407 of 71409 rows changed label; 79 went from correct to not correct.

| model    | benchmark     | run              |     n |   acc_v1 |   acc_v2 |   delta_points |   correct→no_answer |   correct→wrong |   no_answer→correct |   no_answer→wrong |   wrong→correct |   wrong→no_answer |
|:---------|:--------------|:-----------------|------:|---------:|---------:|---------------:|--------------------:|----------------:|--------------------:|------------------:|----------------:|------------------:|
| acecoder | gsm8k         | step2_samples    | 10544 |    34.65 |    74.00 |          39.36 |                   0 |               2 |                   1 |                 1 |            4151 |                35 |
| acecoder | math500       | step1_azr_boxed  |   500 |    48.40 |    57.40 |           9.00 |                   2 |               1 |                   0 |                 0 |              48 |                 3 |
| acecoder | math500       | step1_qwen_boxed |   500 |    61.40 |    61.80 |           0.40 |                   0 |               0 |                   0 |                 3 |               3 |                 1 |
| acecoder | math500       | step2_samples    |  4000 |    43.20 |    52.58 |           9.38 |                  18 |               5 |                   0 |                 6 |             398 |                54 |
| acecoder | minerva_math  | step2_samples    |  2176 |    20.08 |    22.75 |           2.67 |                   1 |               1 |                   4 |                54 |              56 |                25 |
| acecoder | olympiadbench | step1_azr_boxed  |   675 |    19.11 |    20.74 |           1.63 |                   0 |               0 |                   0 |                 2 |              11 |                 5 |
| acecoder | olympiadbench | step2_samples    |  5408 |    20.58 |    22.30 |           1.72 |                   0 |               1 |                   0 |                46 |              94 |                39 |
| azr      | gsm8k         | step2_samples    | 10544 |    87.41 |    87.71 |           0.30 |                   0 |               0 |                   0 |                 1 |              32 |                 0 |
| azr      | math500       | step1_azr_boxed  |   500 |    74.40 |    74.60 |           0.20 |                   0 |               0 |                   0 |                 0 |               1 |                 0 |
| azr      | math500       | step1_qwen_boxed |   500 |    71.20 |    72.40 |           1.20 |                   0 |               0 |                   0 |                 0 |               6 |                 0 |
| azr      | math500       | step2_samples    |  4000 |    73.62 |    74.05 |           0.43 |                   6 |               0 |                   0 |                 1 |              23 |                 7 |
| azr      | minerva_math  | step2_samples    |  2176 |    32.12 |    33.73 |           1.61 |                   0 |               0 |                   0 |                 0 |              35 |                 1 |
| azr      | olympiadbench | step1_azr_boxed  |   675 |    36.30 |    36.30 |           0.00 |                   0 |               0 |                   0 |                 2 |               0 |                 0 |
| azr      | olympiadbench | step2_samples    |  5408 |    36.65 |    36.59 |          -0.06 |                   0 |               6 |                   0 |                 4 |               3 |                 0 |
| base     | gsm8k         | step2_samples    | 10544 |    32.19 |    72.40 |          40.21 |                   0 |               2 |                   0 |                 2 |            4242 |                33 |
| base     | math500       | step1_azr_boxed  |   500 |    40.80 |    51.40 |          10.60 |                   1 |               1 |                   0 |                 0 |              55 |                 4 |
| base     | math500       | step1_qwen_boxed |   500 |    54.00 |    54.40 |           0.40 |                   0 |               0 |                   0 |                 2 |               1 |                 1 |
| base     | math500       | step2_samples    |  4000 |    39.35 |    49.55 |          10.20 |                  19 |               6 |                   0 |                 7 |             434 |                46 |
| base     | minerva_math  | step2_samples    |  2176 |    18.84 |    22.06 |           3.22 |                   0 |               1 |                   5 |                53 |              66 |                21 |
| base     | olympiadbench | step1_azr_boxed  |   675 |    18.81 |    20.74 |           1.93 |                   0 |               0 |                   0 |                 8 |              13 |                 4 |
| base     | olympiadbench | step2_samples    |  5408 |    17.92 |    19.90 |           1.98 |                   0 |               3 |                   3 |                26 |             107 |                42 |

### Anchor checks (should move ≤ 1 point)

| model   | run              | benchmark     |   reported_v1 |   acc_v1 |   acc_v2 |   delta_points | within_1pt   |
|:--------|:-----------------|:--------------|--------------:|---------:|---------:|---------------:|:-------------|
| base    | step1_qwen_boxed | math500       |         54.00 |    54.00 |    54.40 |           0.40 | True         |
| azr     | step1_azr_boxed  | math500       |         74.40 |    74.40 |    74.60 |           0.20 | True         |
| azr     | step1_azr_boxed  | olympiadbench |         36.30 |    36.30 |    36.30 |           0.00 | True         |

### Share of rows graded by each rule

| model    | benchmark     | run              |   boxed_answer |   answer_math |   answer_inline_math |   answer_rhs |   answer_number |   boxed_any |   tail_number |   none |
|:---------|:--------------|:-----------------|---------------:|--------------:|---------------------:|-------------:|----------------:|------------:|--------------:|-------:|
| acecoder | gsm8k         | step2_samples    |          0.103 |         0.320 |                0.000 |        0.078 |           0.491 |       0.004 |         0.000 |  0.004 |
| acecoder | math500       | step1_azr_boxed  |          0.068 |         0.464 |                0.076 |        0.022 |           0.128 |       0.212 |         0.000 |  0.030 |
| acecoder | math500       | step1_qwen_boxed |          0.000 |         0.000 |                0.000 |        0.000 |           0.000 |       0.966 |         0.006 |  0.028 |
| acecoder | math500       | step2_samples    |          0.120 |         0.419 |                0.064 |        0.024 |           0.132 |       0.205 |         0.002 |  0.034 |
| acecoder | minerva_math  | step2_samples    |          0.075 |         0.271 |                0.095 |        0.023 |           0.119 |       0.365 |         0.027 |  0.024 |
| acecoder | olympiadbench | step1_azr_boxed  |          0.037 |         0.319 |                0.070 |        0.007 |           0.076 |       0.421 |         0.004 |  0.067 |
| acecoder | olympiadbench | step2_samples    |          0.090 |         0.299 |                0.064 |        0.009 |           0.058 |       0.424 |         0.010 |  0.047 |
| azr      | gsm8k         | step2_samples    |          0.998 |         0.000 |                0.000 |        0.000 |           0.000 |       0.001 |         0.000 |  0.000 |
| azr      | math500       | step1_azr_boxed  |          0.970 |         0.004 |                0.000 |        0.000 |           0.000 |       0.020 |         0.000 |  0.006 |
| azr      | math500       | step1_qwen_boxed |          0.000 |         0.000 |                0.000 |        0.000 |           0.000 |       0.970 |         0.000 |  0.030 |
| azr      | math500       | step2_samples    |          0.976 |         0.002 |                0.000 |        0.000 |           0.000 |       0.017 |         0.001 |  0.005 |
| azr      | minerva_math  | step2_samples    |          0.949 |         0.002 |                0.004 |        0.002 |           0.011 |       0.027 |         0.000 |  0.005 |
| azr      | olympiadbench | step1_azr_boxed  |          0.923 |         0.000 |                0.000 |        0.000 |           0.000 |       0.056 |         0.003 |  0.018 |
| azr      | olympiadbench | step2_samples    |          0.929 |         0.000 |                0.000 |        0.000 |           0.000 |       0.056 |         0.001 |  0.013 |
| base     | gsm8k         | step2_samples    |          0.104 |         0.320 |                0.000 |        0.060 |           0.508 |       0.004 |         0.000 |  0.003 |
| base     | math500       | step1_azr_boxed  |          0.072 |         0.470 |                0.100 |        0.012 |           0.138 |       0.152 |         0.000 |  0.056 |
| base     | math500       | step1_qwen_boxed |          0.000 |         0.000 |                0.000 |        0.000 |           0.000 |       0.938 |         0.008 |  0.054 |
| base     | math500       | step2_samples    |          0.142 |         0.411 |                0.071 |        0.022 |           0.145 |       0.172 |         0.003 |  0.033 |
| base     | minerva_math  | step2_samples    |          0.093 |         0.250 |                0.112 |        0.021 |           0.119 |       0.345 |         0.027 |  0.032 |
| base     | olympiadbench | step1_azr_boxed  |          0.044 |         0.384 |                0.080 |        0.009 |           0.056 |       0.323 |         0.012 |  0.092 |
| base     | olympiadbench | step2_samples    |          0.098 |         0.317 |                0.079 |        0.007 |           0.064 |       0.373 |         0.007 |  0.054 |

### Ambiguity flags

`answer_number_multi`: the answer block held several distinct numbers and the last one was taken. `think_box_disagrees`: a box inside `<think>` differs from the answer-block result (the answer block wins).

| model    | benchmark     | run              |     n |   answer_number_multi |   answer_number_multi_correct |   think_box_disagrees |
|:---------|:--------------|:-----------------|------:|----------------------:|------------------------------:|----------------------:|
| acecoder | gsm8k         | step2_samples    | 10544 |                   545 |                           123 |                     2 |
| acecoder | math500       | step1_azr_boxed  |   500 |                    18 |                            10 |                     0 |
| acecoder | math500       | step1_qwen_boxed |   500 |                     0 |                             0 |                     0 |
| acecoder | math500       | step2_samples    |  4000 |                   157 |                            61 |                     1 |
| acecoder | minerva_math  | step2_samples    |  2176 |                   122 |                             7 |                     5 |
| acecoder | olympiadbench | step1_azr_boxed  |   675 |                    18 |                             2 |                     0 |
| acecoder | olympiadbench | step2_samples    |  5408 |                   148 |                            16 |                     4 |
| azr      | gsm8k         | step2_samples    | 10544 |                     1 |                             0 |                     0 |
| azr      | math500       | step1_azr_boxed  |   500 |                     0 |                             0 |                     0 |
| azr      | math500       | step1_qwen_boxed |   500 |                     0 |                             0 |                     0 |
| azr      | math500       | step2_samples    |  4000 |                     0 |                             0 |                     0 |
| azr      | minerva_math  | step2_samples    |  2176 |                     2 |                             0 |                     2 |
| azr      | olympiadbench | step1_azr_boxed  |   675 |                     0 |                             0 |                     1 |
| azr      | olympiadbench | step2_samples    |  5408 |                     0 |                             0 |                     5 |
| base     | gsm8k         | step2_samples    | 10544 |                   609 |                           135 |                     3 |
| base     | math500       | step1_azr_boxed  |   500 |                    14 |                             8 |                     0 |
| base     | math500       | step1_qwen_boxed |   500 |                     0 |                             0 |                     0 |
| base     | math500       | step2_samples    |  4000 |                   160 |                            64 |                    12 |
| base     | minerva_math  | step2_samples    |  2176 |                   131 |                             5 |                     7 |
| base     | olympiadbench | step1_azr_boxed  |   675 |                    14 |                             3 |                     0 |
| base     | olympiadbench | step2_samples    |  5408 |                   157 |                            15 |                     9 |

### Gold answers that are words

Problems whose gold has 3+ consecutive letters outside LaTeX commands; the letter check in `answer_math` could hurt them. Not special-cased.

| model    | benchmark     | run              |   problems |   rows |   acc_v1 |   acc_v2 |
|:---------|:--------------|:-----------------|-----------:|-------:|---------:|---------:|
| acecoder | math500       | step1_azr_boxed  |          4 |      4 |    0.500 |    0.500 |
| acecoder | math500       | step1_qwen_boxed |          4 |      4 |    0.750 |    0.750 |
| acecoder | math500       | step2_samples    |          3 |     48 |    0.333 |    0.250 |
| acecoder | minerva_math  | step2_samples    |          3 |     48 |    0.271 |    0.271 |
| acecoder | olympiadbench | step1_azr_boxed  |          1 |      1 |    0.000 |    0.000 |
| acecoder | olympiadbench | step2_samples    |          1 |     16 |    0.000 |    0.000 |
| azr      | math500       | step1_azr_boxed  |          4 |      4 |    0.750 |    1.000 |
| azr      | math500       | step1_qwen_boxed |          4 |      4 |    0.000 |    0.750 |
| azr      | math500       | step2_samples    |          3 |     48 |    0.521 |    0.667 |
| azr      | minerva_math  | step2_samples    |          3 |     48 |    0.021 |    0.062 |
| azr      | olympiadbench | step1_azr_boxed  |          1 |      1 |    0.000 |    0.000 |
| azr      | olympiadbench | step2_samples    |          1 |     16 |    0.000 |    0.000 |
| base     | math500       | step1_azr_boxed  |          4 |      4 |    0.250 |    0.500 |
| base     | math500       | step1_qwen_boxed |          4 |      4 |    0.500 |    0.500 |
| base     | math500       | step2_samples    |          3 |     48 |    0.333 |    0.271 |
| base     | minerva_math  | step2_samples    |          3 |     48 |    0.250 |    0.250 |
| base     | olympiadbench | step1_azr_boxed  |          1 |      1 |    0.000 |    0.000 |
| base     | olympiadbench | step2_samples    |          1 |     16 |    0.000 |    0.000 |

Golds: `math500/4`: `Evelyn`, `math500/120`: `even`, `math500/358`: `ellipse`, `math500/398`: `Navin`, `olympiadbench/73`: `f(x)=+b,wherebisanarbitraryinteger,isanarbitrarypositiveintegerwith\mho()=0`, `minerva_math/139`: `\lambda_{\text{red}}/\sqrt{2}`, `minerva_math/250`: `SRAC=LRAC`, `minerva_math/251`: `SRMC=LRMC`

### Step 1 (v2): gains over base vs. paper

| model    | benchmark     |   observed_gain_v2 |   paper_gain |   observed_gain_v1 |
|:---------|:--------------|-------------------:|-------------:|-------------------:|
| azr      | math500       |              23.20 |        18.60 |              33.60 |
| acecoder | math500       |               6.00 |         8.80 |               7.60 |
| azr      | olympiadbench |              15.56 |        16.30 |              17.48 |
| acecoder | olympiadbench |               0.00 |         5.50 |               0.30 |

Failure-label shares (v2, azr_boxed):

| model    | benchmark     |   correct |   no_answer |   truncated |   wrong |
|:---------|:--------------|----------:|------------:|------------:|--------:|
| acecoder | math500       |    0.5740 |      0.0100 |      0.0200 |  0.3960 |
| acecoder | olympiadbench |    0.2074 |      0.0074 |      0.0593 |  0.7259 |
| azr      | math500       |    0.7460 |      0.0000 |      0.0060 |  0.2480 |
| azr      | olympiadbench |    0.3630 |      0.0000 |      0.0178 |  0.6193 |
| base     | math500       |    0.5140 |      0.0100 |      0.0460 |  0.4300 |
| base     | olympiadbench |    0.2074 |      0.0059 |      0.0874 |  0.6993 |

### Prompt elicitation on MATH-500 (v2)

| model    | prompt     |   accuracy |   mean_output_tokens |   correct_share |   wrong_share |   no_answer_share |   truncated_share |
|:---------|:-----------|-----------:|---------------------:|----------------:|--------------:|------------------:|------------------:|
| acecoder | azr_boxed  |     0.5740 |             702.8520 |          0.5740 |        0.3960 |            0.0100 |            0.0200 |
| acecoder | qwen-boxed |     0.6180 |             914.7500 |          0.6180 |        0.3520 |            0.0020 |            0.0280 |
| azr      | azr_boxed  |     0.7460 |             686.1600 |          0.7460 |        0.2480 |            0.0000 |            0.0060 |
| azr      | qwen-boxed |     0.7240 |            1060.6120 |          0.7240 |        0.2460 |            0.0000 |            0.0300 |
| base     | azr_boxed  |     0.5140 |            1096.6960 |          0.5140 |        0.4300 |            0.0100 |            0.0460 |
| base     | qwen-boxed |     0.5440 |            1311.1200 |          0.5400 |        0.4020 |            0.0020 |            0.0560 |

- Elicitation share: **0.129** (v1 0.393).
- Base change under qwen-boxed: **+3.00** points (v1 +13.20).
- AZR change under qwen-boxed: **-2.20** points (v1 -3.20).

### Step 2 (v2): sampled accuracy p̂

| benchmark     |   base_v1 |   acecoder_v1 |   azr_v1 |   base_v2 |   acecoder_v2 |   azr_v2 |
|:--------------|----------:|--------------:|---------:|----------:|--------------:|---------:|
| gsm8k         |     0.322 |         0.346 |    0.874 |     0.724 |         0.740 |    0.877 |
| math500       |     0.394 |         0.432 |    0.736 |     0.495 |         0.526 |    0.741 |
| minerva_math  |     0.188 |         0.201 |    0.321 |     0.221 |         0.227 |    0.337 |
| olympiadbench |     0.179 |         0.206 |    0.366 |     0.199 |         0.223 |    0.366 |

Mean Δ per benchmark (v2):

| benchmark     |   delta_base |   delta_ace |
|:--------------|-------------:|------------:|
| gsm8k         |        0.153 |       0.137 |
| math500       |        0.245 |       0.215 |
| minerva_math  |        0.117 |       0.110 |
| olympiadbench |        0.167 |       0.143 |

Counts with Δ ≥ cutoff (v2):

| pool   | comparison     | benchmark     |    n |   c=0.25 |   c=0.375 |   c=0.5 |   c=0.625 |   c=0.75 |
|:-------|:---------------|:--------------|-----:|---------:|----------:|--------:|----------:|---------:|
| all    | AZR − AceCoder | gsm8k         |  659 |      189 |        96 |      45 |        20 |        7 |
| all    | AZR − AceCoder | math500       |  250 |      111 |        67 |      38 |        22 |        6 |
| all    | AZR − AceCoder | minerva_math  |  136 |       28 |        19 |      13 |         7 |        4 |
| all    | AZR − AceCoder | olympiadbench |  338 |       99 |        61 |      35 |        17 |        7 |
| all    | AZR − AceCoder | pooled        | 1383 |      427 |       243 |     131 |        66 |       24 |
| all    | AZR − base     | gsm8k         |  659 |      199 |       108 |      59 |        24 |        7 |
| all    | AZR − base     | math500       |  250 |      116 |        82 |      48 |        28 |       13 |
| all    | AZR − base     | minerva_math  |  136 |       29 |        19 |      13 |         9 |        6 |
| all    | AZR − base     | olympiadbench |  338 |      112 |        80 |      49 |        26 |       10 |
| all    | AZR − base     | pooled        | 1383 |      456 |       289 |     169 |        87 |       36 |
| clean  | AZR − AceCoder | gsm8k         |  658 |      189 |        96 |      45 |        20 |        7 |
| clean  | AZR − AceCoder | math500       |  241 |      108 |        65 |      36 |        21 |        5 |
| clean  | AZR − AceCoder | minerva_math  |  134 |       27 |        18 |      12 |         6 |        4 |
| clean  | AZR − AceCoder | olympiadbench |  337 |       99 |        61 |      35 |        17 |        7 |
| clean  | AZR − AceCoder | pooled        | 1370 |      423 |       240 |     128 |        64 |       23 |
| clean  | AZR − base     | gsm8k         |  658 |      199 |       108 |      59 |        24 |        7 |
| clean  | AZR − base     | math500       |  241 |      113 |        80 |      46 |        27 |       12 |
| clean  | AZR − base     | minerva_math  |  134 |       28 |        18 |      12 |         8 |        5 |
| clean  | AZR − base     | olympiadbench |  337 |      112 |        80 |      49 |        26 |       10 |
| clean  | AZR − base     | pooled        | 1370 |      452 |       286 |     166 |        85 |       34 |

Clean-filter removals (v2):

| benchmark     |   total |   removed |
|:--------------|--------:|----------:|
| gsm8k         |     659 |         1 |
| math500       |     250 |         9 |
| minerva_math  |     136 |         2 |
| olympiadbench |     338 |         1 |
| pooled        |    1383 |        13 |

Figures: `reports/figures/{all,clean}_delta_{base,ace}_histograms_v2.png`, `reports/figures/phat_base_vs_azr_v2.png`.

### Outputs that restart the turn with `Assistant:`

Share of outputs whose text starts with `Assistant:` (after leading whitespace), and v2 accuracy split by it.

| model    | benchmark     | run              |     n |   starts_with_assistant |   acc_v2_if_assistant |   acc_v2_otherwise |
|:---------|:--------------|:-----------------|------:|------------------------:|----------------------:|-------------------:|
| acecoder | gsm8k         | step2_samples    | 10544 |                   0.527 |                 0.728 |              0.753 |
| acecoder | math500       | step1_azr_boxed  |   500 |                   0.728 |                 0.577 |              0.566 |
| acecoder | math500       | step1_qwen_boxed |   500 |                   0.000 |               nan     |              0.618 |
| acecoder | math500       | step2_samples    |  4000 |                   0.630 |                 0.511 |              0.551 |
| acecoder | minerva_math  | step2_samples    |  2176 |                   0.244 |                 0.192 |              0.239 |
| acecoder | olympiadbench | step1_azr_boxed  |   675 |                   0.587 |                 0.199 |              0.219 |
| acecoder | olympiadbench | step2_samples    |  5408 |                   0.513 |                 0.204 |              0.243 |
| azr      | gsm8k         | step2_samples    | 10544 |                   0.000 |               nan     |              0.877 |
| azr      | math500       | step1_azr_boxed  |   500 |                   0.000 |               nan     |              0.746 |
| azr      | math500       | step1_qwen_boxed |   500 |                   0.000 |               nan     |              0.724 |
| azr      | math500       | step2_samples    |  4000 |                   0.000 |               nan     |              0.741 |
| azr      | minerva_math  | step2_samples    |  2176 |                   0.000 |               nan     |              0.337 |
| azr      | olympiadbench | step1_azr_boxed  |   675 |                   0.000 |               nan     |              0.363 |
| azr      | olympiadbench | step2_samples    |  5408 |                   0.000 |               nan     |              0.366 |
| base     | gsm8k         | step2_samples    | 10544 |                   0.562 |                 0.710 |              0.742 |
| base     | math500       | step1_azr_boxed  |   500 |                   0.802 |                 0.509 |              0.535 |
| base     | math500       | step1_qwen_boxed |   500 |                   0.000 |               nan     |              0.544 |
| base     | math500       | step2_samples    |  4000 |                   0.665 |                 0.477 |              0.532 |
| base     | minerva_math  | step2_samples    |  2176 |                   0.292 |                 0.195 |              0.231 |
| base     | olympiadbench | step1_azr_boxed  |   675 |                   0.649 |                 0.174 |              0.270 |
| base     | olympiadbench | step2_samples    |  5408 |                   0.550 |                 0.178 |              0.225 |

### Remaining extraction errors (from the audit)

From reading `reports/regrade_audit.md` and every correct→not-correct row (79 rows from 21 problems):

- **Word answers are lost (40 of the 79; mainly math500/398 "Navin" and math500/120 "even").** When the gold is a word ("Navin", "Evelyn", "even"), the letter check sends `<answer> Navin </answer>` to `none`. Per the review, this is not special-cased. See the word-gold table above: the effect is a few points on 3–4 MATH-500 problems, mixed in sign.
- **Spelled-out numbers.** "There are five down quarks…" and "four treeks equals one squig" give `none`. "…six different [110]-type directions in the (111) plane" gives `111`.
- **Several solutions where the gold has one.** Examples: `\boxed{1 \text{ and } -4}` and `\boxed{f(x) = 1 \text{ or } f(x) = x}`. v1 graded these correct only because `strip_string` cut the box down to `\boxed{1`. v2 grades the full list wrong, which is arguably the right call.
- **Mixed numbers.** `137$\frac{1}{2}$ miles` gives `\frac{1}{2}`.
- **`answer_number` picks the wrong number.** Examples: "any of the four numbers 1, 2, 7, or 14" gives 14; "12π inches per second" gives 12. When the block holds several distinct numbers (`answer_number_multi`), only about 22% of those rows are graded correct for base and AceCoder on GSM8K, against about 72% overall. Treat those rows as low-confidence.
- **`tail_number` relabels some no-answer outputs.** Some `no_answer` outputs (no tags, no box) become `wrong`. This changes the label but never makes an answer correct by accident in the audit.
- **Gold-side bug, shared with v1.** The official gold parser turns `15\mbox{ cm}^2` into `15^2` (math500/467). Outputs that answer `15` are graded wrong by both extractors.

Remaining false negatives: of the 10 sampled base rows still wrong or no_answer under v2 (GSM8K and MATH-500), all 10 are genuinely wrong answers.

Tables: `outputs/stage1/regrade_flips.csv`, `regrade_rule_shares.csv`, `regrade_flags.csv`, `prompt_start_v2.csv`, `regrade_anchors.csv`, and the `*_v2` files. Audit: `reports/regrade_audit.md`.

**STOP:** the prompt, cutoff and pool are still to be chosen; `scripts/select_discovery.py` has not been run.

## Switch to qwen-boxed + harness grader

All remaining Stage 1 work uses one prompt for all three models, `qwen-boxed`, graded with the vendored Qwen2.5-Math harness (`src/stage1/harness.py`, which calls `parser.extract_answer`, `parser.strip_string` and `evaluate.new_math_equal_process` directly). The harness's own scorer is math_verify; `grader.math_equal` is not used by the vendored `evaluate.py`. `data_name` is the harness data directory (`math500`, `olympiadbench`, `minerva_math`, `gsm8k`); `parse_ground_truth` and `extract_answer` treat `math500` and `math` identically. The v2 extractor is unused. All `azr_boxed` outputs are untouched.

### Tokenization and stop tokens

The prompt is `PROMPT_TEMPLATES["qwen-boxed"]` from the AZR repo, byte-for-byte, fed as a raw string (no tokenizer chat template):

```text
'<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{input}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n<|im_start|>assistant\n'
```

`<|im_start|>`, `<|im_end|>` and `<|endoftext|>` each encode to a single special-token id, identical in all three tokenizers (checked offline, and asserted at load time in every new run): **151644**, **151645**, **151643**. All three models configure EOS as `<|endoftext|>` (151643) only, so every new run sets `stop_token_ids=[151645, 151643]` explicitly.

| model    | checked_in           |   <|im_start|> |   <|im_end|> |   <|endoftext|> | stop_token_ids   | stop                                                                           |
|:---------|:---------------------|---------------:|-------------:|----------------:|:-----------------|:-------------------------------------------------------------------------------|
| base     | gsm8k_gate_qwenboxed |         151644 |       151645 |          151643 | [151645, 151643] | ['</s>', '<|im_end|>', '<|endoftext|>', 'assistant', 'user', '_end', '_start'] |
| acecoder | gsm8k_gate_qwenboxed |         151644 |       151645 |          151643 | [151645, 151643] | ['</s>', '<|im_end|>', '<|endoftext|>', 'assistant', 'user', '_end', '_start'] |
| azr      | gsm8k_gate_qwenboxed |         151644 |       151645 |          151643 | [151645, 151643] | ['</s>', '<|im_end|>', '<|endoftext|>', 'assistant', 'user', '_end', '_start'] |

**The earlier prompt-elicitation run set no `stop_token_ids`**, so it stopped only at `<|endoftext|>`. In practice no output in that run ever emitted `<|im_end|>`, so the difference did not matter there:

| model    |   n |   emitted_im_end |   ended_on_endoftext |   truncated |
|:---------|----:|-----------------:|---------------------:|------------:|
| base     | 500 |                0 |                  472 |          28 |
| acecoder | 500 |                0 |                  486 |          14 |
| azr      | 500 |                0 |                  485 |          15 |

**Stop strings.** A 20-problem pilot with the two stop ids only showed that the base never emits `<|im_end|>` (or `<|im_start|>`): after answering it writes the next turn as plain text ("You are a helpful assistant…", "user\nWhat is…") until the token limit (24 of 320 base samples truncated, 13 of them by this run-on after a boxed answer). `math_eval.py` stops these with stop strings, so every new run also passes its exact list `stop=['</s>', '<|im_end|>', '<|endoftext|>', 'assistant', 'user', '_end', '_start']` to vLLM, as the harness does. Grading cuts the text at the same words before extraction (`harness_trimmed` counts rows where that changed the text). The plain words `assistant` and `user` can also end a legitimate trace early; that is the harness's behaviour and is kept. In the greedy GSM8K gate, nearly all string stops come right after a boxed answer, when the model starts a new turn (AZR 82 of 84, base 54 of 56); a few cut a trace early, including one inside the word "tro*user*s". The id-only pilots are kept in `outputs/stage1/pilot_qwenboxed_idstops/`. The MATH-500 rows below come from the earlier elicitation run (ids/EOS only); for grading, the harness cut gives the same extraction as stopping would.

### Reproduction check (greedy, max 16,000 new tokens)

Pass criterion: base and AceCoder within 3 points of the paper on both benchmarks. AZR's paper numbers are under its native prompt and are shown for information only. `earlier_grading` is the AZR-style extractor + math_verify used in the first prompt-elicitation analysis; `ours_harness` is the pure vendored harness.

| model    | benchmark     |   n |   paper |   ours_harness |   difference | criterion   |   earlier_grading | source                         |
|:---------|:--------------|----:|--------:|---------------:|-------------:|:------------|------------------:|:-------------------------------|
| base     | math500       | 500 |   54.00 |          54.60 |         0.60 | PASS        |             54.00 | prompt_elicitation (re-graded) |
| base     | olympiadbench | 675 |   21.90 |          21.63 |        -0.27 | PASS        |            nan    | repro_qwenboxed (new)          |
| acecoder | math500       | 500 |   62.80 |          61.80 |        -1.00 | PASS        |             61.40 | prompt_elicitation (re-graded) |
| acecoder | olympiadbench | 675 |   27.40 |          28.59 |         1.19 | PASS        |            nan    | repro_qwenboxed (new)          |
| azr      | math500       | 500 |   72.60 |          72.40 |        -0.20 | info only   |             71.20 | prompt_elicitation (re-graded) |
| azr      | olympiadbench | 675 |   38.20 |          34.07 |        -4.13 | info only   |            nan    | repro_qwenboxed (new)          |

OlympiadBench failure labels (qwen-boxed):

| model    | benchmark     |   correct |   wrong |   no_answer |   truncated |   mean_output_tokens |   harness_trimmed |   stopped_by_string |
|:---------|:--------------|----------:|--------:|------------:|------------:|---------------------:|------------------:|--------------------:|
| base     | olympiadbench |     0.212 |   0.676 |       0.024 |       0.089 |             2103.344 |                 0 |                  29 |
| acecoder | olympiadbench |     0.286 |   0.653 |       0.001 |       0.059 |             1662.339 |                 0 |                   0 |
| azr      | olympiadbench |     0.341 |   0.615 |       0.000 |       0.044 |             1590.593 |                 0 |                   1 |

- Reproduction criterion: **PASS**.

### GSM8K gate (659 discovery problems, greedy, max 16,000 new tokens)

| model    |   n |   accuracy |   correct_share |   wrong_share |   no_answer_share |   truncated_share |   mean_output_tokens |   harness_trimmed |   stopped_by_string |
|:---------|----:|-----------:|----------------:|--------------:|------------------:|------------------:|---------------------:|------------------:|--------------------:|
| base     | 659 |     83.156 |           0.830 |         0.164 |             0.003 |             0.003 |              284.800 |                 0 |                  56 |
| acecoder | 659 |     86.495 |           0.865 |         0.134 |             0.000 |             0.002 |              264.519 |                 0 |                   2 |
| azr      | 659 |     88.771 |           0.888 |         0.111 |             0.000 |             0.002 |              323.522 |                 0 |                  84 |

- Base accuracy **83.2%** → gate: **proceed**.

### Step 5: discovery resampling under qwen-boxed

1,383 discovery problems, 16 samples each, T=0.6, top-p=0.95, top-k=-1, max 8,192 tokens, seed 0, stop ids as above. Samples: `outputs/stage1/samples_qwenboxed/`.

Sampled accuracy p̂ (qwen-boxed):

| benchmark     |   base |   acecoder |   azr |
|:--------------|-------:|-----------:|------:|
| gsm8k         |  0.799 |      0.853 | 0.875 |
| math500       |  0.538 |      0.610 | 0.710 |
| minerva_math  |  0.171 |      0.269 | 0.301 |
| olympiadbench |  0.193 |      0.245 | 0.323 |

Mean Δ per benchmark:

| benchmark     |   delta_base |   delta_ace |
|:--------------|-------------:|------------:|
| gsm8k         |        0.076 |       0.022 |
| math500       |        0.172 |       0.100 |
| minerva_math  |        0.131 |       0.033 |
| olympiadbench |        0.131 |       0.079 |

Truncation, no-answer and length per model × benchmark:

| benchmark     | model    |   sampled_accuracy |   truncation_share |   no_answer_share |   wrong_share |   mean_output_tokens |
|:--------------|:---------|-------------------:|-------------------:|------------------:|--------------:|---------------------:|
| gsm8k         | acecoder |             0.8533 |             0.0006 |            0.0008 |        0.1454 |             240.9044 |
| gsm8k         | azr      |             0.8753 |             0.0113 |            0.0062 |        0.1153 |             385.7953 |
| gsm8k         | base     |             0.7989 |             0.0402 |            0.0224 |        0.1650 |             570.4851 |
| math500       | acecoder |             0.6095 |             0.0150 |            0.0060 |        0.3703 |             604.2155 |
| math500       | azr      |             0.7097 |             0.0147 |            0.0050 |        0.2720 |             728.4502 |
| math500       | base     |             0.5380 |             0.0325 |            0.0198 |        0.4145 |             723.1793 |
| minerva_math  | acecoder |             0.2688 |             0.0152 |            0.0441 |        0.6723 |             638.5777 |
| minerva_math  | azr      |             0.3015 |             0.0312 |            0.0404 |        0.6268 |             877.0892 |
| minerva_math  | base     |             0.1710 |             0.1420 |            0.0965 |        0.5974 |            1620.7284 |
| olympiadbench | acecoder |             0.2446 |             0.0412 |            0.0030 |        0.7112 |            1028.7714 |
| olympiadbench | azr      |             0.3234 |             0.0257 |            0.0018 |        0.6494 |            1073.3020 |
| olympiadbench | base     |             0.1927 |             0.0790 |            0.0192 |        0.7114 |            1281.3219 |

- Base truncation > 10%: **minerva_math** (14.2%)

Counts with Δ ≥ cutoff:

| pool   | comparison     | benchmark     |    n |   c=0.25 |   c=0.375 |   c=0.5 |   c=0.625 |   c=0.75 |
|:-------|:---------------|:--------------|-----:|---------:|----------:|--------:|----------:|---------:|
| all    | AZR − AceCoder | gsm8k         |  659 |       37 |        10 |       3 |         1 |        1 |
| all    | AZR − AceCoder | math500       |  250 |       55 |        24 |      10 |         5 |        1 |
| all    | AZR − AceCoder | minerva_math  |  136 |       17 |         4 |       0 |         0 |        0 |
| all    | AZR − AceCoder | olympiadbench |  338 |       61 |        28 |       8 |         1 |        0 |
| all    | AZR − AceCoder | pooled        | 1383 |      170 |        66 |      21 |         7 |        2 |
| all    | AZR − base     | gsm8k         |  659 |       83 |        29 |       9 |         3 |        2 |
| all    | AZR − base     | math500       |  250 |       85 |        52 |      31 |        15 |        3 |
| all    | AZR − base     | minerva_math  |  136 |       34 |        28 |      18 |         9 |        4 |
| all    | AZR − base     | olympiadbench |  338 |       99 |        65 |      28 |         9 |        2 |
| all    | AZR − base     | pooled        | 1383 |      301 |       174 |      86 |        36 |       11 |
| clean  | AZR − AceCoder | gsm8k         |  471 |       37 |        10 |       3 |         1 |        1 |
| clean  | AZR − AceCoder | math500       |  234 |       55 |        24 |      10 |         5 |        1 |
| clean  | AZR − AceCoder | minerva_math  |  103 |       13 |         3 |       0 |         0 |        0 |
| clean  | AZR − AceCoder | olympiadbench |  328 |       59 |        27 |       8 |         1 |        0 |
| clean  | AZR − AceCoder | pooled        | 1136 |      164 |        64 |      21 |         7 |        2 |
| clean  | AZR − base     | gsm8k         |  471 |       78 |        28 |       9 |         3 |        2 |
| clean  | AZR − base     | math500       |  234 |       84 |        51 |      31 |        15 |        3 |
| clean  | AZR − base     | minerva_math  |  103 |       16 |        11 |       5 |         0 |        0 |
| clean  | AZR − base     | olympiadbench |  328 |       96 |        62 |      28 |         9 |        2 |
| clean  | AZR − base     | pooled        | 1136 |      274 |       152 |      73 |        27 |        7 |

Clean-filter removals:

| benchmark     |   total |   removed |
|:--------------|--------:|----------:|
| gsm8k         |     659 |       188 |
| math500       |     250 |        16 |
| minerva_math  |     136 |        33 |
| olympiadbench |     338 |        10 |
| pooled        |    1383 |       247 |

Figures: `reports/figures/{all,clean}_delta_{base,ace}_histograms_qwenboxed.png`, `reports/figures/phat_base_vs_azr_qwenboxed.png`.

#### azr_boxed vs. qwen-boxed p̂

`azr_boxed` uses the original grades of the first Step 2 run.

| benchmark     |   base_azr_boxed |   base_qwen-boxed |   acecoder_azr_boxed |   acecoder_qwen-boxed |   azr_azr_boxed |   azr_qwen-boxed |
|:--------------|-----------------:|------------------:|---------------------:|----------------------:|----------------:|-----------------:|
| gsm8k         |            0.322 |             0.799 |                0.346 |                 0.853 |           0.874 |            0.875 |
| math500       |            0.394 |             0.538 |                0.432 |                 0.610 |           0.736 |            0.710 |
| minerva_math  |            0.188 |             0.171 |                0.201 |                 0.269 |           0.321 |            0.301 |
| olympiadbench |            0.179 |             0.193 |                0.206 |                 0.245 |           0.366 |            0.323 |

**STOP:** the cutoff and pool are still to be chosen; `scripts/select_discovery.py` has not been run (use `--samples_dir samples_qwenboxed` when it is).

## Step 3: Divergence tokens

Spec: `step3_divergence_tokens_spec.md`. Inputs: the 152 problems in `outputs/stage1/selected_problems_qwenboxed.jsonl` (Δ_base ≥ 0.375, clean pool) and the qwen-boxed samples. `reverse_problems.jsonl` is not used.

### Key numbers

- **Candidates** (m_azr > 0 > m_base): **1,044** over 152 problems (median 6 per problem); no cap applied.
- **Confirmed divergence tokens** (base continuation ends `wrong`): **258** (24.7% of candidates), in 106 of 152 problems.
- **Continuation outcomes** (pooled): correct 762, wrong 258, truncated 23, no_answer 1.
- **AceCoder sides with AZR** (m_acecoder > 0) at 29.1% of confirmed tokens (25.9% of all candidates).
- **Base prefers to stop** (end-of-text or a stop-string start) at 0.0% of confirmed tokens and 0.4% of all candidates.

### Setup and sanity checks

- **Traces (3a):** AZR's lowest-index correct sample per problem. 8 of 152 ended on a stop string (`assistant`) and had one trailing stop-string token removed; the rest end on `<|endoftext|>`, which is kept. Mean trace length 692 tokens.
- **Teacher forcing (3b):** HF transformers, bf16 weights, batch size 1, sdpa attention; final hidden states go through `lm_head` in fp32 in chunks of 1,024 positions. Per-position margin, log-prob and top-5 ids/logits are in `outputs/stage1/margins/<model>/`.
- **Fraction of positions with m > 0** over all 105,180 trace positions: AZR 0.980, base 0.974, AceCoder 0.976.
- **AZR argmax agrees with its own trace** on 3 problems:

| problem_id   |   T |   argmax_agrees |
|:-------------|----:|----------------:|
| gsm8k/100    | 228 |           0.969 |
| gsm8k/1094   | 404 |           0.968 |
| gsm8k/1129   | 497 |           0.964 |

- **Continuations (3d):** base, vLLM greedy, prefix caching, stop ids `[151645, 151643]` plus the harness stop strings, total output (forced prefix + continuation) capped at 8,192 tokens, graded with the harness. When the base's preferred token is itself a stop token or contains a stop string, the base would have stopped there, so nothing is generated and the prefix is graded as is.

### Pilot and cost

- Pilot: 20 problems (seed 0), 129 candidates, outcomes correct 91, wrong 37, truncated 1.
- Continuation GPU time: 11.7 s per problem, 1.82 s per candidate. Teacher forcing (3 models, all 152 problems): 0.9 min.
- Projected for all problems: 0.53 A100-hours → no cap needed (limit 10 h).
- Actual total (margins + continuations): 0.80 A100-hours.

### Counts per problem

| benchmark     | quantity   |   count |   mean |   50% |   min |    max |
|:--------------|:-----------|--------:|-------:|------:|------:|-------:|
| pooled        | candidates | 152.000 |  6.868 | 6.500 | 0.000 | 19.000 |
| pooled        | confirmed  | 152.000 |  1.697 | 1.000 | 0.000 | 12.000 |
| gsm8k         | candidates |  28.000 |  5.571 | 6.000 | 0.000 | 11.000 |
| gsm8k         | confirmed  |  28.000 |  1.286 | 1.000 | 0.000 |  6.000 |
| math500       | candidates |  51.000 |  6.804 | 7.000 | 0.000 | 14.000 |
| math500       | confirmed  |  51.000 |  1.608 | 1.000 | 0.000 |  9.000 |
| minerva_math  | candidates |  11.000 |  6.455 | 6.000 | 1.000 | 11.000 |
| minerva_math  | confirmed  |  11.000 |  1.364 | 0.000 | 0.000 |  8.000 |
| olympiadbench | candidates |  62.000 |  7.581 | 6.000 | 2.000 | 19.000 |
| olympiadbench | confirmed  |  62.000 |  2.016 | 1.500 | 0.000 | 12.000 |

### Continuation outcomes

| benchmark     |   correct |   no_answer |   truncated |   wrong |    n |
|:--------------|----------:|------------:|------------:|--------:|-----:|
| gsm8k         |       118 |           0 |           2 |      36 |  156 |
| math500       |       258 |           0 |           7 |      82 |  347 |
| minerva_math  |        55 |           0 |           1 |      15 |   71 |
| olympiadbench |       331 |           1 |          13 |     125 |  470 |
| pooled        |       762 |           1 |          23 |     258 | 1044 |

### Position

`before_box`: share of tokens before the first `\boxed{` in the trace.

| benchmark     | scope     |    n |   before_box |   mean_rel_pos |
|:--------------|:----------|-----:|-------------:|---------------:|
| pooled        | all       | 1044 |        0.987 |          0.364 |
| pooled        | confirmed |  258 |        1.000 |          0.181 |
| gsm8k         | all       |  156 |        0.955 |          0.438 |
| gsm8k         | confirmed |   36 |        1.000 |          0.249 |
| math500       | all       |  347 |        0.991 |          0.331 |
| math500       | confirmed |   82 |        1.000 |          0.127 |
| minerva_math  | all       |   71 |        0.972 |          0.399 |
| minerva_math  | confirmed |   15 |        1.000 |          0.267 |
| olympiadbench | all       |  470 |        0.996 |          0.358 |
| olympiadbench | confirmed |  125 |        1.000 |          0.186 |

![relative position](figures/step3_relative_position.png)

### Token types

Rules on the decoded token: number, operator/math (incl. LaTeX commands), format (`\boxed`, `$`, `\[`, newline, chat tokens, and markdown `**`/`#`), end of text, word, punctuation/whitespace. Any token containing a backslash that is not a format token counts as operator/math.

| scope     | side   |    n |   format |   number |   operator_math |   punct_space |   word |
|:----------|:-------|-----:|---------:|---------:|----------------:|--------------:|-------:|
| all       | azr    | 1044 |    0.206 |    0.029 |           0.144 |         0.057 |  0.565 |
| all       | base   | 1044 |    0.183 |    0.029 |           0.101 |         0.091 |  0.597 |
| confirmed | azr    |  258 |    0.260 |    0.016 |           0.136 |         0.039 |  0.550 |
| confirmed | base   |  258 |    0.221 |    0.008 |           0.062 |         0.105 |  0.605 |

AZR token type by benchmark:

| benchmark     | scope     |    n |   azr_format |   azr_number |   azr_operator_math |   azr_punct_space |   azr_word |
|:--------------|:----------|-----:|-------------:|-------------:|--------------------:|------------------:|-----------:|
| pooled        | all       | 1044 |        0.206 |        0.029 |               0.144 |             0.057 |      0.565 |
| pooled        | confirmed |  258 |        0.260 |        0.016 |               0.136 |             0.039 |      0.550 |
| gsm8k         | all       |  156 |        0.154 |        0.026 |               0.128 |             0.077 |      0.615 |
| gsm8k         | confirmed |   36 |        0.111 |        0.000 |               0.167 |             0.111 |      0.611 |
| math500       | all       |  347 |        0.202 |        0.023 |               0.167 |             0.069 |      0.539 |
| math500       | confirmed |   82 |        0.317 |        0.012 |               0.146 |             0.037 |      0.488 |
| minerva_math  | all       |   71 |        0.197 |        0.014 |               0.169 |             0.028 |      0.592 |
| minerva_math  | confirmed |   15 |        0.133 |        0.000 |               0.200 |             0.000 |      0.667 |
| olympiadbench | all       |  470 |        0.228 |        0.036 |               0.128 |             0.045 |      0.564 |
| olympiadbench | confirmed |  125 |        0.280 |        0.024 |               0.112 |             0.024 |      0.560 |

### Most frequent tokens at confirmed positions

Top 30 (AZR token → base-preferred token) pairs:

| AZR token    | base token   |   count |
|:-------------|:-------------|--------:|
| ` \(`        | ` $`         |      28 |
| ` determine` | ` find`      |       9 |
| ` determine` | ` solve`     |       6 |
| ` the`       | ` this`      |       4 |
| `Let`        | `Step`       |       3 |
| `:`          | `**:`        |       3 |
| ` \`         | ` $(`        |       3 |
| `).\n\n`     | `).`         |       3 |
| ` **`        | ` Determine` |       2 |
| ` follow`    | ` first`     |       2 |
| ` \`         | ` `          |       2 |
| `.\n\n`      | `.\n`        |       2 |
| `)`          | `),`         |       2 |
| ` \`         | ` $\`        |       2 |
| ` will`      | ` can`       |       2 |
| ` the`       | ` $`         |       2 |
| ` the`       | `,`          |       2 |
| ` given`     | `,`          |       2 |
| ` one`       | ` the`       |       2 |
| ` is`        | ` must`      |       2 |
| ` the`       | ` that`      |       2 |
| ` all`       | ` the`       |       2 |
| `Sub`        | `Now`        |       2 |
| `1`          | `Step`       |       2 |
| `left`       | `frac`       |       1 |
| ` follow`    | ` consider`  |       1 |
| `.`          | `,`          |       1 |
| ` bottle`    | ` juice`     |       1 |
| ` **`        | ` In`        |       1 |
| `)`          | `)\n\n`      |       1 |

Top 30 AZR tokens:

| AZR token    |   count |
|:-------------|--------:|
| ` \(`        |      34 |
| ` determine` |      17 |
| ` the`       |      17 |
| ` \`         |      14 |
| ` **`        |      10 |
| ` (`         |       6 |
| ` follow`    |       4 |
| `Let`        |       4 |
| `:`          |       4 |
| ` for`       |       4 |
| `)`          |       3 |
| `.\n\n`      |       3 |
| `-`          |       3 |
| ` Therefore` |       3 |
| `\`          |       3 |
| `}`          |       3 |
| `).\n\n`     |       3 |
| `:\n`        |       3 |
| ` $`         |       3 |
| `1`          |       3 |
| ` we`        |       2 |
| ` `          |       2 |
| ` number`    |       2 |
| ` a`         |       2 |
| ` will`      |       2 |
| `,`          |       2 |
| ` x`         |       2 |
| ` given`     |       2 |
| ` one`       |       2 |
| ` is`        |       2 |

Top 30 base-preferred tokens:

| base token   |   count |
|:-------------|--------:|
| ` $`         |      32 |
| ` find`      |      10 |
| ` the`       |      10 |
| `,`          |       9 |
| ` solve`     |       6 |
| `Step`       |       5 |
| ` \`         |       5 |
| `).`         |       4 |
| ` this`      |       4 |
| ` that`      |       4 |
| `**:`        |       3 |
| `:`          |       3 |
| `),`         |       3 |
| ` $\`        |       3 |
| ` can`       |       3 |
| ` $(`        |       3 |
| `frac`       |       2 |
| ` Determine` |       2 |
| ` In`        |       2 |
| `:\n\n`      |       2 |
| ` first`     |       2 |
| ` +`         |       2 |
| ` Calculate` |       2 |
| ` `          |       2 |
| ` and`       |       2 |
| `.\n`        |       2 |
| ` The`       |       2 |
| ` equation`  |       2 |
| ` given`     |       2 |
| `\`          |       2 |

Top 30 pairs over all candidates (for comparison):

| AZR token    | base token   |   count |
|:-------------|:-------------|--------:|
| ` \(`        | ` $`         |      54 |
| ` determine` | ` find`      |      15 |
| ` determine` | ` solve`     |      13 |
| `]\n`        | `]\n\n`      |      11 |
| `\)`         | `\`          |      10 |
| ` \`         | ` $\`        |      10 |
| ` the`       | ` this`      |       9 |
| `\`          | `\[`         |       9 |
| ` \`         | ` `          |       8 |
| `)`          | `),`         |       8 |
| `Thus`       | `Therefore`  |       7 |
| `).\n\n`     | `).`         |       7 |
| ` \(`        | ` the`       |       7 |
| ` =`         | ` \`         |       6 |
| `:`          | `**:`        |       6 |
| `.\n`        | `.`          |       5 |
| `(\`         | `boxed`      |       5 |
| `Let`        | `Step`       |       5 |
| ` \`         | ` $(`        |       5 |
| ` \`         | `\n`         |       4 |
| ` follow`    | ` first`     |       4 |
| `,`          | `.`          |       4 |
| ` this`      | ` the`       |       4 |
| ` the`       | ` \(`        |       4 |
| ` follow`    | ` use`       |       4 |
| ` how`       | ` the`       |       3 |
| ` one`       | ` the`       |       3 |
| `}\n`        | `}`          |       3 |
| `.\n\n`      | `:\n\n`      |       3 |
| `:\n`        | ` `          |       3 |

### Early stopping

`base_eot_or_stop_token`: the base prefers `<|endoftext|>` or `<|im_end|>`. `base_starts_stop_string`: that, or a token that begins one of the harness stop strings.

| benchmark     | scope     |    n |   base_eot_or_stop_token |   base_starts_stop_string |
|:--------------|:----------|-----:|-------------------------:|--------------------------:|
| pooled        | all       | 1044 |                    0.000 |                     0.004 |
| pooled        | confirmed |  258 |                    0.000 |                     0.000 |
| gsm8k         | all       |  156 |                    0.000 |                     0.000 |
| gsm8k         | confirmed |   36 |                    0.000 |                     0.000 |
| math500       | all       |  347 |                    0.000 |                     0.000 |
| math500       | confirmed |   82 |                    0.000 |                     0.000 |
| minerva_math  | all       |   71 |                    0.000 |                     0.028 |
| minerva_math  | confirmed |   15 |                    0.000 |                     0.000 |
| olympiadbench | all       |  470 |                    0.000 |                     0.004 |
| olympiadbench | confirmed |  125 |                    0.000 |                     0.000 |

### Margins

| benchmark     | scope     |    n |   m_azr_p10 |   m_azr_median |   m_azr_p90 |   m_base_p10 |   m_base_median |   m_base_p90 |
|:--------------|:----------|-----:|------------:|---------------:|------------:|-------------:|----------------:|-------------:|
| pooled        | all       | 1044 |       0.080 |          0.488 |       1.454 |       -1.000 |          -0.308 |       -0.045 |
| pooled        | confirmed |  258 |       0.076 |          0.509 |       1.601 |       -1.460 |          -0.372 |       -0.056 |
| gsm8k         | all       |  156 |       0.103 |          0.543 |       1.537 |       -1.051 |          -0.317 |       -0.068 |
| gsm8k         | confirmed |   36 |       0.064 |          0.462 |       0.980 |       -1.149 |          -0.412 |       -0.053 |
| math500       | all       |  347 |       0.094 |          0.510 |       1.620 |       -1.104 |          -0.316 |       -0.046 |
| math500       | confirmed |   82 |       0.139 |          0.660 |       2.205 |       -1.749 |          -0.388 |       -0.071 |
| minerva_math  | all       |   71 |       0.055 |          0.403 |       1.026 |       -0.894 |          -0.286 |       -0.062 |
| minerva_math  | confirmed |   15 |       0.022 |          0.226 |       0.981 |       -1.287 |          -0.304 |       -0.071 |
| olympiadbench | all       |  470 |       0.079 |          0.468 |       1.394 |       -0.900 |          -0.300 |       -0.040 |
| olympiadbench | confirmed |  125 |       0.070 |          0.521 |       1.437 |       -1.175 |          -0.359 |       -0.053 |

![margins](figures/step3_margins.png)

### AceCoder at confirmed tokens

`frac_m_ace_pos`: AceCoder's margin for AZR's token is positive (AceCoder sides with AZR). `frac_ace_argmax_is_azr` is the same quantity computed from the argmax.

| benchmark     | problems           |   n_confirmed |   frac_m_ace_pos |   frac_ace_argmax_is_azr |
|:--------------|:-------------------|--------------:|-----------------:|-------------------------:|
| pooled        | all                |           258 |            0.291 |                    0.291 |
| pooled        | delta_ace >= 0.375 |           122 |            0.287 |                    0.287 |
| pooled        | delta_ace < 0.375  |           136 |            0.294 |                    0.294 |
| gsm8k         | all                |            36 |            0.278 |                    0.278 |
| gsm8k         | delta_ace >= 0.375 |            10 |            0.200 |                    0.200 |
| gsm8k         | delta_ace < 0.375  |            26 |            0.308 |                    0.308 |
| math500       | all                |            82 |            0.280 |                    0.280 |
| math500       | delta_ace >= 0.375 |            52 |            0.308 |                    0.308 |
| math500       | delta_ace < 0.375  |            30 |            0.233 |                    0.233 |
| minerva_math  | all                |            15 |            0.200 |                    0.200 |
| minerva_math  | delta_ace >= 0.375 |             3 |            0.333 |                    0.333 |
| minerva_math  | delta_ace < 0.375  |            12 |            0.167 |                    0.167 |
| olympiadbench | all                |           125 |            0.312 |                    0.312 |
| olympiadbench | delta_ace >= 0.375 |            57 |            0.281 |                    0.281 |
| olympiadbench | delta_ace < 0.375  |            68 |            0.338 |                    0.338 |

### Examples (10 random confirmed tokens)

⟦…⟧ marks the position: AZR's token vs. the base's preferred token; ±30 tokens of AZR's trace around it.

**olympiadbench/291** (t=469/766, m_azr=0.40, m_base=-0.08, m_ace=-0.12; gold `\sqrt{3}`, base continuation answer `Norealsolutions`)

```text
… \]

This gives us three possible solutions:
\[ x = 0 \]
\[ x^2 - 3 = 0 \]
\[ x⟦AZR: '^' | base: ' ='⟧2 = 3 \]
\[ x = \pm \sqrt{3} \]

So, the potential solutions are:
\[ x = 0…
```

**math500/7** (t=8/564, m_azr=1.55, m_base=-0.39, m_ace=0.14; gold `90`, base continuation answer `78.69`)

```text
…To find the angle between the two lines⟦AZR: ' given' | base: ','⟧ by the equations \(2x = 3y = -z\) and \(6x = -y = -4z\), we need to…
```

**olympiadbench/565** (t=45/659, m_azr=1.60, m_base=-1.25, m_ace=-0.53; gold `7`, base continuation answer `9`)

```text
…00 and 400, we will analyze the properties of perfect squares in this range and check which digits can and cannot appear.

1.⟦AZR: ' **' | base: ' First'⟧Identify the range of perfect squares:**
   - The smallest perfect square in this range is \(10^2 = 100\…
```

**math500/82** (t=87/704, m_azr=0.81, m_base=-0.26, m_ace=-0.15; gold `\frac{3}{2}`, base continuation answer `1`)

```text
… through two points \((x_1, y_1)\) and \((x_2, y_2)\) is given by:

⟦AZR: '\\' | base: '\\['⟧[
m = \frac{y_2 - y_1}{x_2 - x_1}
\]

Let's denote the coordinates of…
```

**minerva_math/143** (t=46/301, m_azr=0.02, m_base=-0.30, m_ace=-0.17; gold `1`, base continuation answer `2\times10^{11}`)

```text
… to consider the process of nucleosynthesis during the Big Bang. The formation of He nuclei primarily occurred during the first few minutes after the Big Bang,⟦AZR: ' during' | base: ' when'⟧ a period called the "primordial nucleosynthesis."

The key process for the formation of He nuclei is the fusion of two protons (hydrogen…
```

**olympiadbench/188** (t=614/1243, m_azr=1.38, m_base=-0.88, m_ace=-0.76; gold `17.5`, base continuation answer `24.375`)

```text
…     -0.20x - 0.10y = -3
     \]
     Multiply through by -10 to clear⟦AZR: ' the' | base: ' decimals'⟧ decimals:
     \[
     2x + y = 30
     \]

5. **Express $y$ in terms of $…
```

**gsm8k/1239** (t=61/312, m_azr=0.54, m_base=-0.47, m_ace=-0.27; gold `50`, base continuation answer `8`)

```text
….
2. Convert the total time into hours.
3. Calculate the percentage of the 8-hour day spent cleaning.

Let's go through each step⟦AZR: ' in' | base: ':\n\n'⟧ detail:

1. **Calculate the total time needed to clean all 80 classrooms:**
   - It takes 15 minutes per classroom.
…
```

**olympiadbench/633** (t=131/1276, m_azr=0.44, m_base=-0.07, m_ace=0.03; gold `\frac{12}{5}`, base continuation answer `\frac{5+\sqrt{313}}{2}`)

```text
…}\) and \(\overline{BC}\) at \(C\).

2. **Determine the length of \(AB\):**
  ⟦AZR: ' Using' | base: ' Since'⟧ the Pythagorean theorem in \(\triangle ABC\):
   \[
   AB = \sqrt{AC^2 + BC^2} =…
```

**olympiadbench/270** (t=597/1059, m_azr=0.18, m_base=-0.26, m_ace=-0.31; gold `[-1,-\frac{1}{2}]`, base continuation answer `k\le-\frac{1}{2}`)

```text
… \) can be rewritten as:
\[ f(x) = 1 - 3y + k(1 - 2y) = 1⟦AZR: ' -' | base: ' +'⟧ 3y + k - 2ky = (1 + k) - (3 + 2k)y. \]

We need to find…
```

**olympiadbench/171** (t=318/1735, m_azr=1.41, m_base=-0.25, m_ace=-0.83; gold `623`, base continuation answer `221`)

```text
…, 9 (since \( h \) and \( t \) must be distinct and \( h \) cannot be 1).

Let's test⟦AZR: ' each' | base: ' \\('⟧ value:
- \( t = 2 \): \( h = 2 \) (not distinct from \( t \))
- \( t = …
```

### Deviations from the spec

- The selected-problems file is `selected_problems_qwenboxed.jsonl` (the spec names `selected_problems.jsonl`); it is the Δ_base ≥ 0.375 clean-pool selection from the qwen-boxed samples.
- `lm_head` is applied in fp32 to bf16 hidden states, so margins are not quantized to bf16 (bf16 logits would produce many exact ties).
- Token types: markdown `**`/`#` tokens are counted as format tokens (the spec's list does not mention them).
- Forced tokens that are a stop token or contain a stop string are graded without generation (see above). A stop string spanning the forced prefix and the generated text is not detected by vLLM, which only checks generated text; the harness cut at grading still applies.

### Interpretation caveat

`confirmed` uses one greedy base continuation per candidate and has no matched control: the spec does not continue the base from `y_<t + y_t` (AZR's own token). With base p̂ around 0.3 on these problems, some greedy continuations would end `wrong` even from AZR's token, so not every confirmed token is causal. That control costs about as much as this run (~0.5 A100-hours) and would be the natural first step before patching.

Outputs: `outputs/stage1/divergence_tokens.parquet`, `outputs/stage1/margins/`, `outputs/stage1/step3/*.csv`, `outputs/stage1/step3_run_meta.json`, `outputs/stage1/step3_pilot.json`. Figures: `reports/figures/step3_*.png`.

**STOP:** patching is the next stage and needs separate instructions.

## Step 3f: Matched control

Spec: `step3f_matched_control_instructions.md`. For each of the 1,044 Step 3 candidates, the base also continues greedily from `prompt + y_<t + y_t`, where y_t is **AZR's own token** (the *AZR branch*). The 3d continuation from the base's preferred token is the *base branch* (`continuation_label`, unchanged). Settings are identical to 3d: vLLM greedy, prefix caching, stop ids `[151645, 151643]` plus the harness stop strings, 8,192-token total output cap, harness grading. A token is **decisive** when the AZR branch ends `correct` and the base branch ends `wrong`.

### Key numbers

- **Decisive tokens: 126** of 1,044 candidates (12.1%), in **95 of 152 problems**.
- **Of the 258 confirmed tokens, 126 are decisive (48.8%).** On the other 132, the AZR branch also failed: 127 wrong, 5 truncated.
- **Reverse cases** (AZR branch `wrong`, base branch `correct`, so AZR's token hurts the base): **56** (5.4% of candidates); 61 counting truncated and no-answer AZR branches.
- **Branch accuracy overall:** the AZR branch ends correct on 80.0% of candidates and the base branch on 73.0%.
- **Cost:** 0.54 A100-hours (1,044 generations; 0 graded without generation because y_t stops generation or the cap was reached). No pilot; under the 2 A100-hour stop rule.

### Outcome table (rows: AZR branch, columns: base branch)

**pooled**

| AZR branch   |   correct |   wrong |   truncated |   no_answer |
|:-------------|----------:|--------:|------------:|------------:|
| correct      |       701 |     126 |           8 |           0 |
| wrong        |        56 |     127 |          11 |           1 |
| truncated    |         5 |       5 |           4 |           0 |
| no_answer    |         0 |       0 |           0 |           0 |

**gsm8k**

| AZR branch   |   correct |   wrong |   truncated |   no_answer |
|:-------------|----------:|--------:|------------:|------------:|
| correct      |       107 |      21 |           1 |           0 |
| wrong        |        10 |      14 |           0 |           0 |
| truncated    |         1 |       1 |           1 |           0 |
| no_answer    |         0 |       0 |           0 |           0 |

**math500**

| AZR branch   |   correct |   wrong |   truncated |   no_answer |
|:-------------|----------:|--------:|------------:|------------:|
| correct      |       242 |      46 |           1 |           0 |
| wrong        |        15 |      33 |           5 |           0 |
| truncated    |         1 |       3 |           1 |           0 |
| no_answer    |         0 |       0 |           0 |           0 |

**minerva_math**

| AZR branch   |   correct |   wrong |   truncated |   no_answer |
|:-------------|----------:|--------:|------------:|------------:|
| correct      |        53 |       4 |           1 |           0 |
| wrong        |         2 |      11 |           0 |           0 |
| truncated    |         0 |       0 |           0 |           0 |
| no_answer    |         0 |       0 |           0 |           0 |

**olympiadbench**

| AZR branch   |   correct |   wrong |   truncated |   no_answer |
|:-------------|----------:|--------:|------------:|------------:|
| correct      |       299 |      55 |           5 |           0 |
| wrong        |        29 |      69 |           6 |           1 |
| truncated    |         3 |       1 |           2 |           0 |
| no_answer    |         0 |       0 |           0 |           0 |

![step3f outcomes](figures/step3f_outcomes.png)

### Decisive tokens per problem

| benchmark     |   problems |   with_confirmed |   with_decisive |   decisive_tokens |   decisive_mean |   decisive_median |   decisive_max |
|:--------------|-----------:|-----------------:|----------------:|------------------:|----------------:|------------------:|---------------:|
| gsm8k         |         28 |               19 |              17 |                21 |            0.75 |              1.00 |              2 |
| math500       |         51 |               38 |              36 |                46 |            0.90 |              1.00 |              3 |
| minerva_math  |         11 |                5 |               4 |                 4 |            0.36 |              0.00 |              1 |
| olympiadbench |         62 |               44 |              38 |                55 |            0.89 |              1.00 |              4 |
| pooled        |        152 |              106 |              95 |               126 |            0.83 |              1.00 |              4 |

Distribution (all problems, including the 2 with no candidates):

|   decisive tokens |   problems |
|------------------:|-----------:|
|                 0 |         57 |
|                 1 |         70 |
|                 2 |         20 |
|                 3 |          4 |
|                 4 |          1 |

![decisive per problem](figures/step3f_decisive_per_problem.png)

### Agreement with the old `confirmed` flag

| AZR branch outcome on confirmed tokens   |   count |   share |
|:-----------------------------------------|--------:|--------:|
| correct                                  |     126 |   0.488 |
| wrong                                    |     127 |   0.492 |
| truncated                                |       5 |   0.019 |
| no_answer                                |       0 |   0.000 |

Decisive is a subset of confirmed by construction (it requires the base branch to end `wrong`).

### Decisive rate for the top 10 confirmed token pairs

| AZR token                         | base token          |   confirmed |   decisive |   decisive rate |   AZR branch also wrong |
|:----------------------------------|:--------------------|------------:|-----------:|----------------:|------------------------:|
| ` \(`                             | ` $`                |          28 |         20 |           0.714 |                       8 |
| ` determine`                      | ` find`             |           9 |          4 |           0.444 |                       5 |
| ` determine`                      | ` solve`            |           6 |          2 |           0.333 |                       4 |
| ` the`                            | ` this`             |           4 |          2 |           0.500 |                       2 |
| `Let`                             | `Step`              |           3 |          1 |           0.333 |                       2 |
| `:`                               | `**:`               |           3 |          2 |           0.667 |                       1 |
| ` \`                              | ` $(`               |           3 |          1 |           0.333 |                       2 |
| `).\n\n`                          | `).`                |           3 |          3 |           1.000 |                       0 |
| ` **`                             | ` Determine`        |           2 |          1 |           0.500 |                       1 |
| ` follow`                         | ` first`            |           2 |          1 |           0.500 |                       1 |
| ` \(` → ` $`                      | (highlight, pooled) |          28 |         20 |           0.714 |                       8 |
| ` determine` → ` find` / ` solve` | (highlight, pooled) |          15 |          6 |           0.400 |                       9 |

### 3e statistics: all candidates vs confirmed vs decisive

| statistic                      |   all candidates |   confirmed |   decisive |
|:-------------------------------|-----------------:|------------:|-----------:|
| n                              |         1044.000 |     258.000 |    126.000 |
| problems                       |          150.000 |     106.000 |     95.000 |
| mean rel. position t/T         |            0.364 |       0.181 |      0.185 |
| median rel. position           |            0.268 |       0.092 |      0.086 |
| before first `\boxed{`         |            0.987 |       1.000 |      1.000 |
| median m_azr                   |            0.488 |       0.509 |      0.492 |
| median m_base                  |           -0.308 |      -0.372 |     -0.372 |
| median m_acecoder              |           -0.195 |      -0.184 |     -0.173 |
| AceCoder m > 0                 |            0.259 |       0.291 |      0.270 |
| AceCoder argmax = AZR token    |            0.259 |       0.291 |      0.270 |
| AceCoder m > 0 (Δ_ace ≥ 0.375) |            0.247 |       0.287 |      0.268 |
| AceCoder m > 0 (Δ_ace < 0.375) |            0.267 |       0.294 |      0.271 |
| base prefers stop              |            0.004 |       0.000 |      0.000 |
| azr type: format               |            0.206 |       0.260 |      0.325 |
| azr type: number               |            0.029 |       0.016 |      0.024 |
| azr type: operator_math        |            0.144 |       0.136 |      0.119 |
| azr type: punct_space          |            0.057 |       0.039 |      0.040 |
| azr type: word                 |            0.565 |       0.550 |      0.492 |
| base type: format              |            0.183 |       0.221 |      0.230 |
| base type: number              |            0.029 |       0.008 |      0.016 |
| base type: operator_math       |            0.101 |       0.062 |      0.040 |
| base type: punct_space         |            0.091 |       0.105 |      0.127 |
| base type: word                |            0.597 |       0.605 |      0.587 |

Position by benchmark:

| benchmark     | scope     |   n |   mean_rel_pos |   before_box |
|:--------------|:----------|----:|---------------:|-------------:|
| pooled        | confirmed | 258 |          0.181 |        1.000 |
| pooled        | decisive  | 126 |          0.185 |        1.000 |
| gsm8k         | confirmed |  36 |          0.249 |        1.000 |
| gsm8k         | decisive  |  21 |          0.256 |        1.000 |
| math500       | confirmed |  82 |          0.127 |        1.000 |
| math500       | decisive  |  46 |          0.104 |        1.000 |
| minerva_math  | confirmed |  15 |          0.267 |        1.000 |
| minerva_math  | decisive  |   4 |          0.177 |        1.000 |
| olympiadbench | confirmed | 125 |          0.186 |        1.000 |
| olympiadbench | decisive  |  55 |          0.226 |        1.000 |

![relative position](figures/step3f_relative_position.png)

Top token pairs (AZR token, base token), confirmed vs decisive:

| confirmed: AZR token   | confirmed: base token   |   confirmed: count | decisive: AZR token   | decisive: base token   |   decisive: count |
|:-----------------------|:------------------------|-------------------:|:----------------------|:-----------------------|------------------:|
| ` \(`                  | ` $`                    |                 28 | ` \(`                 | ` $`                   |                20 |
| ` determine`           | ` find`                 |                  9 | ` determine`          | ` find`                |                 4 |
| ` determine`           | ` solve`                |                  6 | `).\n\n`              | `).`                   |                 3 |
| ` the`                 | ` this`                 |                  4 | `:`                   | `**:`                  |                 2 |
| `Let`                  | `Step`                  |                  3 | `)`                   | `),`                   |                 2 |
| `:`                    | `**:`                   |                  3 | ` determine`          | ` solve`               |                 2 |
| ` \`                   | ` $(`                   |                  3 | ` the`                | ` this`                |                 2 |
| `).\n\n`               | `).`                    |                  3 | ` the`                | ` that`                |                 2 |
| ` **`                  | ` Determine`            |                  2 | `left`                | `frac`                 |                 1 |
| ` follow`              | ` first`                |                  2 | ` **`                 | ` Determine`           |                 1 |
| ` \`                   | ` `                     |                  2 | `.`                   | `,`                    |                 1 |
| `.\n\n`                | `.\n`                   |                  2 | ` bottle`             | ` juice`               |                 1 |
| `)`                    | `),`                    |                  2 | ` **`                 | ` In`                  |                 1 |
| ` \`                   | ` $\`                   |                  2 | `)`                   | `)\n\n`                |                 1 |
| ` will`                | ` can`                  |                  2 | ` **`                 | ` Add`                 |                 1 |

### Interpretation

- **About half of the confirmed tokens were not decisive.** On 132 of 258, the base fails even after taking AZR's token, so 3d over-counted divergence tokens by roughly 2×. The `decisive` flag is the cleaner target for patching.
- **The decisive set keeps the 3e profile.** Decisive tokens are just as early (mean t/T 0.19 vs 0.18), all before the box, with the same margins and the same AceCoder agreement (27%). Formatting tokens are a larger share of AZR's side (33% vs 26%).
- **` \(` → ` $` is mostly decisive** (20 of 28). These are real reasoning failures, not extraction artifacts: every failing base branch boxes a wrong number (e.g. 18 for gold 8, or "No solution"), and the base branch is shorter than the AZR branch in 85% of them (median ratio 0.73). Starting inline math with `$` seems to put the base on a terser, more error-prone path. ` determine` → ` find`/` solve` is decisive less than half the time.
- **AZR's token is not uniformly helpful.** In 56 reverse cases the AZR branch is wrong where the base branch is right, against 126 decisive ones. Net, AZR's token raises base continuation accuracy from 73.0% to 80.0% on these candidates.
- **Still a single greedy continuation per branch.** Whether one token flips the outcome under sampling is not tested here.

| subset                |   n |   median base-branch tokens |   median AZR-branch tokens |   median ratio base/AZR |   share base branch shorter |   base branch boxes an answer |
|:----------------------|----:|----------------------------:|---------------------------:|------------------------:|----------------------------:|------------------------------:|
| decisive              | 126 |                      421.50 |                     475.50 |                    0.90 |                        0.66 |                          1.00 |
| decisive ` \(` → ` $` |  20 |                      460.00 |                     695.50 |                    0.73 |                        0.85 |                          1.00 |
| both branches correct | 701 |                      285.00 |                     295.00 |                    0.99 |                        0.53 |                          0.96 |
| both branches wrong   | 127 |                      511.00 |                     504.00 |                    0.96 |                        0.63 |                          1.00 |

### Outputs

- `outputs/stage1/divergence_tokens.parquet`: adds `azr_branch_label`, `azr_branch_answer`, `azr_branch_tokens`, `azr_branch_stop_reason` (plus `azr_branch_finish_reason`, `azr_branch_generated`, `azr_branch_text`) and `decisive`.
- Raw AZR-branch continuations: `outputs/stage1/step3_continuations_azr/`.
- Tables: `outputs/stage1/step3/step3f_*.csv`. Figures: `reports/figures/step3f_*.png`.
