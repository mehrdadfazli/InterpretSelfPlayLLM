# Stage 1, Step 3: Divergence tokens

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
