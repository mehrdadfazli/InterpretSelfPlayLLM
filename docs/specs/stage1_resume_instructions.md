# Stage 1, Resume Instructions (supersedes parts of `stage1_agent_instructions.md`)

## What changed and why

Steps 0 and 1 ran. AZR reproduced within 2 points on both benchmarks, so the data, template, vLLM settings and grader are correct. Base and AceCoder missed their **absolute** published numbers. That pass criterion was wrong: the AZR paper does not say which prompt it used for baseline models, and we deliberately use one shared prompt (`azr_boxed`) for all models because teacher forcing needs a common prefix.

Measured as **gain over base under the shared prompt**, AceCoder matches the paper on MATH-500 (+7.6 vs. +8.8). **Keep AceCoder in all remaining steps. Do not apply the AceCoder fallback.**

Under `azr_boxed`, the base underperforms partly because of format problems: long outputs, 4.6% truncation, 3.8% no extractable answer. The changes below measure that effect and keep it out of problem selection and divergence tokens.

Everything not mentioned here stays as in `stage1_agent_instructions.md`: models, converted AceCoder checkpoint, environment, global rules, output layout.

## Correction to `reports/stage1_summary.md`

In the Step 1 diagnosis, `andrewzh2/Absolute_Zero_Reasoner-Base-7b` is **not** a base model. It is the AZR model trained from Qwen2.5-7B, so `run.sh` does not show how the Qwen baselines were prompted. Reword that paragraph: the prompt used for the paper's baseline rows is unknown, and per-model prompts are the likely explanation.

## A. New Step 1 pass criterion (no new runs)

Re-evaluate the existing Step 1 results with this rule and record it in the summary:

- **AZR** within 3 points of reported accuracy on both benchmarks → **pass** (already met).
- **Gains over base** under the shared prompt, reported next to the paper's gains, for information only, not as a stop condition:

  | Gain over base | Paper (MATH-500 / OlympiadBench) |
  |---|---|
  | AZR | +18.6 / +16.3 |
  | AceCoder | +8.8 / +5.5 |

- Note that AceCoder's OlympiadBench gain (+0.3) is below the paper's +5.5. Report it as a caveat; it is not a reason to drop AceCoder.

## B. Failure-type labels (apply everywhere)

Give every generation one label:

| Label | Definition |
|---|---|
| `correct` | extracted answer is graded correct |
| `wrong` | an answer was extracted and graded incorrect |
| `no_answer` | generation finished (`finish_reason == "stop"`) but no answer could be extracted |
| `truncated` | `finish_reason == "length"` |

- Apply the labels retroactively to the Step 1 outputs, and add a per-model, per-benchmark table of label shares to the summary.
- Store the label on every Step 2 sample and every Step 3 continuation.

## C. New check: prompt-elicitation run (informational, no stop)

**Goal:** measure how much of the base's low score under `azr_boxed` is due to the prompt.

- **Runs:** all three models on MATH-500 (500 problems) under a second prompt, the Qwen math prompt. Greedy decoding, 16,000 max new tokens, same vLLM settings and grader as Step 1.
- **Prompt:** take the `qwen-boxed` prompt type from the AZR repo's `evaluation/math_eval` code byte-for-byte. If that repo has no such type, use exactly:
  ```
  <|im_start|>system\nPlease reason step by step, and put your final answer within \boxed{}.<|im_end|>\n<|im_start|>user\n{problem}<|im_end|>\n<|im_start|>assistant\n
  ```
  Record which source you used.
- **Output:** `outputs/stage1/prompt_elicitation.csv` and a table in the summary with a 3 × 2 grid (model × prompt), showing accuracy, the four label shares, and mean output tokens.
- **Also report:**
  - the **elicitation share** = (base_qwen − base_azrboxed) / (AZR_azrboxed − base_azrboxed);
  - whether AZR itself drops under the Qwen prompt.
- **Do not change the shared prompt.** `azr_boxed` remains the prompt for Steps 2 and 3.

## D. Changes to Step 2

Steps 2a–2b are unchanged: split, discovery-only sampling, 16 samples per problem, T = 0.6, top-p = 0.95, max 8,192 tokens.

**Labels.** Store the failure label (B) on every sample.

**Truncation flag.** The 8K budget is half of Step 1's. If the base's truncation share is above 10% on any benchmark, flag it in the summary. This is not a stop.

**2c, per problem and model:**
- `phat` (correct / 16), plus counts of `wrong`, `no_answer`, `truncated`;
- the base's **format-failure share**: (`no_answer` + `truncated`) / (number of failed samples), left undefined when the base has no failures.

**2c, two problem pools:**
- **all:** every discovery problem;
- **clean:** excludes problems where the base's format-failure share is above 0.5.

**2c, report for each pool:**
- Δ_base histograms per benchmark;
- the cutoff-count table (c ∈ {0.25, 0.375, 0.5, 0.625, 0.75}, per benchmark and pooled);
- the same histogram and table for Δ_ace.

Also report how many problems the clean filter removes per benchmark.

**STOP.** We will choose both the cutoff **and** the pool.

**2d.** Add `--pool {all,clean}` to `scripts/select_discovery.py`. Everything else is unchanged: `--cutoff`, `--max_n 200`, stratified sampling, seed 0.

## E. Changes to Step 3

**3a–3c are unchanged:** AZR's first correct trace, teacher forcing through all three models, and candidates where m^azr > 0 > m^base.

**3d, continuation filter:**
- Label each base continuation with B's labels. The cap stays at 8,192 total output tokens.
- **Confirmed divergence token** = the continuation ends `wrong`, i.e. it gives an extractable but incorrect answer.
- Continuations that end `truncated` or `no_answer` are **not confirmed**. Keep them in the table with their label.
- The pilot, the 10 A100-hour rule and the 50-candidate cap are unchanged.

**3e, statistics:**
- Report all statistics for **confirmed** tokens. Report **all candidates** as a comparison, as before.
- Add one new statistic: candidates split by continuation outcome (`correct` / `wrong` / `truncated` / `no_answer`), pooled and per benchmark.
- Add a `continuation_label` column to `divergence_tokens.parquet`.

## Order of work

1. Do A and B: summary fixes and labels on the existing Step 1 outputs. No GPU needed.
2. Run C: one MATH-500 greedy run per model.
3. Run Step 2 with D. **STOP** for the cutoff and pool decision.
4. After the decision, run Step 3 with E.

Update `reports/stage1_summary.md` after each of these.
