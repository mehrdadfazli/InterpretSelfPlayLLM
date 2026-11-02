# Stage 1, Step 3: Divergence Tokens (self-contained spec)

This file replaces the Step 3 parts of `stage1_agent_instructions.md`, `stage1_resume_instructions.md` (section E) and `qwen_boxed_switch_instructions.md`. It includes every change made since then.

## Context

We compare three descendants of Qwen2.5-Coder-7B:

- **base:** `Qwen/Qwen2.5-Coder-7B` @0396a761;
- **AceCoder:** the converted bf16 checkpoint at `/scratch/mfazli/models/acecoder-base-rule-bf16/`;
- **AZR:** `andrewzh/Absolute_Zero_Reasoner-Coder-7b` @17dc8867, loaded in bf16.

Steps 0–2 are done under the shared **`qwen-boxed`** prompt with the **vendored Qwen2.5-Math harness grader**. This step finds the tokens in AZR's correct solutions where the base would have gone wrong.

## Inputs

- **Selected problems:** `outputs/stage1/selected_problems.jsonl`, about 152 problems (Δ_base ≥ 0.375, clean pool). Each row has `phat_base`, `phat_acecoder`, `phat_azr`, `delta_base`, `delta_ace`, `benchmark`.
- **Samples:** `outputs/stage1/samples_qwenboxed/<model>/results.jsonl`, with `prompt_token_ids`, `output_token_ids`, `text`, `finish_reason`, `stop_reason`, labels.
- **Do not use** `reverse_problems.jsonl` or any held-out data in this step.

## Fixed settings (same as Steps 1–2)

- **Prompt:** `qwen-boxed`, as a raw string with no chat template. The prompt token IDs are already saved; reuse them.
- **Stopping:** `stop_token_ids=[151645, 151643]` plus the harness stop strings `['</s>', '<|im_end|>', '<|endoftext|>', 'assistant', 'user', '_end', '_start']`. Save `stop_reason`.
- **Grader:** the harness pipeline via `src/stage1/harness.py` (`parse_ground_truth` → `extract_answer` → `strip_string` → math_verify), with the grading-time word cut and the `harness_trimmed` flag. No custom extraction.
- **Failure labels:** `correct` / `wrong` / `no_answer` / `truncated`.
- **Generation:** set all generation parameters explicitly and never read `generation_config.json`. Fix seeds and record versions in `run_meta.json`.

## 3a. Choose traces

- **Which sample:** for each selected problem, take AZR's **correct** sample with the lowest `sample_idx`.
- **Trace:** `prompt_token_ids + output_token_ids`.
- **Trim stop-string tokens.** After a stop-string match, vLLM trims the text, but `output_token_ids` can still contain the tokens that formed the stop string. Check whether `decode(output_token_ids)` equals the saved `text`. If there are extra trailing tokens, remove them so the trace ends at the last token before the stop string. Keep the final `<|endoftext|>` if generation stopped on that token ID.
- **Log:** how many traces needed trimming.

## 3b. Teacher-force all three models

- **Setup:** HF transformers, bf16, batch size 1 (no padding effects).
- **For every output position t (prompt positions are skipped), compute:**
  - the **logit margin** m_t = ℓ_t[y_t] − max_{v≠y_t} ℓ_t[v], where ℓ_t are the next-token logits predicting y_t;
  - the log-prob of y_t;
  - the top-5 token IDs and logits.
- **Memory:** don't materialize full `[seq, 152k]` fp32 logits. Run the final hidden states through `lm_head` in chunks.
- **Save** one file per problem per model in `outputs/stage1/margins/` (npz or parquet).
- **Sanity checks to report:**
  - the fraction of positions with m_t^azr > 0. It should be high, since traces were sampled at T = 0.6;
  - on 3 problems, whether AZR's teacher-forced argmax tokens agree with its trace at most positions.

## 3c. Candidates

- **Definition:** positions where m_t^azr > 0 > m_t^base.
- **Also keep** m_t^acecoder at these positions.

## 3d. Continuation filter

**Procedure.** For each candidate t:

1. Build `prompt + y_<t + base_argmax_token_t`.
2. Let the **base** continue with **greedy** decoding in vLLM: prefix caching on, same stop IDs and stop strings, total output length capped at 8,192 tokens (trace prefix plus continuation).
3. Grade the final answer with the harness. Label it `correct` / `wrong` / `no_answer` / `truncated` and save `stop_reason`.

**Definition of a confirmed divergence token:** the continuation ends `wrong`, meaning an extractable answer that is graded incorrect. Continuations that end `truncated` or `no_answer` are **not confirmed**. Keep them in the table with their label.

**Pilot first.** Run on 20 selected problems (seed 0) and report:

- candidates per problem;
- the outcome split (`correct` / `wrong` / `truncated` / `no_answer`);
- GPU time per problem;
- the projected GPU time for all selected problems.

**Full run:**

- **Projected cost ≤ 10 A100-hours:** run on all selected problems.
- **Otherwise:** cap at 50 randomly sampled candidates per problem (seed 0), run that, and say so in the report.

**Store the results** in `outputs/stage1/divergence_tokens.parquet`, one row per candidate, with these columns:

- `problem_id`, `benchmark`, `t`, `T` (trace output length);
- `y_t` (ID and string) and the base's preferred token (ID and string);
- `m_azr`, `m_base`, `m_acecoder`;
- `continuation_label`, `continuation_answer`, `continuation_tokens`, `stop_reason`;
- `confirmed`;
- `segment`, `token_type_azr`, `token_type_base` (see 3e).

## 3e. Statistics

Report each statistic for **confirmed** tokens and for **all candidates**, pooled and per benchmark.

1. **Counts:** distributions of candidates and confirmed tokens per problem.
2. **Position:**
   - relative position t / T (histogram);
   - `segment`: before the first `\boxed{` / after it (`qwen-boxed` has no think tags).
3. **Token type** of AZR's token y_t and of the base's preferred token, using simple rules on the decoded string:
   - number or digit;
   - operator or math symbol (incl. LaTeX commands like `\frac`, `=`);
   - format token (`\boxed`, `$`, `\[`, newline, chat tokens);
   - end of text;
   - word;
   - punctuation or whitespace.
4. **Most frequent:** the top 30 (AZR token → base-preferred token) pairs, and the top 30 tokens on each side.
5. **Early stopping:** how often the base's preferred token is end-of-text or starts a stop string (the base trying to stop early).
6. **Margins:** distributions of m^azr and m^base at confirmed tokens.
7. **AceCoder:** the fraction of confirmed tokens where m^acecoder > 0 (AceCoder sides with AZR). Also split it by whether the problem has Δ_ace ≥ 0.375.
8. **Continuation outcomes:** candidates split by `continuation_label`, pooled and per benchmark.
9. **Examples:** 10 random confirmed examples showing ±30 tokens of context, AZR's token vs. the base's preferred token, and the final answer of the base's continuation.

## Deliverables

- `outputs/stage1/margins/`, `outputs/stage1/divergence_tokens.parquet`, and `run_meta.json`.
- `reports/stage1_analysis.ipynb`: add the Step 3 plots.
- `reports/stage1_summary.md`: add a `## Step 3: Divergence tokens` section with key numbers, figure links, the pilot cost, whether the cap was applied, and any deviations. Leave the earlier sections as they are.

## Stop points

- **After the pilot:** continue automatically if the projected cost is ≤ 10 A100-hours. Otherwise apply the cap and continue.
- **After the full run and the report:** STOP. Patching is the next stage and needs separate instructions.
