# Task: Switch the shared prompt to `qwen-boxed` and use the standard Qwen harness grader

## Decision

All remaining Stage 1 work uses **one prompt for all three models (base, AceCoder, AZR): `qwen-boxed`**. Grading uses the **Qwen2.5-Math evaluation harness exactly as vendored in the AZR repo** (`evaluation/math_eval`), with no custom extraction rules.

Why: under `qwen-boxed`, base (54.0) and AceCoder (61.4) reproduce the AZR paper's MATH-500 numbers. AZR loses only about 3 points (71.2), so its gap over the base (17.2) matches the paper's 18.6. Under `azr_boxed`, base and AceCoder write sentences in `<answer>`, which the grader can't read. That inflated the gap and broke GSM8K.

**Cancel the v2 extractor plan.** Don't implement any more of it. Leave existing v2 code in place but unused, and don't delete anything. Keep all existing `azr_boxed` outputs untouched; new results go in new directories.

## 1. Prompt and generation settings

- **Prompt:** take `PROMPT_TEMPLATES["qwen-boxed"]` from the AZR repo byte-for-byte, the same one used in the prompt-elicitation run. Apply it as a raw string with no tokenizer chat template.
- **Tokenization:** check that `<|im_start|>` and `<|im_end|>` each encode to a **single special-token ID**, identical across all three tokenizers. Record the IDs.
- **Stop tokens:** set `stop_token_ids` explicitly to both `<|endoftext|>` and `<|im_end|>` for every model. The base's configured EOS is `<|endoftext|>`, so without this it may keep writing after `<|im_end|>`.
  - Check how the earlier elicitation run handled stopping. If it differed, say so in the report.
- **Decoding:** greedy runs and the sampling settings are unchanged from earlier steps.
  - Set all sampling parameters explicitly; never take them from `generation_config.json`.
  - Save generated token IDs.

## 2. Grader

- **Use the harness's own pipeline:** `parse_ground_truth`, then `extract_answer(pred, data_name)`, then `math_equal`. Pass the correct `data_name` per benchmark (gsm8k, math, minerva_math, olympiadbench).
- **Nothing extra:** no math_verify layer and no custom rules, unless the harness itself calls them.
- **If earlier grading added math_verify on top of the harness:** re-grade the existing `qwen-boxed` MATH-500 elicitation run with the pure harness and report both numbers.
- **Failure labels:** keep `correct` / `wrong` / `no_answer` / `truncated` as before.

## 3. Reproduction check (greedy, max 16,000 new tokens)

- **Runs:**
  - re-grade the existing `qwen-boxed` MATH-500 run (all 3 models) with the grader above;
  - run **OlympiadBench (675) under `qwen-boxed`** for all 3 models.
- **Pass criterion:** base and AceCoder within 3 points of the paper on both benchmarks.

  | Model | MATH-500 (paper) | OlympiadBench (paper) |
  |---|---|---|
  | Base | 54.0 | 21.9 |
  | AceCoder | 62.8 | 27.4 |

- **AZR:** report its score for information. It is expected to be a few points below its native-prompt numbers (72.6 / 38.2).
- **STOP** if base or AceCoder fails the criterion. Report the likely cause.

## 4. GSM8K gate (greedy, max 16,000 new tokens)

- **Runs:** the 659 discovery-split GSM8K problems, all 3 models, `qwen-boxed`.
- **Report:** accuracy, failure-label shares, and mean output tokens per model.
- **Gate:**
  - **base ≥ 70%:** proceed to Step 5;
  - **base below 60%:** STOP. Report with 10 random base failures (prompt `repr`, full output, extracted answer, gold);
  - **60–70%:** proceed, but flag it in the report with 10 examples.

## 5. Resample Step 2 under `qwen-boxed`

- **Problems:** the same discovery split (`outputs/stage1/splits/discovery.jsonl`, 1,383 problems).
- **Sampling:** 16 samples per problem per model, `temperature=0.6`, `top_p=0.95`, `top_k=-1`, `max_tokens=8192`, fixed seed. Stop tokens as in Step 1.
- **Output:** write to `outputs/stage1/samples_qwenboxed/<model>/`. Same per-sample fields as before, including token IDs and failure labels.
- **Pilot first:** 20 problems to check throughput, then launch the full runs (one Slurm job per model, resumable).
- **Analysis**, the same outputs as the earlier Step 2, with the suffix `_qwenboxed`:
  - p̂ per benchmark × model;
  - Δ_base and Δ_ace histograms per benchmark, and a scatter of p̂_base vs. p̂_azr;
  - cutoff-count tables for c ∈ {0.25, 0.375, 0.5, 0.625, 0.75}, for the all and clean pools, per benchmark and pooled;
  - clean-filter counts;
  - truncation, no-answer rates, and mean length per model × benchmark;
  - flag any benchmark where base truncation exceeds 10%.
- **Comparison:** add a table of `azr_boxed` vs. `qwen-boxed` p̂ per benchmark × model.

**STOP.** We will choose the cutoff and the pool. Do not run `select_discovery.py` yet. When it runs later, add `--samples_dir` so it reads the `qwen-boxed` samples.

## 6. Notebook and Step 3

- **Notebook:** in `notebooks/02_inspect_outputs.ipynb`, add the `qwen-boxed` runs as selectable `run` options and add the harness grader. Make `qwen-boxed` + harness the default for `generate()`.
- **Step 3** (later, after the cutoff decision) is unchanged, except:
  - AZR's traces come from the `qwen-boxed` samples;
  - teacher forcing uses the exact saved `prompt_token_ids + output_token_ids`, chat special tokens included.

## Report

Add a section `## Switch to qwen-boxed + harness grader` to `reports/stage1_summary.md`. It holds:

- the tokenization and stop-token check;
- the reproduction table (paper vs. ours);
- the GSM8K gate result;
- the Step 5 tables and figure links;
- the `azr_boxed` vs. `qwen-boxed` comparison.

Leave the earlier sections as they are.
