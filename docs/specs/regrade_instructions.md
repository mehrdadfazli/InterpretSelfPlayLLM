# Task: Fix answer extraction and re-grade all saved outputs (CPU only)

## Why

Manual inspection found correct answers being graded wrong. When a model writes a sentence inside `<answer>…</answer>` without `\boxed{}`, the current extractor takes the whole sentence and math_verify fails. Example: gsm8k/260, where AceCoder answered "Carla will need 11 cups…" (gold 11) and was graded wrong. AZR almost always boxes inside its answer tags, so this mostly penalizes base and AceCoder, likely most on GSM8K.

**No new generation.** Re-grade the saved outputs only:
- Step 1 greedy (both prompts);
- the prompt-elicitation run;
- Step 2 discovery samples.

Keep the old grades; write new ones alongside them.

## 1. New extractor: `src/extract_v2.py`

For every output, try these in order and record which rule fired (`extract_rule`):

1. **`boxed`:** the content of the **last** `\boxed{...}` anywhere in the output. Use a brace-balanced parser, not a regex, so nested braces like `\boxed{\frac{\pi}{2}}` are handled.
2. **`answer_math`:** the content of the last `<answer>…</answer>` block, stripped of `$`, `\[ \]` and `\( \)`. Use it only if math_verify parses it to a valid expression **and** it contains no run of 3+ consecutive letters outside LaTeX commands (so sentences are rejected).
3. **`answer_number`:** the **last number** inside the last `<answer>` block. Allow a sign, commas as thousands separators, decimals, and simple fractions `a/b`. Strip `$` and `%`.
4. **`tail_number`:** the last number in the whole output. Use only if there is no `<answer>` block and no `\boxed{}`.
5. Otherwise `none` → label `no_answer`, as before.

Grading stays math_verify against gold. For GSM8K, also accept numeric equality after removing commas.

**Do not change** the `truncated` label: anything with `finish_reason == "length"` stays `truncated`, whatever the extractor finds.

## 2. Validation (before using the new grades)

- **Unit tests** (`tests/test_extract_v2.py`) covering at least:
  - the gsm8k/260 sentence;
  - `$(3, \frac{\pi}{2})$`;
  - `\[\boxed{(3, \frac{\pi}{2})}\]`;
  - `1,234`, `-7`, `3/4`, `$18.50`;
  - an answer block holding an equation like `-6 + 0 - 35 = -41` (expect −41);
  - a sentence with no number (expect `no_answer`).
- **Flip table:** per model × benchmark × run, count old→new label changes (wrong→correct, correct→wrong, no_answer→correct, etc.) and the share of outputs graded by each `extract_rule`.
- **Manual audit:** write `reports/regrade_audit.md` with **40 random flips** (stratified: at least 10 per model, at least 10 GSM8K, and **all** correct→wrong flips if there are fewer than 20). For each, show:
  - the problem id;
  - the gold answer;
  - the `<answer>` block (or the last 300 characters of the output);
  - the old and new extraction, and the rule that fired.

  I will review this file.

## 3. Recompute with the new grades

Regenerate these, as `_v2` files next to the originals:

- **Step 1 table:** accuracy, gains over base vs. paper gains, failure-label shares.
- **Prompt-elicitation table:** 3 models × 2 prompts, with the elicitation share recomputed.
- **Step 2:** p̂ per benchmark × model, Δ_base and Δ_ace histograms, cutoff-count tables (all and clean pools, per benchmark and pooled), clean-filter counts.
- **Notebook:** the GSM8K hypothesis table from `notebooks/02_inspect_outputs.ipynb`, using the v2 extractor. Also make v2 selectable in that notebook's `show()` and `generate()`.

## 4. Prompt-start statistic (no generation)

In Step 1 and Step 2 outputs, count per model × benchmark how often the output starts with `Assistant:` (after leading whitespace). Add it to the summary. It tells us how often the base and AceCoder restart the turn instead of entering `<think>` directly.

## 5. Report

Add a "Re-grade (v2 extractor)" section to `reports/stage1_summary.md` with:

- the flip table;
- old vs. new accuracy for every model × benchmark × run;
- the new cutoff tables;
- the prompt-start statistic;
- any extraction cases the rules still get wrong (from the audit).

**STOP** after the report. Do not run `select_discovery.py`. We will choose the prompt, the cutoff and the pool after reviewing the audit.
