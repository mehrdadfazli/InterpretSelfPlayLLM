# Task: Interactive inspection notebook

Create `notebooks/02_inspect_outputs.ipynb`. It lets me pick a benchmark, a model and a problem, see the exact prompt and the model's output, then edit the prompt and regenerate. Reuse the existing code in `src/` (templates, dataset loading, answer extraction, grader, splits). Do not modify the pipeline code or any outputs.

## Part 1: Browse saved outputs (CPU only, no model loading)

Load the existing results:

- Step 1 greedy runs (`azr_boxed` and `qwen-boxed`, MATH-500 / OlympiadBench);
- Step 2 discovery samples (all four benchmarks, 16 samples per problem).

One function, `show(benchmark, model, run, problem_id=None, sample_idx=0, label=None, seed=None)`:

- **Arguments:**
  - `benchmark` ∈ {math500, olympiadbench, minerva_math, gsm8k};
  - `model` ∈ {base, acecoder, azr};
  - `run` ∈ {step1_azr_boxed, step1_qwen_boxed, step2_samples};
  - `problem_id=None` picks a random problem (reproducible when `seed` is given);
  - `label` filters to {correct, wrong, no_answer, truncated};
  - a convenience filter: problems where AZR is correct and the chosen model is wrong.
- **Display:**
  - the **exact prompt string**, shown with `repr()` so newlines and special tokens are visible, plus its token count;
  - the full output text, `finish_reason`, and output token count;
  - the reference answer, extracted answer, and failure label;
  - **every** `\boxed{}` and `<answer>…</answer>` found in the output, with its character position;
  - **first-answer vs. last-answer extraction** and whether each is correct;
  - flags for text continuing after the first answer, and for common run-on patterns (`Question:`, `Problem:`, `Human:`, `User:`, `<|im_start|>`, `<|endoftext|>`).
- **Comparison:** a helper `compare(benchmark, problem_id, run)` prints all three models' outputs for the same problem, one after another.

## Part 2: GSM8K hypothesis check (CPU only)

One cell, over the Step 2 samples, per model × benchmark. Show it as a table.

- mean output tokens;
- fraction of outputs with more than one boxed/answer block;
- fraction with text after the first answer;
- fraction matching any run-on pattern;
- accuracy with **last-answer** extraction (current) vs. **first-answer** extraction.

## Part 3: Live generation with an editable prompt (needs a GPU node)

- `load(model)` loads one model at a time with vLLM, in bf16. It frees the previous model first (delete it, `gc.collect()`, `torch.cuda.empty_cache()`). If vLLM can't release GPU memory cleanly in the notebook, use HF transformers instead.
- `generate(model, benchmark, problem_id, template, ...)` takes:
  - `template`: `"azr_boxed"`, `"qwen-boxed"`, or any custom string containing `{problem}`;
  - optional settings: `temperature=0`, `top_p=1.0`, `max_tokens=4096`, `stop=None` (a list of stop strings), `n=1`, `seed=0`.

  It shows the same display as Part 1, using the same extraction and grading functions.
- `generate_batch(...)` runs the same call on N random problems (seeded) and prints a small accuracy and failure-label summary. This is for quick prompt A/B tests, e.g. 50 GSM8K problems.
- Generation settings are always set explicitly; never read them from the checkpoint's `generation_config.json`.

## Notes

- Put the paths, model IDs and revisions in one config cell at the top. Reuse the paths from earlier steps, including the converted AceCoder folder.
- Add a markdown cell at the top explaining how to launch it on Hopper: a CPU session for Parts 1–2, an A100 session for Part 3.
- Run Parts 1–2 once top to bottom and save the notebook with outputs, so I can see the GSM8K table right away.
