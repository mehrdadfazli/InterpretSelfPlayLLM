# AZR vs. Qwen2.5-Coder-7B on MATH-500: Initial Format Study

## Objective

We built a small, reproducible sandbox to compare **Absolute Zero Reasoner Coder 7B (AZR-Coder-7B)** with its base model, **Qwen2.5-Coder-7B**, on a subset of the MATH-500 benchmark. The immediate goal was not to produce a definitive benchmark score, but to determine how strongly each model depends on the prompt format used during AZR training.

## Model checkpoints

The baseline was **`Qwen/Qwen2.5-Coder-7B`**, revision `0396a761`. This is the 7B *base* coder model, not the instruction-tuned `Qwen2.5-Coder-7B-Instruct` variant. That distinction matters: the experiment is intended to compare AZR against the checkpoint from which it was derived, rather than against a separately instruction-tuned model with different post-training. The base checkpoint is stored in bf16 and occupies about 15.2 GB.

The comparison model was **`andrewzh/Absolute_Zero_Reasoner-Coder-7b`**, revision `17dc8867`. We verified that this is the official Coder-7B checkpoint linked by the `LeapLabTHU/Absolute-Zero-Reasoner` repository. AZR begins from Qwen2.5-Coder-7B and is post-trained with the paper's Absolute Zero paradigm: the model participates in a self-play loop that proposes reasoning tasks and learns to solve them using verifiable rewards, without relying on a conventional curated task dataset. The published checkpoint is stored in fp32, occupying about 30.5 GB, but we cast it to bf16 at load time for inference.

This pairing gives a controlled comparison. Both checkpoints use `Qwen2ForCausalLM` with 28 transformer layers, a hidden size of 3,584, 28 attention heads, 4 key-value heads, and a 32,768-token configured context window. Both have approximately 7.6 billion parameters. We also verified directly that their tokenizer vocabularies are identical. Consequently, architecture, parameter count, and tokenization are held fixed; the primary model-level difference is AZR's reinforcement-learning post-training.

The tokenizer detail is particularly important for this study. The AZR checkpoint does not introduce a separate dialogue vocabulary or new reasoning tokens: `<think>` and `<answer>` are represented using the existing Qwen tokenizer. AZR's tokenizer configuration uses a pass-through chat template that simply concatenates message contents. We therefore supplied raw prompts rather than applying Qwen's instruction-chat wrapper. We also copied the AZR training prompt directly from the repository rather than reconstructing or paraphrasing it.

## Environment and reproducibility

The experiment runs on the GMU Hopper Slurm cluster. Both models fit concurrently in bf16 on one A100-80GB. The persistent Python 3.11 environment lives at `/projects/zzhu20/Mehrdad/miniforge/envs/azr`; model weights, datasets, and package caches live under `/scratch/mfazli` to avoid the home-directory quota. If scratch is purged, `scripts/download.py` restores the artifacts.

`env.sh` activates the environment and sets the cache paths. The experiment is in `notebooks/01_format_check.ipynb`, with batch execution provided by `scripts/run_notebook.slurm` and per-example results written to `outputs/format_check.jsonl`. The notebook ran top to bottom without errors and produced all 160 expected records: 2 models × 4 formats × 20 problems.

## Experimental design

We loaded `HuggingFaceH4/MATH-500` and restricted the candidate pool to problems whose reference answer is a signed integer of at most three digits. From the 291 qualifying problems, we selected a deterministic sample of 20 using seed 0. The notebook exposes `N_PROBLEMS`, `SEED`, and `PROBLEM_IDS`, making the subset easy to enlarge or replace.

Both models use the same Qwen tokenizer; we explicitly verified that the AZR and base-model vocabularies are identical. Generation used plain Hugging Face Transformers with bf16 weights and greedy decoding. Prompts were passed as raw strings without chat wrapping because AZR training uses a pass-through tokenizer chat template.

Four prompt formats were tested:

1. **Direct:** the problem followed by `Answer:`, with at most 32 new tokens.
2. **Direct plus instruction:** the problem followed by “Respond with only the final answer” and `Answer:`, also limited to 32 tokens.
3. **AZR training template:** the exact prompt from AZR’s data-construction code, ending with `Assistant: <think>`, with at most 4096 new tokens.
4. **AZR boxed evaluation template:** the `azr_boxed` template used by the repository’s Coder-7B MATH evaluation, with at most 4096 new tokens.

For each model, format, and problem, we recorded the full prompt, raw output, generated-token count, whether reasoning appeared before the answer, extracted answer, extraction method, and correctness.

Answer extraction first checks an `<answer>...</answer>` block, then `\boxed{...}`, and finally the first number in the output. When an answer block contains a complete expression such as `-6 + 0 - 35 = -41`, normalization uses the last number in that block. Correctness is then determined by numeric comparison with the integer reference answer.

## Initial results

The direct formats performed poorly for both models. With the plain direct prompt, Qwen achieved 10% accuracy and AZR achieved 5%. Adding the instruction to return only the final answer left both models at 10%. Mean outputs were short—roughly 12 to 28 tokens—and almost never contained detectable reasoning.

Performance improved sharply when the AZR-style reasoning structure was supplied:

- With the exact AZR training template, Qwen reached **50%**, while AZR reached **80%**.
- With AZR’s boxed MATH evaluation template, Qwen reached **60%**, while AZR reached **85%**.

The structured prompts caused both models to reason consistently: the detected reasoning rate was 100% for formats 3 and 4. AZR also generated substantially longer solutions. Under the training template, its mean output was about 668 tokens, compared with 280 for Qwen. Under the boxed evaluation template, AZR averaged 638 tokens and Qwen averaged 395.

These results suggest two main conclusions. First, prompt format is a major experimental variable for AZR: evaluating it with a short direct-answer prompt substantially understates its mathematical behavior. Second, the base model also benefits from the AZR template, but AZR gains more, indicating that reinforcement learning changed more than output formatting alone. On this sample, AZR was approximately 25–30 percentage points more accurate than Qwen under the two reasoning-oriented formats.

## Limitations and next steps

This is a format check, not a statistically reliable MATH-500 evaluation. With only 20 problems, each example changes accuracy by five percentage points. The sample is restricted to short integer answers, so it does not represent the full benchmark’s fractions, expressions, sets, or proof-like answers. The simple extractor is appropriate for this subset but is not a general mathematical equivalence checker.

The notebook currently batches all 20 prompts for speed using left padding. This reduced the complete run to roughly four minutes on one A100. Although greedy decoding is deterministic for a fixed tensor input, batched and single-example generation can occasionally differ because of numerical effects. Setting `BATCH_SIZE=1` provides a stricter per-prompt comparison.

The natural next step is to run all 500 MATH-500 problems with a standard symbolic answer-normalization or benchmark grading routine, retaining formats 3 and 4 as the primary conditions. Additional useful ablations would isolate the effects of the `<think>` prefix, the `<answer>` requirement, and the boxed-answer instruction. Finally, comparing accuracy against reasoning length would help determine whether AZR’s longer traces contribute useful computation or mainly add verbosity.
