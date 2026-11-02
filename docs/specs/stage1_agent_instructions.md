# Stage 1 Instructions: Discovery-Problem Selection and Divergence Tokens

## Context

We study why AZR-Coder-7B (self-play RL on code) improves on math much more than AceCoder (RL on curated code tasks). Both start from Qwen2.5-Coder-7B. This stage is **behavioral and teacher-forced only**: no activation patching yet.

Goals of this stage:
1. Confirm our evaluation setup reproduces published numbers (two benchmarks).
2. Estimate per-problem success probability p̂ for three models and select "discovery" problems where AZR reliably beats the base.
3. Teacher-force correct AZR traces through all three models, find **divergence tokens**, and report basic statistics.

## Existing setup (reuse it, don't rebuild)

- Cluster: GMU Hopper (Slurm), A100-80GB.
- Env: `/projects/zzhu20/Mehrdad/miniforge/envs/azr` (Python 3.11), activated by `env.sh`. Caches and weights live under `/scratch/mfazli`, and `scripts/download.py` restores them.
- Prior work: `notebooks/01_format_check.ipynb`, `scripts/run_notebook.slurm`, `outputs/format_check.jsonl`. Leave these unchanged.
- Prompting: **raw strings, no chat wrapper** (AZR's tokenizer uses a pass-through chat template). Use the **`azr_boxed`** template from the AZR repo's Coder-7B MATH evaluation for **all** models in this stage.

## Models

| Name | HF id | Revision | Notes |
|---|---|---|---|
| base | `Qwen/Qwen2.5-Coder-7B` | `0396a761` | base, not Instruct |
| azr | `andrewzh/Absolute_Zero_Reasoner-Coder-7b` | `17dc8867` | stored fp32, load as bf16 |
| acecoder | `mradermacher/AceCoder-Qwen2.5-Coder-7B-Base-Rule-GGUF`, file `AceCoder-Qwen2.5-Coder-7B-Base-Rule.f16.gguf` | pin the current revision and record it | the original `TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Base-Rule` is no longer public; this is a third-party f16 GGUF export of it (see below) |

All three run in bf16.

### Recovering the AceCoder checkpoint (do this first, as part of Step 0)

The original TIGER-Lab repo returns 404. We use a third-party **f16 GGUF** export of it and convert it back to a normal HF checkpoint. The script is `scripts/convert_acecoder_gguf.py`, run once on a GPU or large-memory CPU node.

1. **Download only the f16 file:**
   ```bash
   huggingface-cli download mradermacher/AceCoder-Qwen2.5-Coder-7B-Base-Rule-GGUF \
     AceCoder-Qwen2.5-Coder-7B-Base-Rule.f16.gguf --local-dir /scratch/mfazli/gguf/acecoder
   ```
   Never use the quantized files (Q2–Q8, IQ4): their weights are lossy. Record the repo commit hash and the file's SHA256.
2. **Convert to bf16 safetensors.** Requires the `gguf` package (`pip install gguf`) and a recent transformers.
   ```python
   model = AutoModelForCausalLM.from_pretrained(
       "/scratch/mfazli/gguf/acecoder",
       gguf_file="AceCoder-Qwen2.5-Coder-7B-Base-Rule.f16.gguf",
       torch_dtype=torch.bfloat16)
   model.save_pretrained("/scratch/mfazli/models/acecoder-base-rule-bf16", safe_serialization=True)
   ```
   Then copy the **base model's** tokenizer files (`tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`) into that folder. Don't use the tokenizer transformers rebuilds from the GGUF. Do the same with the base's `generation_config.json`, which vLLM will ignore anyway.
3. **Structural checks.** All must pass.
   - The config matches base: `Qwen2ForCausalLM`, 28 layers, hidden 3584, 28 query / 4 KV heads, intermediate size, rope theta, vocab size, tied/untied embeddings.
   - Every tensor name and shape in the converted state dict matches the base's state dict exactly, with no missing or extra keys.
   - The token list embedded in the GGUF metadata is identical to the base tokenizer's vocab.
4. **Weight sanity**, using Step 0's diff script. Relative change vs. base should be **small but nonzero** everywhere (AceCoder trained ~80 steps at lr 5e-7), and well below AZR's. Exactly zero means the base was exported by mistake. Very large or concentrated in Q/K means a conversion error, for example Q/K rows left in llama.cpp's permuted layout.
5. **Functional check.**
   - Run 5 short prompts (code and math) with greedy decoding, 128 tokens, for base and converted AceCoder. Outputs must be fluent and mostly similar to the base's.
   - Also teacher-force 3 base-generated texts through both models. Mean per-token NLL should be close; a large gap points to a broken conversion.
6. **Behavioral check.** This is Step 1: AceCoder greedy should land within 3 points of 62.8 (MATH-500) and 27.4 (OlympiadBench).

**Fallback: drop AceCoder for this stage.** If any check in 3–5 fails, or AceCoder misses its Step 1 targets by more than 3 points while base and AZR reproduce fine:
- don't debug further;
- remove AceCoder from all later steps;
- continue with **base and AZR only** (Step 2 sampling, p̂ and Δ_base, Step 3 margins);
- skip every AceCoder-specific item (Δ_ace, m^acecoder, the AceCoder-agreement statistic);
- state clearly in `reports/stage1_summary.md` which check failed and the evidence.

## Global rules

- **Fixed seeds everywhere.** Record model revisions, vLLM/transformers/torch versions, GPU type, and all generation parameters in a `run_meta.json` next to each output.
- **Use vLLM for all generation.** Set sampling parameters **explicitly** and stop vLLM from reading each checkpoint's `generation_config.json` (e.g., `generation_config="vllm"`), so the three models get identical settings. No repetition penalty.
- **Save generated token IDs** (not just text) for every sample. Step 3 must teacher-force the exact IDs, never re-tokenized text.
- **Grading:** reuse the AZR repo's own answer extraction and math-equivalence checker from its evaluation code. Do not write a new grader. The integer-only extractor from the format check is not sufficient here. Unit-test the grader on a handful of known answers per benchmark (fractions, expressions, units for Minerva).
- **Do not generate on, look at, or compute statistics on the held-out split** in this stage.
- **Make long jobs resumable:** write results incrementally (JSONL, one record per sample) and skip already-finished items on restart. Use one Slurm job per model.
- **Code layout:** reusable code in `src/`, runnable entry points in `scripts/`, Slurm files in `slurm/`, outputs in `outputs/stage1/`, and the analysis notebook plus summary in `reports/`.
- **Stop points:** at each "STOP" below, write the report and wait for review before continuing.

---

## Step 0: Light weight-difference audit

- One script: for azr and acecoder vs. base, compute relative change ‖W_M − W_base‖_F / ‖W_base‖_F for every parameter tensor. Load tensors one at a time from safetensors on CPU; don't load full models.
- Also compute per-head values: the `o_proj` input slice for head h is columns `[h*128:(h+1)*128]`, and the `q_proj` output slice is the matching rows.
- Outputs:
  - `outputs/stage1/weight_diff.csv`
  - a heatmap (layers × 28 heads, plus an MLP column) for each model
  - one line each for embeddings, `lm_head`, and norms

## Step 1: Reproduce published numbers

- **Benchmarks:** MATH-500 and OlympiadBench (675-problem English text-only math set). Use the dataset files the AZR evaluation code uses, so the problem sets match.
- **Decoding:** greedy, `azr_boxed` template, max 16,000 new tokens, all three models.
- **Expected (AZR paper Table 1):**

  | | MATH-500 | OlympiadBench |
  |---|---|---|
  | base | 54.0 | 21.9 |
  | acecoder | 62.8 | 27.4 |
  | azr | 72.6 | 38.2 |

- **Output:** a table of our numbers vs. reported ones, plus truncation rate and extraction-failure rate per model.
- **STOP if base or AZR is off by more than 3 points.** Report the likely cause (template, extraction, max length, dataset version) instead of tuning on the fly. If only AceCoder is off, apply the AceCoder fallback above and continue.

## Step 2: Split, sample, and estimate p̂

**2a. Build the problem pool and split it before any sampling.**
- Pool of 2,766 problems:

  | Benchmark | Problems | Source |
  |---|---|---|
  | MATH-500 | 500 | |
  | Minerva Math | 272 | AZR eval data |
  | OlympiadBench EN text-only | 675 | AZR eval data |
  | GSM8K test | 1,319 | `openai/gsm8k` |

  Verify the counts.
- Give each problem a stable `problem_id` (`<benchmark>/<index>`).
- Split 50/50, stratified by benchmark, seed 0:

  | Split | MATH-500 | Minerva | OlympiadBench | GSM8K | Total |
  |---|---|---|---|---|---|
  | held-out | 250 | 136 | 337 | 660 | 1,383 |
  | discovery | 250 | 136 | 338 | 659 | 1,383 |

- Save `outputs/stage1/splits/{discovery,heldout}.jsonl` and commit them before generating anything.

**2b. Sample the discovery split only.**
- 3 models × 1,383 problems × **16 samples**.
- Sampling settings: `temperature=0.6`, `top_p=0.95`, `top_k=-1`, `max_tokens=8192`, fixed seed.
- Per sample, save:
  - `problem_id`, `model`, `sample_idx`
  - `prompt_token_ids` (once per problem is fine)
  - `output_token_ids`, `text`
  - `finish_reason`, `num_output_tokens`
  - `extracted_answer`, `correct`
- First run a pilot on 20 problems to measure throughput, then launch the full jobs.

**2c. Analyze.**
- p̂ per problem per model.
- Δ_base = p̂_azr − p̂_base, and Δ_ace = p̂_azr − p̂_acecoder.
- Report:
  - mean accuracy per model per benchmark (discovery split, sampled)
  - histogram of Δ_base per benchmark, plus a scatter of p̂_base vs. p̂_azr
  - a table of how many problems have Δ_base ≥ c for c ∈ {0.25, 0.375, 0.5, 0.625, 0.75}, per benchmark and pooled
  - the same histogram and table for Δ_ace
  - mean output length, truncation rate (`finish_reason == "length"`), and extraction-failure rate per model per benchmark

**STOP.** We will choose the cutoff c from these distributions.

**2d. Selection script** (run after the cutoff is given). `scripts/select_discovery.py --cutoff c --max_n 200`:
- Eligible = Δ_base ≥ c.
- If more than 200 problems are eligible, sample 200 stratified by benchmark (proportional), seed 0.
- Save `outputs/stage1/selected_problems.jsonl`.

## Step 3: Divergence tokens

**3a. Choose traces.** For each selected problem, take AZR's correct sample with the lowest `sample_idx`. The trace is `prompt_token_ids + output_token_ids` (exact IDs, including the final EOS if present).

**3b. Teacher-force all three models** (HF transformers, bf16, batch size 1 to avoid padding effects).
- For every output position t, compute:
  - margin m_t = ℓ_t[y_t] − max_{v≠y_t} ℓ_t[v], where ℓ_t are the logits for predicting token y_t
  - log-prob of y_t
  - top-5 token IDs and logits
- Don't materialize full `[seq, 152k]` fp32 logits. Run the final hidden states through `lm_head` in chunks.
- Save per problem per model (npz or parquet) in `outputs/stage1/margins/`.
- **Sanity check:** report the fraction of positions with m_t^azr > 0 (it should be high, since the traces were sampled at T = 0.6).

**3c. Candidates.** Positions with m_t^azr > 0 > m_t^base. Also keep m_t^acecoder at these positions.

**3d. Continuation filter: pilot first.**
- On 20 selected problems (seed 0):
  1. For each candidate t, build `prompt + y_<t + base_argmax_token_t`.
  2. Let the **base** continue with greedy decoding in vLLM (prefix caching on), total output length capped at 8,192 tokens.
  3. Grade the final answer.
- A candidate is a **confirmed divergence token** if that continuation ends incorrectly.
- Record per candidate: the continuation's correctness, its token count, and wall time.
- Report:
  - candidates per problem
  - fraction confirmed
  - GPU time per problem
  - projected GPU time for all selected problems
- **If the projection is ≤ 10 A100-hours**, run on all selected problems. **Otherwise** cap at 50 randomly sampled candidates per problem (seed 0), run that, and say so in the report.

**3e. Basic statistics.** Report each statistic for confirmed divergence tokens and for all candidates, pooled and per benchmark.
1. **Counts:** candidates and confirmed tokens per problem (distribution).
2. **Position:**
   - relative position t / T (histogram)
   - segment: inside `<think>…</think>`, inside `<answer>…</answer>`, or elsewhere, located from the decoded trace
3. **Token type** of AZR's token y_t and of the base's preferred token, using simple rules on the decoded string:
   - digit/number
   - operator or math symbol (incl. LaTeX commands like `\frac`, `=`)
   - format/template (`<think>`, `</think>`, `<answer>`, `\boxed`, tag fragments)
   - EOS
   - word
   - whitespace/newline/punctuation
4. **Most frequent:** the top 30 (AZR token → base-preferred token) pairs, and the top 30 tokens on each side.
5. **Early stopping:** how often the base's preferred token is EOS or begins `</think>` / `<answer>` (the base trying to stop early).
6. **Margins:** distributions of m^azr and m^base at confirmed tokens.
7. **AceCoder:** the fraction of confirmed tokens where m^acecoder > 0, i.e. AceCoder sides with AZR.
8. **Examples:** 10 random confirmed examples showing ±30 tokens of context, AZR's token vs. the base's preferred token, and the final answer of the base's continuation.

## Deliverables

- `outputs/stage1/`
  - `weight_diff.csv`
  - `repro_table.csv`
  - `splits/`
  - sampling JSONL per model
  - `phat.csv` (one row per problem, all models)
  - `selected_problems.jsonl`
  - `margins/`
  - `divergence_tokens.parquet`: one row per candidate, with confirmed flag, margins for all three models, position, segment, token types
- `reports/stage1_analysis.ipynb`: all plots.
- `reports/stage1_summary.md`: one page of key numbers and figure links, plus any deviations from these instructions and why.
