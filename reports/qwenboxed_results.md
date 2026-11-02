# Stage 1 results: qwen-boxed prompt + standard Qwen harness grader

All three models (Qwen2.5-Coder-7B **base**, **AceCoder** RL, **AZR** self-play) are run with one prompt, `qwen-boxed`, and graded with the Qwen2.5-Math evaluation harness exactly as vendored in the AZR repo (`evaluation/math_eval`). No custom extraction rules are used. Earlier `azr_boxed` outputs are untouched; all results below are new.

## Bottom line

1. **Setup reproduces the paper.** Base and AceCoder are within 1.2 points of the published numbers on MATH-500 and OlympiadBench.
2. **GSM8K gate passes.** Base scores 83.2% greedy on the 659 discovery GSM8K problems, which is above 70%, so we proceed.
3. **AZR is ahead on every benchmark under sampling.** On the discovery split (1,383 problems × 16 samples), AZR beats base by +7.6 to +17.2 points and AceCoder by +2.2 to +10.0 points, depending on the benchmark.
4. **Candidate pool sizes.** Pooled over benchmarks, 301 problems have Δ(AZR − base) ≥ 0.25 and 86 have Δ ≥ 0.5. Against AceCoder there are fewer: 170 and 21.
5. **One flag:** base truncates 14.2% of its Minerva samples at the 8k token limit, over the 10% threshold.
6. **Waiting on you.** The cutoff and pool (all vs. clean) are still to be chosen; `select_discovery.py` has not been run.

## Setup

- **Prompt.** `PROMPT_TEMPLATES["qwen-boxed"]`, byte-for-byte, fed as a raw string with no chat template:
  ```text
  <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{input}\nPlease reason step by step, and put your final answer within \boxed{}.<|im_end|>\n<|im_start|>assistant\n
  ```
- **Tokenization.** `<|im_start|>`, `<|im_end|>` and `<|endoftext|>` are single tokens with identical IDs in all three tokenizers: 151644, 151645 and 151643. This is asserted at load time in every run.
- **Stopping.** All three checkpoints configure EOS as `<|endoftext|>` only, so every run sets these explicitly:
  - `stop_token_ids = [151645, 151643]`;
  - the harness's own stop strings `['</s>', '<|im_end|>', '<|endoftext|>', 'assistant', 'user', '_end', '_start']`.

  The stop strings are needed because base never emits `<|im_end|>`. After answering, it writes the next turn as plain text ("user\n…") until the token limit. In a pilot with stop IDs only, this was 24 of 320 base samples. Nearly every string stop lands right after a boxed answer.
- **Earlier elicitation run.** It set no `stop_token_ids`. That made no difference, because none of its 1,500 outputs emitted `<|im_end|>`.
- **Grader.** `parse_ground_truth` → `extract_answer` → `strip_string` → `new_math_equal_process` (math_verify), with a 3 s timeout. `data_name` is the benchmark name: `math500`, `olympiadbench`, `minerva_math` or `gsm8k`.
- **Decoding.** All sampling parameters are set explicitly, never read from `generation_config`. Prompt and output token IDs are saved for every row.

## Reproduction check (greedy, max 16k tokens)

Pass criterion: base and AceCoder within 3 points of the paper. AZR's paper numbers use its native prompt, so they are for information only.

| model | benchmark | paper | ours (harness) | diff | result |
|---|---|---:|---:|---:|---|
| base | MATH-500 | 54.0 | 54.6 | +0.6 | PASS |
| base | OlympiadBench | 21.9 | 21.6 | −0.3 | PASS |
| AceCoder | MATH-500 | 62.8 | 61.8 | −1.0 | PASS |
| AceCoder | OlympiadBench | 27.4 | 28.6 | +1.2 | PASS |
| AZR | MATH-500 | 72.6 | 72.4 | −0.2 | info |
| AZR | OlympiadBench | 38.2 | 34.1 | −4.1 | info |

The MATH-500 numbers are the existing qwen-boxed run, re-graded with the pure harness. The earlier AZR-style grading of that run gave 54.0, 61.4 and 71.2. OlympiadBench (675 problems) is a new run.

## GSM8K gate (659 discovery problems, greedy)

| model | accuracy | no answer | truncated | mean tokens |
|---|---:|---:|---:|---:|
| base | **83.2%** | 0.3% | 0.3% | 285 |
| AceCoder | 86.5% | 0.0% | 0.2% | 265 |
| AZR | 88.8% | 0.0% | 0.2% | 324 |

Base is above 70%, so the gate result is **proceed**.

## Discovery-split resampling

1,383 problems: GSM8K 659, MATH-500 250, Minerva 136, OlympiadBench 338. Each problem gets 16 samples per model with T = 0.6, top-p = 0.95, top-k = −1, max 8,192 tokens and seed 0, for 22,128 rows per model. Raw outputs are in `outputs/stage1/samples_qwenboxed/<model>/results.jsonl`.

### Sampled accuracy p̂ and mean divergence Δ

| benchmark | base | AceCoder | AZR | Δ AZR − base | Δ AZR − AceCoder |
|---|---:|---:|---:|---:|---:|
| GSM8K | 0.799 | 0.853 | 0.875 | +0.076 | +0.022 |
| MATH-500 | 0.538 | 0.610 | 0.710 | +0.172 | +0.100 |
| Minerva | 0.171 | 0.269 | 0.301 | +0.131 | +0.033 |
| OlympiadBench | 0.193 | 0.245 | 0.323 | +0.131 | +0.079 |

**How Δ(AZR − base) is distributed across problems:**
- It is 0 for 484 of 1,383 problems; most of these are problems that both models always solve or never solve. Base has p̂ = 0 on 296 problems and p̂ = 1 on 245.
- It is positive for 755 problems.
- It is ≤ −0.25 for only 15 problems.

The histograms have a large spike at 0 and a long right tail. That tail is concentrated in MATH-500 and OlympiadBench.

### Generation diagnostics (share of samples)

| benchmark | model | accuracy | wrong | no answer | truncated | mean tokens |
|---|---|---:|---:|---:|---:|---:|
| GSM8K | base | 0.799 | 0.165 | 0.022 | 0.040 | 570 |
| GSM8K | AceCoder | 0.853 | 0.145 | 0.001 | 0.001 | 241 |
| GSM8K | AZR | 0.875 | 0.115 | 0.006 | 0.011 | 386 |
| MATH-500 | base | 0.538 | 0.415 | 0.020 | 0.033 | 723 |
| MATH-500 | AceCoder | 0.610 | 0.370 | 0.006 | 0.015 | 604 |
| MATH-500 | AZR | 0.710 | 0.272 | 0.005 | 0.015 | 728 |
| Minerva | base | 0.171 | 0.597 | 0.097 | **0.142** | 1,621 |
| Minerva | AceCoder | 0.269 | 0.672 | 0.044 | 0.015 | 639 |
| Minerva | AZR | 0.301 | 0.627 | 0.040 | 0.031 | 877 |
| OlympiadBench | base | 0.193 | 0.711 | 0.019 | 0.079 | 1,281 |
| OlympiadBench | AceCoder | 0.245 | 0.711 | 0.003 | 0.041 | 1,029 |
| OlympiadBench | AZR | 0.323 | 0.649 | 0.002 | 0.026 | 1,073 |

The truncation share counts truncated samples whether or not their answer was graded correct, so in a few rows the shares add up to slightly more than 1.

**Flag:** base on Minerva truncates 14.2% of samples (over 10%) and averages 1,621 tokens. On Minerva, some of the base-vs-AZR gap therefore comes from base running out of tokens rather than reasoning worse. The clean pool removes 33 of the 136 Minerva problems for this reason.

### Problems with Δ ≥ cutoff

**All problems (n = 1,383):**

| comparison | benchmark | c=0.25 | c=0.375 | c=0.5 | c=0.625 | c=0.75 |
|---|---|---:|---:|---:|---:|---:|
| AZR − base | GSM8K | 83 | 29 | 9 | 3 | 2 |
| AZR − base | MATH-500 | 85 | 52 | 31 | 15 | 3 |
| AZR − base | Minerva | 34 | 28 | 18 | 9 | 4 |
| AZR − base | OlympiadBench | 99 | 65 | 28 | 9 | 2 |
| AZR − base | **pooled** | **301** | **174** | **86** | **36** | **11** |
| AZR − AceCoder | GSM8K | 37 | 10 | 3 | 1 | 1 |
| AZR − AceCoder | MATH-500 | 55 | 24 | 10 | 5 | 1 |
| AZR − AceCoder | Minerva | 17 | 4 | 0 | 0 | 0 |
| AZR − AceCoder | OlympiadBench | 61 | 28 | 8 | 1 | 0 |
| AZR − AceCoder | **pooled** | **170** | **66** | **21** | **7** | **2** |

**Clean pool (n = 1,136):**

The clean pool drops each problem where more than half of base's failures are format failures (no answer or truncated).

| comparison | benchmark | n | c=0.25 | c=0.375 | c=0.5 | c=0.625 | c=0.75 |
|---|---|---:|---:|---:|---:|---:|---:|
| AZR − base | GSM8K | 471 | 78 | 28 | 9 | 3 | 2 |
| AZR − base | MATH-500 | 234 | 84 | 51 | 31 | 15 | 3 |
| AZR − base | Minerva | 103 | 16 | 11 | 5 | 0 | 0 |
| AZR − base | OlympiadBench | 328 | 96 | 62 | 28 | 9 | 2 |
| AZR − base | **pooled** | 1,136 | **274** | **152** | **73** | **27** | **7** |
| AZR − AceCoder | GSM8K | 471 | 37 | 10 | 3 | 1 | 1 |
| AZR − AceCoder | MATH-500 | 234 | 55 | 24 | 10 | 5 | 1 |
| AZR − AceCoder | Minerva | 103 | 13 | 3 | 0 | 0 | 0 |
| AZR − AceCoder | OlympiadBench | 328 | 59 | 27 | 8 | 1 | 0 |
| AZR − AceCoder | **pooled** | 1,136 | **164** | **64** | **21** | **7** | **2** |

Problems the clean filter removes: GSM8K 188, MATH-500 16, Minerva 33, OlympiadBench 10, for 247 in total. The filter changes the AZR − base counts mostly on Minerva, for example 18 → 5 at c = 0.5. It barely changes the AZR − AceCoder counts.

### Prompt comparison: azr_boxed vs. qwen-boxed p̂

| benchmark | base azr_boxed | base qwen-boxed | AceCoder azr_boxed | AceCoder qwen-boxed | AZR azr_boxed | AZR qwen-boxed |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 0.322 | **0.799** | 0.346 | **0.853** | 0.874 | 0.875 |
| MATH-500 | 0.394 | 0.538 | 0.432 | 0.610 | 0.736 | 0.710 |
| Minerva | 0.188 | 0.171 | 0.201 | 0.269 | 0.321 | 0.301 |
| OlympiadBench | 0.179 | 0.193 | 0.206 | 0.245 | 0.366 | 0.323 |

AZR scores about the same under either prompt. Base and AceCoder do much better under qwen-boxed, most of all on GSM8K, where they go from about 0.33 to about 0.80–0.85. Under azr_boxed, much of the apparent AZR advantage came from the prompt and answer format. Under qwen-boxed, the remaining gap is a cleaner measure of reasoning.

## Figures

All AZR − base histograms:

![all AZR − base histograms](figures/all_delta_base_histograms_qwenboxed.png)

All AZR − AceCoder histograms:

![all AZR − AceCoder histograms](figures/all_delta_ace_histograms_qwenboxed.png)

Base vs. AZR p̂ per problem:

![p̂ base vs AZR](figures/phat_base_vs_azr_qwenboxed.png)

The clean-pool versions are `figures/clean_delta_base_histograms_qwenboxed.png` and `figures/clean_delta_ace_histograms_qwenboxed.png`.

## Decision needed

Choose the divergence cutoff *c*, the comparison (AZR − base, AZR − AceCoder, or both) and the pool (all or clean). Selection then runs with:

```bash
python scripts/select_discovery.py --samples_dir samples_qwenboxed
```

For reference: at c = 0.5, AZR − base gives 86 problems (73 in the clean pool), and AZR − AceCoder gives 21 (21 in the clean pool).

## Notes

- **Code.**
  - The harness wrapper is `src/stage1/harness.py`, tested in `tests/test_harness.py`.
  - Generation is `scripts/run_stage1_generation.py --prompt qwen-boxed`.
  - The analysis is `scripts/analyze_sampling.py --samples_dir samples_qwenboxed`.
- **Environment.** `timeout-decorator==0.5.0` was installed into the `azr` env, because the harness's `evaluate.py` needs it.
- **Notebook.** `notebooks/02_inspect_outputs.ipynb` has the qwen-boxed runs as `run` options. `generate()` now defaults to qwen-boxed with the harness grader and the harness stop IDs and strings.
- **v2 extractor.** It is left in the repo but no longer used.
