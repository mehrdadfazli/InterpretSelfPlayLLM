# Design Decisions, Stage 1 (Preliminary Behavioral Analysis)

This log records each choice, the alternatives considered, why we chose what we did, and the evidence. Read it before changing anything in the pipeline: several "obvious" alternatives were tried and failed.

## Models

| # | Decision | Alternatives considered | Why | Evidence |
|---|---|---|---|---|
| M1 | Three checkpoints from one starting point: `Qwen/Qwen2.5-Coder-7B` @0396a761 (base), `andrewzh/Absolute_Zero_Reasoner-Coder-7b` @17dc8867 (AZR, final checkpoint), AceCoder-Qwen2.5-Coder-7B-**Base-Rule** | AceCoder Ins-Rule / Ins-RM / Base-RM; AceCodeRM-7B | Base-Rule is the only public-era AceCoder model that starts from the same base and uses a verifiable (all-tests-pass) reward. It is also the "AceCoder-Rule (Coder)" row in AZR's Table 1. Ins-* models start from Instruct; Base-RM uses a learned reward; AceCodeRM-7B is a reward model that does not generate text. | AZR paper Table 1; AceCoder repo |
| M2 | AceCoder weights come from the third-party **f16 GGUF** (`mradermacher/AceCoder-Qwen2.5-Coder-7B-Base-Rule-GGUF` @3c66f4f4, SHA256 d5e9f7b2…39dc), converted to bf16 safetensors with the base tokenizer | Quantized GGUFs (lossy); retraining AceCoder (~100 A100-h); dropping AceCoder | TIGER-Lab removed the original repo (404). f16 → bf16 is essentially lossless. | All 339 tensors match the base; weight change vs. base 1.69e-4 (AZR 6.17e-4); MATH-500 61.8 vs. paper 62.8 |
| M3 | CodeI/O dropped | Keep it as a supervised comparison | Not needed for the main contrast; questions about its base model; time. | Instructor feedback |
| M4 | AZR final checkpoint only | Intermediate checkpoints | None were released. | AZR HF collection |

## Prompt, decoding and grading

| # | Decision | Alternatives considered | Why | Evidence |
|---|---|---|---|---|
| P1 | **One shared prompt, `qwen-boxed`, for all models**, as a raw string with no chat template | `azr_boxed` for all models (first attempt); per-model prompts as in the paper | Teacher forcing and patching need a common prefix. Under `azr_boxed`, the base and AceCoder put sentence answers inside `<answer>`, which the grader can't parse, and the gap was inflated. | `azr_boxed`: base GSM8K p̂ 0.32, MATH-500 gap 33.6. `qwen-boxed`: base GSM8K 0.80, gap 17.8 (paper 18.6) |
| P2 | **Standard Qwen2.5-Math harness grader, unchanged** (as vendored in AZR's `evaluation/math_eval`; scores with math_verify) | A custom "v2" extractor (cancelled, in `archive/`); `math_equal` | The established grader reproduces the published numbers. Custom rules were patching a prompt mismatch. | Base 54.6 / 21.6, AceCoder 61.8 / 28.6 vs. paper 54.0 / 21.9, 62.8 / 27.4 |
| P3 | **Stop on the harness stop strings + stop token IDs** (151645, 151643) | Token IDs only | The base never emits `<|im_end|>`. Without stop strings it writes a fake next turn until the length limit. | Pilot: 24/320 base samples truncated with IDs only. Rare false stops come from substring matches (e.g. "trousers" contains "user"); this is standard harness behavior. |
| P4 | Set all sampling parameters explicitly; never read `generation_config.json` | vLLM defaults | vLLM otherwise applies each checkpoint's own config, so models would silently differ. | — |
| P5 | Greedy decoding with a 16K-token budget for reproduction; **T = 0.6, top-p = 0.95, 8K tokens, 16 samples** for p̂ | T = 1.0 (AZR's training temperature) | At T = 1.0 over long outputs the base degrades more than AZR, which would inflate Δ for reasons other than reasoning. 0.6 / 0.95 is the common R1-style evaluation setting. | — |
| P6 | Reproduction pass criterion: base and AceCoder within 3 points of the paper | Absolute targets for all models under one prompt | The paper's AZR numbers use AZR's native template, so AZR is reported for information only. | — |

## Problem selection

| # | Decision | Alternatives considered | Why | Evidence |
|---|---|---|---|---|
| S1 | Fixed-seed 50/50 split stratified by benchmark (1,383 / 1,383) over GSM8K, MATH-500, Minerva, OlympiadBench-EN; **only the discovery half is used** | — | Held-out data is reserved for final tests. | Split files in `outputs/stage1/splits/` |
| S2 | Selection on **Δ(AZR − base) ≥ 0.375**, **clean pool** → 152 problems | c = 0.25 (301), c = 0.5 (86); selection on AZR − AceCoder (64 at 0.375) | With 16 samples, two equally good models show Δ ≥ 0.25 by chance about 11% of the time (mid-range p̂), Δ ≥ 0.375 about 2.5%, and Δ ≥ 0.5 about 0.4%. 0.5 leaves too few problems. The clean pool removes problems where the base mostly fails by truncation or missing answers (Minerva). | Discovery-split cutoff tables |
| S3 | Record Δ_ace per problem; keep the 15 problems with Δ_base ≤ −0.25 as `reverse_problems.jsonl` | — | For later AceCoder controls and reverse checks. | — |

## Divergence tokens

| # | Decision | Alternatives considered | Why | Evidence |
|---|---|---|---|---|
| D1 | Trace = AZR's lowest-index correct sample; teacher-force **exact saved token IDs**; trim trailing stop-string tokens | Re-tokenizing the text | Re-tokenized text can drift from what the model actually generated. vLLM trims stop strings from the text but not always from the token IDs. | 8 / 152 traces trimmed |
| D2 | Margin m_t = ℓ_t[y_t] − max_{v≠y_t} ℓ_t[v], computed in **fp32** from bf16 hidden states | bf16 logits | bf16 logits produce many exact ties. | — |
| D3 | Candidate = m_AZR > 0 > m_base. **Decisive** = base continues greedily from AZR's token → correct, AND from its own token → wrong (only an extractable wrong answer counts) | "Confirmed" (base branch wrong only); sampled-continuation effect (backup) | Confirmed alone over-counts about 2×. Greedy matched control chosen for simplicity and cost. | 1,044 candidates → 258 confirmed → **126 decisive** (95 problems); 56 reverse cases |
| D4 | Patching target: decisive tokens; all 1,044 candidates as a robustness set | Only confirmed tokens | — | — |
| D5 | **Backup, not run:** token effect = p_correct(AZR branch) − p_correct(base branch) from k = 8 samples per branch, T = 0.6. It could be scoped to the 258 confirmed + 56 reverse tokens (about 1 A100-h). | — | Separates real flips from greedy noise; use it if decisive-token results look unstable. | — |

## Analysis conventions

| # | Decision | Why |
|---|---|---|
| A1 | Report gains on the **log-odds scale** (sample-level logistic, SE clustered by problem; level fixed effects for MATH-500) alongside raw Δ | Raw Δ is capped by headroom. Several raw effects (GSM8K steps, MATH level, OlympiadBench length) vanish in log-odds. |
| A2 | Never use p̂_base as a covariate when modeling Δ | It is computed from the same samples, which causes regression-to-the-mean artifacts. |
| A3 | Pre-register hypotheses (commit a3d75d3) and label everything else post hoc | Credibility of the skill analysis. |
| A4 | AceCoder is the primary control for mechanistic claims; Minerva is excluded from AZR-vs-base claims | When AZR beats AceCoder, 95% of AceCoder's failures are wrong answers at equal length. When AZR beats the base, 21% of the base's failures are format failures (61% on Minerva). |

## Dead ends (kept in `archive/`, don't repeat)

- **`azr_boxed` as the shared prompt:** it misgrades the base and AceCoder and inflates the gap (see P1).
- **v2 custom extractor:** superseded by P1 and P2.
- **Run-on hypothesis for low GSM8K scores:** rejected. Outputs were short, first and last answer agreed; the cause was sentence answers inside `<answer>`.
- **Code-style detector "3+ assignment lines":** it mostly flags prose and LaTeX equations, not code. Use the strict detector (fences or keywords).
