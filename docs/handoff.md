# Hand-off to Stage 2 (activation patching)

## Where things stand

- **Stage 1 is complete.** Setup is in [setup.md](setup.md), the steps in [pipeline.md](pipeline.md),
  the files in [results_index.md](results_index.md), and the reasons in [decisions.md](decisions.md).
- **Patching targets:** the **126 decisive tokens** in 95 problems, the rows of
  [`outputs/stage1/divergence_tokens.parquet`](../outputs/stage1/divergence_tokens.parquet) with
  `decisive == True`. Robustness set: all 1,044 candidates. The traces to run them on are in
  [`outputs/stage1/step3_traces.jsonl`](../outputs/stage1/step3_traces.jsonl).
- **Margins at these tokens are near-ties:** median m_AZR 0.49 and m_base −0.37
  ([`outputs/stage1/step3/step3f_profile.csv`](../outputs/stage1/step3/step3f_profile.csv)). Per-token
  recovery ratios are therefore unstable. Sum over tokens (Eq. 2 in the proposal) and always report the
  raw margin changes too.

```python
import json, pandas as pd
div = pd.read_parquet("outputs/stage1/divergence_tokens.parquet")
targets = div[div.decisive]                                    # 126 rows: problem_id, t, y_t, base_token, m_*
traces = {r["problem_id"]: r for r in map(json.loads, open("outputs/stage1/step3_traces.jsonl"))}
tr = traces[targets.problem_id.iloc[0]]
input_ids = tr["prompt_token_ids"] + tr["output_token_ids"]    # teacher-force exactly these ids
# output position t is predicted at input index len(prompt_token_ids) + t - 1
```

## Suggested Stage 2 order

This follows Steps 3–7 of the proposal.

1. **Sanity check first.** Patch *all* components from AZR into the base, at all positions of the
   decisive-token traces: 28 layers × 28 heads at the `o_proj` input, plus 28 MLP outputs. Confirm that
   this recovers AZR's margins. If it doesn't, the recovery metric is unusable.
2. **Single-component sweep** (812 components), source AZR → target base, scored on the decisive tokens.
   Repeat with AceCoder as the source.
3. **Joint selection:** top-k plus learned gates, then pruning, then random-set controls matched by layer.
4. **Reverse patching** (base → AZR) at the selected set.
5. **Matched code/word pairs.** Start with Number Theory templates (`%`, `//`, divisibility). Number Theory
   is the most robust self-play-specific gain, and it maps to short programs (see
   [`reports/skill_analysis.md`](../reports/skill_analysis.md), follow-up 3).
6. **Lockstep free generation** on the held-out split
   ([`outputs/stage1/splits/heldout.jsonl`](../outputs/stage1/splits/heldout.jsonl)), which hasn't been
   used yet.

## Optional before or alongside Stage 2

- **Sampled-continuation token effect:** k = 8 samples per branch at T = 0.6, on the 258 confirmed + 56
  reverse tokens, about 1 A100-hour. It separates real token effects from greedy noise; the 126 vs 56
  count suggests that a sizable share of the decisive tokens is noise. Spec: [decisions.md](decisions.md)
  D5. `scripts/step3_continuations.py --branch {base,azr}` is the greedy version to extend.
- **LLM-assisted error taxonomy** (deferred): about 100 problems where AZR is right and the base or
  AceCoder is wrong. Labels: arithmetic slip / wrong setup / missed case / gave up / format, with a
  human-checked subset and Cohen's κ.

## Gotchas (each one cost us time)

- **Prompt and grader:** use **one shared `qwen-boxed` prompt** (`configs/stage1.yaml: prompt`) and the
  **unmodified harness grader** (`src/stage1/harness.py`). AZR's own template makes base and AceCoder
  answers ungradeable.
- **Stopping:** always pass the harness **stop strings and stop token ids**
  (`configs/stage1.yaml: stop`). The base never emits `<|im_end|>`.
- **Sampling parameters:** set all of them explicitly. Otherwise vLLM reads each checkpoint's
  `generation_config.json`, and the models silently differ.
- **Teacher forcing:** use the **saved token ids**, never re-tokenized text. Stop-string tokens are already
  trimmed in `step3_traces.jsonl`.
- **Logits:** compute logits and margins with `lm_head` in **fp32**; bf16 produces ties. See
  `scripts/step3_margins.py`.
- **AceCoder:** it isn't on the Hub; see [setup.md](setup.md) §4.
- **Gains:** report them on the **log-odds** scale alongside raw differences. Raw Δ is capped by headroom.
- **Controls:** AceCoder is a cleaner control than the base. Exclude Minerva from claims about AZR vs the
  base: the base truncates 14.2% of its Minerva samples.
- **Held-out split:** don't touch it until the final evaluation.
- **Reruns:** rerunning `scripts/step3_analyze.py` drops the 3f columns from the parquet; rerun
  `scripts/step3f_analyze.py` after it ([pipeline.md](pipeline.md), S3).
- **`df.T`:** in pandas `div.T` is the transpose; the trace length column is `div["T"]`.

## Open items

- OneDrive link: the placeholder in the [README](../README.md#large-files).
- The paper's Appendix B (Overleaf) has placeholder figures. The replacements are
  [`paper/fig_subject_gains.pdf`](../paper/fig_subject_gains.pdf) and
  [`paper/fig_divergence.pdf`](../paper/fig_divergence.pdf); every quoted number is in
  [`paper/appendix_numbers.csv`](../paper/appendix_numbers.csv). The three rows flagged `MISMATCH` or
  `AMBIGUOUS` (GSM8K log-odds +0.035, median 6.5 candidates per problem, punctuation/whitespace 4%) have
  been resolved in the Overleaf text; their `how_computed` notes say so.
- Proposal Figure 3 still writes the margin as z_t (the paper now uses ℓ_t).
