# Skill analysis: which problems AZR gains on

This analysis is exploratory and descriptive. It covers only the discovery split (1,383 problems) and uses the qwen-boxed samples: 16 per problem per model, scored with the harness grades already stored in them. No held-out data was loaded.

The hypotheses were pre-registered in [`skill_hypotheses.md`](skill_hypotheses.md), committed as **`a3d75d3`** (`a3d75d3e9cc5eed3d8fcd1294227ac1bf202bdec`) on branch `skill-analysis` before any analysis code ran.

- **Code:** `src/stage1/skill.py`.
- **Notebook:** [`skill_analysis.ipynb`](skill_analysis.ipynb), which runs top to bottom in about 90 s on CPU.
- **Tables and figures:** `outputs/stage1/skill/`.

Δ is a difference in per-problem p̂:

| contrast | definition |
|---|---|
| AZR − base | `delta_base` |
| AZR − AceCoder | `delta_ace` |
| AceCoder − base | `delta_acebase` |

## Data available per benchmark

| benchmark | n | metadata used | computed |
|---|---:|---|---|
| GSM8K | 659 | reference solution (`answer`): `n_calc_steps` = count of `<<…>>` annotations; 9 problems have 0 | `max_number` (11 questions spell every number out, so it is NaN there), `n_numbers` |
| MATH-500 | 250 | `subject` (7), `level` (1–5) | — |
| Minerva | 136 | `type` = MIT course (9 courses, two with ≤ 2 problems) | `answer_has_units` (57 of 136, from the unit next to the reference solution's final box) |
| OlympiadBench | 338 | `subfield` (Algebra 142, Combinatorics 69, Geometry 65, Number Theory 62), `answer_type` (Numerical / Expression / Tuple / Interval), `is_multiple_answer` (48 problems), `unit` (2 problems) | — |

**Fields that don't exist:**
- **Minerva** has no subject field beyond the course name, and no difficulty field.
- **OlympiadBench** has no difficulty field.
- **GSM8K** has no metadata of its own.

**Computed for all four benchmarks:**
- **`answer_type`** comes from the gold answer. GSM8K golds are all integers, so it carries no information there.
- **`problem_len_tokens`** is reported in tertiles.

## Main results

### Mean Δ by subject

These are p̂ differences with 95% bootstrap CIs (10,000 resamples over problems).

**MATH-500 by subject:**

| subject | n | AZR − base | AZR − AceCoder | AceCoder − base |
|---|---:|---|---|---|
| Precalculus | 23 | 0.293 [0.201, 0.394] | 0.177 [0.095, 0.266] | 0.117 [0.054, 0.190] |
| Number Theory | 32 | 0.256 [0.176, 0.342] | 0.174 [0.117, 0.232] | 0.082 [0.033, 0.133] |
| Counting & Prob. | 21 | 0.226 [0.134, 0.333] | 0.155 [0.074, 0.253] | 0.071 [0.021, 0.128] |
| Algebra | 62 | 0.148 [0.103, 0.197] | 0.094 [0.048, 0.139] | 0.054 [0.025, 0.086] |
| Interm. Algebra | 47 | 0.140 [0.073, 0.213] | 0.069 [0.024, 0.118] | 0.070 [0.033, 0.110] |
| Geometry | 28 | 0.121 [0.060, 0.190] | 0.045 [0.007, 0.085] | 0.076 [0.025, 0.129] |
| Prealgebra | 37 | 0.111 [0.061, 0.166] | 0.051 [0.014, 0.088] | 0.061 [0.025, 0.100] |

**OlympiadBench by subfield:**

| subfield | n | AZR − base | AZR − AceCoder | AceCoder − base |
|---|---:|---|---|---|
| Algebra | 142 | 0.176 [0.140, 0.214] | 0.108 [0.078, 0.138] | 0.069 [0.047, 0.092] |
| Number Theory | 62 | 0.134 [0.087, 0.183] | 0.065 [0.031, 0.100] | 0.070 [0.040, 0.101] |
| Geometry | 65 | 0.088 [0.043, 0.134] | 0.055 [0.025, 0.087] | 0.033 [0.008, 0.059] |
| Combinatorics | 69 | 0.074 [0.039, 0.115] | 0.054 [0.021, 0.092] | 0.020 [−0.004, 0.045] |

Forest plots for every category (subject, level, subfield, course, answer type and length tertiles, with all three contrasts):

- [MATH-500](../outputs/stage1/skill/forest_math500.png)
- [OlympiadBench](../outputs/stage1/skill/forest_olympiadbench.png)
- [Minerva](../outputs/stage1/skill/forest_minerva_math.png)
- [GSM8K](../outputs/stage1/skill/forest_gsm8k.png)

### Controlling for difficulty

These are clustered logistic models with standard errors clustered by problem. For MATH-500 they include level fixed effects. `B_logit_category_gains.csv` has every per-category log-odds gain. The Wald test below checks whether all per-category gains are equal.

| benchmark / category | AZR − base p | AZR − AceCoder p | AceCoder − base p |
|---|---:|---:|---:|
| MATH-500 subject | **0.006** | **0.0003** | 0.955 |
| MATH-500 level | 0.098 | 0.305 | 0.325 |
| OlympiadBench subfield | 0.151 | 0.273 | 0.227 |
| GSM8K calc-step bin | 0.033 | 0.321 | 0.347 |
| Minerva length tertile | **0.0001** | 0.851 | **< 0.0001** |

**MATH-500 log-odds gains by subject:**
- **AZR − AceCoder:**
  - The largest gains are Number Theory 0.95 [0.63, 1.27], Precalculus 0.90 and Algebra 0.88.
  - The smallest are Geometry 0.22 [0.03, 0.42], Prealgebra 0.34 and Intermediate Algebra 0.36.
- **AceCoder − base:** gains are uniform, 0.34–0.57 in every subject.

**MATH-500 subject × level:** mean Δ for each cell, with n, is in `B_math_subject_by_level.csv`. The cells are small: 1–20 problems each.

### GSM8K (H1)

| n_calc_steps | n | AZR − base | AZR − AceCoder | AceCoder − base |
|---|---:|---|---|---|
| 0 | 9 | 0.076 | 0.049 | 0.028 |
| 1 | 36 | 0.073 [0.045, 0.104] | 0.028 [0.002, 0.057] | 0.045 |
| 2 | 181 | 0.075 [0.056, 0.094] | 0.021 [0.004, 0.039] | 0.054 |
| 3 | 177 | 0.053 [0.036, 0.071] | 0.014 [0.000, 0.028] | 0.039 |
| 4 | 143 | 0.097 [0.075, 0.122] | 0.032 [0.017, 0.048] | 0.066 |
| 5+ | 113 | 0.090 [0.064, 0.115] | 0.019 [−0.007, 0.044] | 0.071 |

Trend statistics for `n_calc_steps`:

| contrast | Spearman ρ [95% CI] | logistic `treat × n_calc_steps` |
|---|---|---|
| AZR − base | 0.034 [−0.044, 0.109] | −0.030 [−0.084, 0.023] |
| AZR − AceCoder | 0.038 [−0.047, 0.115] | −0.017 [−0.069, 0.035] |

`max_number` and `n_numbers` show no trend either, with all |ρ| < 0.05.

### Failure profile on win problems

A win is Δ ≥ 0.375. The "how the loser fails" columns are shares of the loser's failed samples.

| win set | problems | loser fails: wrong / truncated / no answer | loser mean length | AZR mean length |
|---|---:|---|---:|---:|
| AZR beats base (pooled) | 174 | 0.79 / 0.14 / 0.07 | 1,313 | 842 |
| … Minerva only | 28 | 0.39 / 0.36 / 0.25 | 2,725 | 931 |
| AZR beats AceCoder (pooled) | 66 | 0.95 / 0.05 / 0.01 | 811 | 833 |

## Hypothesis scorecard

| | verdict | numbers |
|---|---|---|
| **H1** gains grow with GSM8K calc steps | **Not supported** | ρ = 0.03 [−0.04, 0.11] vs base and 0.04 [−0.05, 0.12] vs AceCoder. The log-odds interactions are −0.03 [−0.08, 0.02] and −0.02 [−0.07, 0.04]. The CIs rule out anything beyond a weak positive trend. The bins are flat: AZR − base is 0.05–0.10 at every step count. |
| **H2** NT + C&P > Geometry (MATH); NT + Combinatorics > Geometry (Olympiad) | **Supported for MATH-500, not supported for OlympiadBench** | **MATH:** (NT + C&P) − Geometry = +0.124 [0.031, 0.213] vs base and +0.122 [0.059, 0.185] vs AceCoder; in log-odds, +0.60 [0.21, 0.99] and +0.59 [0.30, 0.87]. **Olympiad:** +0.015 [−0.041, 0.070] vs base and +0.004 [−0.036, 0.044] vs AceCoder; log-odds +0.11 [−0.20, 0.41]. Olympiad Combinatorics actually has the *smallest* AZR − base gain (0.074). |
| **H3** AceCoder − base flatter than AZR − base | **Supported across subjects; not supported for step counts** | SD across categories of the category means, AZR − base minus AceCoder − base: MATH subject +0.052 [0.021, 0.081]; MATH level +0.037 [0.010, 0.063]; Olympiad subfield +0.021 [0.002, 0.041]. In log-odds, AceCoder's MATH subject gains are homogeneous (Wald p = 0.96) and AZR's are not (p = 0.006). On GSM8K both contrasts are flat: the SD difference is −0.001 [−0.023, 0.015]. |
| **H4** AZR writes more code-like reasoning; wins are enriched for it | **Inconclusive** | **The detector as specified:** the pooled rate is AZR 10.9%, base 10.1%, AceCoder 8.4%. The paired difference is +0.9 pp [0.05, 1.7] vs base and +2.6 pp [1.9, 3.3] vs AceCoder. The direction reverses on GSM8K (AZR − base −3.9 pp). Wins are enriched within MATH (+8.2 pp [0.2, 16.5]) and OlympiadBench (+7.4 pp [1.0, 14.2]) for AZR beats base, but not within GSM8K or Minerva. **However,** about 76% of AZR's flags come only from the "≥ 3 assignment lines" rule. By eye, these are mostly LaTeX or prose equations ("Savings = $400 * 0.20", `b = \frac{…}`), not code. With a strict detector (fence or code keyword, post-hoc), AZR writes code *less* often than base (2.6% vs 4.5%), and wins are not enriched (+0.1 pp [−1.1, 1.6]). The registered prediction mostly holds, but only through equation-style lines, so the evidence for code-style reasoning is weak. |

## Post-hoc observations (not pre-registered)

- **Precalculus is AZR's largest MATH-500 gain:** +0.29 vs base and +0.18 vs AceCoder. Together with NT and C&P, these subjects separate AZR from AceCoder; Geometry and Prealgebra separate them least.
- **OlympiadBench gains are concentrated in Algebra.** Its win-set odds ratio is 2.68 (q = 0.017) for AZR beats base. They are also concentrated in **short problems**: AZR − base is 0.185 in the short tertile vs 0.075 in the long one, and AZR − AceCoder is 0.123 vs 0.043.
- **MATH level:** AZR's gains peak at levels 3–4 (+0.21 vs base, +0.11–0.13 vs AceCoder). They are small at level 1, where base is near ceiling.
- **Minerva gains vs base are mostly format and length.**
  - On long Minerva problems, AZR − base is +0.25 and AceCoder − base is +0.22, but AZR − AceCoder is only +0.03.
  - On Minerva win problems, 61% of base's failures are truncation or no answer, and base's mean output is 2,725 tokens vs AZR's 931.
  - Answers with units show a smaller AZR gain (+0.09 vs +0.16 without units).
- **AZR's wins over AceCoder are reasoning errors, not format.** When AceCoder loses, 95% of its failures are wrong answers, at about the same length as AZR's outputs (811 vs 833 tokens).
- **Within AZR, code-flagged samples are less accurate than unflagged samples on the same problem:** −4.3 pp [−6.5, −2.1] with the spec detector and −10.1 pp with the strict one.

## Implications for template choice

- **Best domains:** MATH Number Theory, Counting & Probability and Precalculus, and Olympiad Algebra, give the largest AZR − AceCoder contrasts. These are the most promising sources for matched code/word pairs.
- **GSM8K step count** isn't a useful axis for the pairs.
- **Minerva contrasts against base** are confounded by base truncation.

## Caveats

- This is exploratory. Many cells are small: MATH subjects have 21–62 problems, and the subject × level cells have 1–20. Minerva courses with ≤ 2 problems are left out of the regressions.
- No multiplicity correction is applied beyond the Benjamini–Hochberg correction in the win-set tables.
- This is the discovery split only. These patterns should be confirmed on held-out data before they're relied on.
- p̂ comes from 16 samples per problem, so per-problem Δ is noisy. The bootstrap CIs reflect variation between problems, not between samples.
- Raw Δ is capped by the weaker model's headroom. The logistic models address this only partly: they use level fixed effects for MATH-500, and the other benchmarks have no difficulty field.
- The `answer_type` and `answer_has_units` rules are heuristics. A few golds are misclassified, e.g. `\lambda_{\text{red}}/\sqrt{2}` is labeled text.
- **The code detector, as specified, mostly measures equation-style lines** (see H4).

## Follow-ups (post-hoc)

These four checks were run after the report above, on the same discovery data. Everything here is post-hoc. The code is in `src/stage1/skill_followups.py`, the cells are at the end of `reports/skill_analysis.ipynb`, and the tables and figures are in `outputs/stage1/skill/followups/`.

### 1. GSM8K step counts: the 4+ gain is headroom

Accuracy per step count (mean p̂; n = problems). The figure is `followups/gsm8k_steps.png`.

| steps | n | base | AceCoder | AZR |
|---|---:|---:|---:|---:|
| 0 | 9 | 0.78 | 0.81 | 0.85 |
| 1 | 36 | 0.87 | 0.92 | 0.94 |
| 2 | 181 | 0.83 | 0.89 | 0.91 |
| 3 | 177 | 0.82 | 0.86 | 0.87 |
| 4 | 143 | 0.79 | 0.86 | 0.89 |
| 5 | 67 | 0.73 | 0.81 | 0.81 |
| 6 | 30 | 0.63 | 0.72 | 0.74 |
| 7 | 13 | 0.62 | 0.63 | 0.75 |
| 8+ | 3 | 0.94 | 1.00 | 0.98 |

All three models get worse as the step count rises. The 8+ bin is three easy problems and tells us nothing.

1–3 steps (394 problems) vs 4+ steps (256 problems):

| contrast | raw gain, 1–3 → 4+ | raw difference [95% CI] | log-odds gain, 1–3 → 4+ | log-odds difference [95% CI] |
|---|---|---|---|---|
| AZR − base | 0.065 → 0.094 | **+0.029 [0.008, 0.050]** | 0.56 → 0.59 | +0.04 [−0.14, 0.21], p = 0.70 |
| AZR − AceCoder | 0.019 → 0.026 | +0.007 [−0.010, 0.025] | 0.19 → 0.19 | +0.00 [−0.15, 0.15] |
| AceCoder − base | 0.046 → 0.068 | **+0.022 [0.004, 0.040]** | 0.37 → 0.41 | +0.03 [−0.10, 0.17] |

The larger gain at 4+ steps shows up only on the raw scale. On the log-odds scale it's gone, so it's headroom: base accuracy falls from 0.83 to 0.75, which leaves more room to gain. The same pattern holds for AceCoder − base, so it isn't specific to AZR. Counting 0-step problems in the short group changes nothing. The H1 verdict (not supported) stands.

### 2. AceCoder's flat subject gains are real on MATH, but not testable on OlympiadBench

The figure `followups/subject_gains_math500.png` shows all three contrasts on one axis, raw and in log-odds. The log-odds gains come from **one joint fit with all three models**: `correct ~ C(subject) + C(subject):AceCoder + C(subject):AZR + C(level)`, with problem-clustered standard errors. For heterogeneity, τ is the between-subject SD of the gains (DerSimonian–Laird estimate, Q-profile 95% CI).

| MATH-500 (7 subjects) | Wald p (equal gains) | τ, log-odds [95% CI] | τ, raw Δ [95% CI] |
|---|---:|---|---|
| AZR − base | 0.006 | 0.29 [0.10, 0.74] | 0.051 [0.022, 0.154] |
| AceCoder − base | 0.96 | **0.00 [0.00, 0.08]** | **0.000 [0.000, 0.033]** |
| AZR − AceCoder | < 0.001 | 0.28 [0.13, 0.67] | 0.044 [0.021, 0.124] |

- **On MATH, AceCoder's flatness is precise, not just a wide interval.** AceCoder's per-subject log-odds gains all fall between 0.34 and 0.58, and the upper bound on its τ (0.08) is below the lower bound on AZR's (0.10).
- **AceCoder is also flatter than a scaled-down AZR.** AceCoder's mean gain is 0.39 of AZR's. Scaling AZR's τ by that factor gives 0.11 [0.04, 0.29], which is above AceCoder's upper bound at the point estimate. Its lower end overlaps, though, so "AceCoder is a smaller, proportional version of AZR" is not fully ruled out.
- **On OlympiadBench, no contrast is heterogeneous in log-odds** (Wald p = 0.15 for AZR − base, 0.23 for AceCoder − base, 0.27 for AZR − AceCoder). The τ intervals are wide, with upper bounds of 0.30–0.50. Raw-scale heterogeneity there, which shows up for AceCoder too (Q p = 0.01), tracks base accuracy by subfield (Combinatorics 0.12, Algebra 0.23). So the Olympiad part of H3 is **inconclusive**, not supported.
- **The log-odds scale changes the ranking.** MATH Algebra has only a modest raw gain (0.15), because base is near ceiling there. Its log-odds gain for AZR (1.24), though, is close to the top subjects. Precalculus (1.46), Number Theory (1.34) and C&P (1.16) are still the largest.

### 3. Robustness of Precalculus, Number Theory and C&P

| subject (n) | contrast | full | leave-one-out range | without its top 3 wins [95% CI] | other subjects, each without its top 3 | rank after dropping (of 7) |
|---|---|---:|---|---|---:|---:|
| Precalculus (23) | AZR − base | 0.293 | 0.270–0.307 | 0.234 [0.153, 0.319] | 0.121 | 1 |
| | AZR − AceCoder | 0.177 | 0.156–0.190 | 0.112 [0.053, 0.175] | 0.064 | 2 |
| | AceCoder − base | 0.117 | 0.091–0.131 | 0.069 [0.025, 0.109] | 0.042 | 1 |
| Number Theory (32) | AZR − base | 0.256 | 0.236–0.266 | 0.200 [0.140, 0.265] | 0.127 | 2 |
| | AZR − AceCoder | 0.174 | 0.161–0.181 | 0.140 [0.093, 0.190] | 0.059 | 1 |
| | AceCoder − base | 0.082 | 0.071–0.091 | 0.052 [0.011, 0.093] | 0.045 | 2 |
| C&P (21) | AZR − base | 0.226 | 0.203–0.238 | 0.149 [0.090, 0.215] | 0.135 | 3 |
| | AZR − AceCoder | 0.155 | 0.125–0.166 | 0.080 [0.038, 0.125] | 0.069 | 3 |
| | AceCoder − base | 0.071 | 0.053–0.081 | 0.031 [−0.007, 0.069] | 0.048 | 7 |

- **No single problem drives any of the three subjects.** The leave-one-out ranges are narrow.
- **Number Theory is the most robust.** Without its top 3 wins it is still first against AceCoder (0.140, vs 0.059 for the other subjects trimmed the same way).
- **Precalculus is robust,** and it is the largest gain against base. One caveat: AceCoder also gains most there, so part of Precalculus may be general RL headroom rather than something specific to self-play.
- **C&P depends on a few problems.** Its top three wins (0.69 each against base) carry much of the gain, and after trimming it is only slightly above the other subjects (0.149 vs 0.135 against base).
- **H2 on MATH after trimming.** Taking the top 3 wins out of both NT and C&P, the (NT + C&P) − Geometry difference becomes +0.060 [−0.022, 0.137] against base, which is no longer significant. Against AceCoder it is +0.072 [0.019, 0.126], which still is. This test is harsh, because Geometry keeps its own top wins. Even so, the H2 support against base is fragile; the AZR − AceCoder version holds.

### 4. OlympiadBench: Algebra and "short problems" are mostly separate

**Algebra problems are not shorter.** Median problem lengths are Algebra 68 tokens, Geometry 69, Number Theory 65 and Combinatorics 113. Combinatorics is the outlier: 43 of its 69 problems are in the long tertile.

Mean Δ (n) by subfield and length tertile, AZR − base:

| subfield | short | medium | long | all |
|---|---|---|---|---:|
| Algebra | 0.232 (51) | 0.181 (48) | 0.106 (43) | 0.176 |
| Combinatorics | 0.153 (9) | 0.055 (17) | 0.065 (43) | 0.074 |
| Geometry | 0.122 (25) | 0.106 (26) | −0.009 (14) | 0.088 |
| Number Theory | 0.165 (28) | 0.116 (21) | 0.096 (13) | 0.134 |

The same table for AZR − AceCoder and AceCoder − base is in `followups/olympiad_subfield_by_length.csv`. The gain falls from short to long within every subfield, and Algebra is highest within every tertile.

The raw length gradient is largely a floor effect. Base accuracy is 0.30 on short problems and 0.11 on long ones.

Log-odds interaction with treatment, clustered by problem. "Alone" fits one term; "together" fits `algebra + short`:

| contrast | Algebra × treat, alone | Algebra × treat, together | short × treat, alone | short × treat, together |
|---|---|---|---|---|
| AZR − base | **0.24 [0.03, 0.45]** | **0.26 [0.04, 0.48]** | 0.09 [−0.13, 0.31] | 0.10 [−0.12, 0.32] |
| AZR − AceCoder | 0.15 [−0.01, 0.31] | 0.17 [−0.01, 0.34] | 0.16 [−0.01, 0.34] | 0.17 [−0.00, 0.35] |
| AceCoder − base | 0.09 [−0.06, 0.24] | 0.10 [−0.06, 0.25] | −0.07 [−0.23, 0.08] | −0.07 [−0.23, 0.08] |

- **Adding the other term barely moves either coefficient,** so "short" is not a proxy for Algebra, and the reverse doesn't hold either.
- **Against base,** the Algebra effect survives the log-odds scale and the length control. The short-problem effect doesn't: it was headroom.
- **Against AceCoder,** both effects are about +0.17 and borderline. With all four subfields plus `short`, the short term is 0.19 [0.01, 0.37]. A continuous log₂ length term shows nothing for any contrast.
- **Net:** the post-hoc "AZR gains on short Olympiad problems" holds at most against AceCoder, and weakly. "AZR gains on Olympiad Algebra" is the sturdier of the two.

### What changes in the conclusions

- **H1:** no change (not supported). The apparent 4+ step gain is headroom.
- **H3:** for MATH subjects, AceCoder's flatness is now shown to be precise. For OlympiadBench it is inconclusive, not supported. For step counts, no change.
- **H2:** the MATH result depends on the contrast. It holds against AceCoder after trimming the top wins, but not against base.
- **Template choice:** prefer MATH Number Theory and Precalculus, then Olympiad Algebra. C&P rests on a handful of problems.
