# Task: Follow-ups to the skill analysis (CPU only)

## Context

`reports/skill_analysis.md` is done. These follow-ups check four of its conclusions more carefully. Same rules as before:

- **Data:** the discovery split only, and the existing `qwen-boxed` samples with their harness grades.
- **No generation, no held-out data.**
- **Reuse** `outputs/stage1/skill/problem_features.parquet` and `src/stage1/skill.py`.
- **Label everything here as post-hoc** (not pre-registered).

Abbreviations:
- **p̂** = a model's accuracy on one problem over its 16 samples;
- **Δ** = the difference in p̂ between two models;
- **"vs base"** = AZR − base; **"vs AceCoder"** = AZR − AceCoder.

---

## Follow-up 1: GSM8K calculation steps, in more detail

**Why:**
- The report says AZR's gain doesn't grow with steps.
- But the bins differ significantly (Wald p = 0.033), and problems with 4+ steps show a larger gain vs base (about 0.094) than problems with 1–3 steps (about 0.065).
- We want to know whether this is a real effect, or just the base having more room to fail on longer problems.

**Do:**

1. **Drop** the 9 GSM8K problems with 0 calculation steps.
2. **Per-bin table.** Bins: 1, 2, 3, 4, 5, 6, 7, 8+. Per bin, give:
   - n (number of problems);
   - mean p̂ for base, AceCoder and AZR;
   - mean Δ vs base and vs AceCoder, with 95% bootstrap CIs (10,000 resamples over problems);
   - the share of problems with Δ vs base exactly 0;
   - the share of problems where the base solves all 16 samples (p̂_base = 1).

   If a bin has fewer than 15 problems, merge it into the next lower bin and say so.
3. **Plot** mean p̂ of all three models against steps, with CIs, on one figure.
4. **Compare two groups, 1–3 steps vs 4+ steps,** for both contrasts:
   - **Raw scale:** the difference in mean Δ with a bootstrap CI.
   - **Log-odds scale:** a sample-level logistic regression `correct ~ model * group`, with standard errors clustered by problem. Report the `model × group` coefficient and its CI.
5. **Repeat step 4 on two subsets:**
   - problems where the base does **not** solve all 16 samples (p̂_base < 1);
   - problems where neither model is at 0 or 1, i.e. both 0 < p̂ < 1 (for the pair being compared).

**How to read it.** If the gap at 4+ shows up on the raw scale but not on the log-odds scale, it's explained by headroom: the base's accuracy drops on longer problems, which leaves more room to gain. If it survives on the log-odds scale and on the subsets, it's a real step effect.

**Output:** `outputs/stage1/skill/followup1_gsm8k_steps.csv` plus the figure.

---

## Follow-up 2: Is AceCoder's uniformity real or just low power?

**Why:**
- The report says AceCoder's gain over the base is the same across MATH-500 subjects (Wald p = 0.96), while AZR's isn't.
- But AceCoder's gains are smaller overall, so a test of "all subjects equal" has less power to find differences.
- We need to see whether the per-subject estimates are *tight and similar*, or *wide and uninformative*.

**Do:**

1. **Per-subject gains** for MATH-500, all three contrasts (AceCoder − base, AZR − base, AZR − AceCoder):
   - the log-odds gain with its 95% CI, from the clustered logistic model already used (with level fixed effects).
2. **Forest plot:** one panel per contrast, the 7 subjects as rows, the same x-axis range in every panel.
3. **Spread, compared directly:**
   - the SD across subjects of the log-odds gains, for each contrast;
   - a bootstrap CI over problems for (SD of AZR − base) minus (SD of AceCoder − base).
4. **Joint model.** One sample-level logistic model on MATH-500 with all three models:
   - `correct ~ model * subject + C(level)`, with standard errors clustered by problem, base as the reference model;
   - report the joint Wald test that **AceCoder's** subject interactions are all zero;
   - report the same for **AZR's** subject interactions **after accounting for AceCoder's**. Concretely, test that (AZR × subject − AceCoder × subject) is equal across subjects.

**How to read it.** The claim "code RL gives a uniform lift; self-play adds subject-specific gains" holds if:
- AceCoder's per-subject CIs are reasonably narrow and overlap a common value; and
- the AZR-beyond-AceCoder subject test is significant.

**Output:** `outputs/stage1/skill/followup2_subject_uniformity.csv` plus the forest plot.

---

## Follow-up 3: Is the Precalculus result driven by a few problems?

**Why:** Precalculus has the largest gain (+0.29 vs base, +0.18 vs AceCoder) but only 23 problems.

**Do (both contrasts, vs base and vs AceCoder):**

1. **Wins:** how many of the 23 Precalculus problems have Δ ≥ 0.375. List their problem IDs and Δ values.
2. **Leave one out:** remove each Precalculus problem one at a time and recompute the subject mean Δ. Report the minimum and maximum of these 23 values.
3. **Drop the top three:** report the mean Δ with the 3 largest-Δ problems removed.
4. **Same for the other subjects:** repeat steps 1–3 for Number Theory and Counting & Probability.

**How to read it.** If the subject's rank among the 7 subjects holds when the top three problems are dropped, the result is robust. If it falls to the middle, a few problems drive it.

**Output:** `outputs/stage1/skill/followup3_precalc_robustness.csv`.

---

## Follow-up 4: OlympiadBench, short problems vs Algebra

**Why:** AZR's OlympiadBench gains concentrate in the Algebra subfield **and** in short problems. These may be the same effect: Algebra problems may simply be shorter.

**Do:**

1. **Crosstab** of subfield (Algebra / Combinatorics / Geometry / Number Theory) × problem-length tertile. Use the tertile cut points already used in the report. Per cell, give:
   - n;
   - mean Δ vs base and vs AceCoder, with bootstrap CIs. Flag cells with n < 10.
2. **Logistic model:** `correct ~ model * (subfield + length_tertile)`, with standard errors clustered by problem, for each contrast. Report whether the length effect remains after accounting for subfield, and the reverse.

**How to read it.**
- **Length effect disappears** once subfield is in the model → it was just Algebra.
- **It remains** → short problems matter on their own.

**Output:** `outputs/stage1/skill/followup4_olympiad_length_subfield.csv`.

---

## Report

Add a section `## Follow-ups (post-hoc)` to the end of `reports/skill_analysis.md`, with one short subsection per follow-up. Each subsection has:

- the main table or figure link;
- a one-sentence answer to its "How to read it" question.

Don't change the earlier sections or the hypothesis scorecard. **STOP** after the report.
