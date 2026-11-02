# Task: Skill analysis, i.e. which problems AZR gains on (CPU only)

## Goal

Characterize the problems where AZR outperforms base and AceCoder. The proposal promises "subject, difficulty, and calculation-step analyses" of AZR's wins. The results will also guide template choice for the matched code/word pairs later.

This is **exploratory and descriptive**. It runs on CPU over existing outputs only, and can run in parallel with Step 3.

## Scope and data

- **Problems:** the **discovery split only** (`outputs/stage1/splits/discovery.jsonl`, 1,383 problems). **Do not load or analyze held-out problems** or the held-out parts of the greedy Step 1 runs.
- **Samples:** `outputs/stage1/samples_qwenboxed/<model>/results.jsonl` (16 samples per problem per model), graded with the harness grades already stored there.
- **Three contrasts**, each reported separately:
  - **AZR − base:** what self-play added overall;
  - **AZR − AceCoder:** what self-play adds beyond curated code RL (main interest);
  - **AceCoder − base:** a reference for what code RL in general adds.
- Use **every** discovery problem, not just the 152 selected ones. Thresholded "win sets" are a secondary analysis only.

## Step 0: Write the hypotheses down BEFORE any analysis

Create `reports/skill_hypotheses.md` with the text below **verbatim**. Commit it to git, and record the commit hash in the report before running any analysis code.

> **H1 (deduction → multi-step execution).** AZR's gains over base and over AceCoder increase with the number of calculation steps in GSM8K reference solutions.
> **H2 (abduction → search / casework).** In MATH-500, gains are larger in Number Theory and Counting & Probability than in Geometry. In OlympiadBench, they are larger in number theory and combinatorics subfields than in geometry.
> **H3 (AceCoder contrast).** AceCoder − base gains are flatter across subjects and step counts than AZR − base gains.
> **H4 (code-style reasoning).** AZR writes code-like reasoning in math solutions more often than base and AceCoder, and problems AZR wins are enriched for such outputs.

## Step 1: Build a per-problem table

Write `outputs/stage1/skill/problem_features.parquet`, one row per discovery problem.

**Outcome columns:**
- `problem_id`, `benchmark`;
- `phat_base`, `phat_acecoder`, `phat_azr`;
- `delta_base` = azr − base, `delta_ace` = azr − acecoder, `delta_acebase` = acecoder − base.

**Metadata columns.** Inspect each dataset's fields and report what exists before using it:
- **MATH-500:** `subject` (7 types) and `level` (1–5).
- **OlympiadBench:** subfield / category, `answer_type`, and anything similar that exists. If a field is missing, say so; don't invent labels.
- **Minerva:** subject or course field if present. Also `answer_has_units`: the gold answer contains a unit.
- **GSM8K:**
  - `n_calc_steps`: the number of `<<…>>` calculator annotations in the reference solution;
  - `max_number`: the largest number in the question;
  - `n_numbers`: the count of numbers in the question.

**Computed for all benchmarks:**
- `answer_type`, from the gold answer: integer / decimal / fraction / expression (contains a variable or LaTeX op) / tuple-or-set / interval / text;
- `problem_len_tokens`.

**Behavioral columns** (from the samples, per model):
- `code_use_rate_<model>`: the share of the 16 outputs flagged as **code-like reasoning**. The flag is any of:
  - a fenced code block;
  - `def `, `print(`, `return `, `for … in range`, `while `;
  - **three or more** lines matching `^\s*[A-Za-z_]\w*\s*=\s*.+$` (program-style assignments).

  Unit-test the detector on 5 positive and 5 negative hand-written examples. Then show 10 random flagged and 10 unflagged AZR outputs in the report, to check it by eye.
- `mean_len_<model>`, `trunc_rate_<model>`, `noans_rate_<model>`.

## Step 2: Analyses

Do each analysis for all three contrasts, per benchmark. Pool across benchmarks only where noted.

**A. Mean Δ by category.**
- **Categories:** MATH-500 subject; MATH-500 level; OlympiadBench subfield; Minerva subject (if available); `answer_type`; problem-length tertiles.
- **Report:** n, mean Δ, and a 95% bootstrap CI (10,000 resamples over problems), as tables plus forest plots.

**B. Control for difficulty.** Raw Δ is capped by 1 − p̂ of the weaker model, so harder categories can look better by construction.
- **Model:** a sample-level logistic regression per benchmark, `correct ~ model * category + C(level)` (level where available), with standard errors clustered by problem.
- **Report:** the model × category interaction terms (log-odds gain per category) with CIs.
- **Covariates:** don't add p̂_base as a covariate. It is computed from the same samples and causes regression-to-the-mean artifacts.
- **Also:** a MATH-500 subject × level table of mean Δ, with n per cell.

**C. Win-set enrichment** (secondary).
- **Win sets:**
  - AZR beats base: `delta_base ≥ 0.375`;
  - AZR beats AceCoder: `delta_ace ≥ 0.375`;
  - AceCoder beats base: `delta_acebase ≥ 0.375`.
- **Test:** for each category, a Fisher exact test of win-set share in that category vs. the rest of the same benchmark.
- **Correction:** Benjamini–Hochberg within each contrast.
- **Report:** counts, odds ratios, q-values. Flag cells with fewer than 5 wins as underpowered.

**D. GSM8K calculation steps (H1).**
- **Data:** mean Δ by `n_calc_steps`, binned as 1, 2, 3, 4, 5+, with CIs.
- **Statistics:** Spearman ρ between `n_calc_steps` and Δ, plus the logistic model `correct ~ model * n_calc_steps` clustered by problem.
- **Same analysis for** `max_number` (tertiles) and `n_numbers`.

**E. Code-style reasoning (H4).**
- **Rates:** code-use rate per model per benchmark.
- **Within AZR:** on problems where AZR has both flagged and unflagged samples, compare accuracy of flagged vs. unflagged samples. This is a paired, within-problem comparison.
- **Enrichment:** AZR's mean code-use rate on AZR-win problems vs. other problems (both win sets).

**F. Failure profile on wins.** On problems where AZR beats base (and beats AceCoder), give the loser's split of `wrong` / `truncated` / `no_answer`, and its mean length vs. AZR's.

## Step 3: Hypothesis scorecard

For each of H1–H4, give a verdict:
- **supported:** the predicted direction holds and the CI or test excludes no effect;
- **not supported:** the opposite direction holds, or there is no effect with reasonable precision;
- **inconclusive:** the CI is wide.

Cite the specific numbers behind each verdict. List any **unplanned patterns** separately, marked as post-hoc.

## Deliverables

- `reports/skill_hypotheses.md`: committed first, hash recorded.
- `outputs/stage1/skill/`: `problem_features.parquet`, all tables as CSV, figures as PNG.
- `reports/skill_analysis.ipynb`: all analyses, re-runnable top to bottom.
- `reports/skill_analysis.md`, about 2 pages:
  - data available per benchmark (which metadata fields exist);
  - the main tables and forest plots;
  - the hypothesis scorecard;
  - post-hoc observations;
  - caveats: small n per category, exploratory, discovery split only.

**Don't change** any Stage 1 outputs or `stage1_summary.md`. **STOP** after the report.
