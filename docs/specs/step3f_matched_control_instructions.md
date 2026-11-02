# Step 3f: Greedy matched control for divergence tokens

## Why

A token is currently "confirmed" when the base, continuing greedily from **its own** preferred token, ends with a wrong answer. We never checked what the base does when it continues from **AZR's** token. On these problems the base often fails anyway, so some confirmed tokens may not be decisive. This step adds the missing comparison.

## Do

1. **Second continuation.** For each of the **1,044 candidates** in `outputs/stage1/divergence_tokens.parquet`, continue the **base greedily** from `prompt + y_<t + y_t`, where y_t is AZR's own token at position t.
2. **Settings, identical to 3d:**
   - vLLM greedy decoding with prefix caching;
   - stop IDs `[151645, 151643]` plus the harness stop strings;
   - total output (forced prefix + continuation) capped at 8,192 tokens;
   - harness grading and failure labels.

   If y_t is itself a stop token or contains a stop string, grade the prefix as is with no generation, same as 3d.
3. **Save** in new columns: `azr_branch_label`, `azr_branch_answer`, `azr_branch_tokens`, `azr_branch_stop_reason`. Keep the existing `continuation_label` (the base branch) unchanged.
4. **Decisive tokens.** Add `decisive` = (`azr_branch_label == "correct"`) AND (`continuation_label == "wrong"`).
5. **Cost.** No pilot needed, since this mirrors 3d (about 0.5 A100-hours). Stop and report if it is projected to exceed 2 A100-hours.

## Report

Add a `## Step 3f: Matched control` section to the Step 3 report with:

- **Outcome table:** AZR branch (correct / wrong / truncated / no answer) × base branch (same four), pooled and per benchmark.
- **Counts:**
  - number of decisive tokens;
  - number of problems with at least one decisive token, per benchmark;
  - decisive tokens per problem (distribution).
- **Agreement with the old flag:** of the 258 confirmed tokens, how many are decisive, and what the AZR branch did on the rest.
- **Token pairs:** the decisive rate for the top 10 token pairs among confirmed tokens. Highlight ` \(`→` $` and ` determine`→` find`/` solve`.
- **Statistics:** the 3e statistics (position, segment, token types, top pairs, margins, AceCoder agreement) recomputed for decisive tokens. Show them side by side with the confirmed-token numbers.
- **Reverse cases:** how often the AZR branch ends wrong while the base branch ends correct (AZR's token *hurts*).

Write the updated `divergence_tokens.parquet` (with the new columns), the tables to `outputs/stage1/step3/`, and figures to `reports/figures/step3f_*.png`.

**STOP** after the report. Patching needs separate instructions.
