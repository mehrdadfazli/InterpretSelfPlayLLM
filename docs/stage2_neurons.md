# Stage 2: neuron-level localization inside the MLPs

Status (2026-11-26): done. 7B run job 3922016 (1 h 27 min on one A100-80GB; its twin 3922015 was
cancelled), AceCoder comparison job 3922230 (35 min); see `outputs/stage2/logs/jobs.txt`. The decision
rules were written before the run; the results follow them.

**In one paragraph.** AZR's margin gain at the decisive tokens is carried by a small, stable set of MLP
neurons, not by whole MLPs. On problems the ranking never saw:
- 16 neurons (0.17M parameters) carry 0.38 of the all-component effect, more than the best whole
  MLP (L18, 204M parameters: 0.30);
- 4,096 neurons (44M parameters, 0.7% of the non-embedding weights) carry 0.88, as much as the
  16-component set (2.65B: 0.90);
- putting the base's version of 2,048 of these neurons into AZR removes all of AZR's advantage (0.99).

Random neurons from the same layers do nothing (|share| ≤ 0.04 up to 4,096 neurons). The same neurons
carry the shift at inconsequential tokens and on CRUXEval code tokens. AceCoder moves the same neurons
in the same direction at about 30% of AZR's strength.

## Why

The component-level result is a depth band, not a circuit. The top-16 set is 13 of the 28 MLPs (every
MLP in layers 12–25 except L15) plus 3 heads. That is 2.65B of the 6.53B non-embedding weights (41%),
because one MLP (204M parameters) is as large as 222 heads. Some of its random controls at k ≥ 8 were
also nearly forced draws (see the caveat in [stage2.md](stage2.md) and "Component-level controls" below).
So the component analysis cannot say whether AZR's shift sits in a few units inside these MLPs or is
spread across all of them.

The natural next unit is the MLP neuron. One hidden unit n of layer l's MLP writes
a_n · W_down[:, n] to the residual stream and owns 3 × 3,584 = 10,752 parameters (its gate_proj and
up_proj rows and its down_proj column). The 13 MLPs hold 246,272 neurons and the model 530,432. AZR
was trained from the base, so neuron n of AZR and neuron n of the base are the same unit. That makes
cross-model neuron patching well defined. It also matches the granularity of MDA's units: our
attribution subspace is currently 41% of the weights, where MDA's unit is a single head.

## Questions and decision rules (fixed before the run)

1. **Concentration.** On problems not used to rank the neurons, how much of the all-component effect
   do the top-k neurons carry, against random neurons with the same count in each layer?
   - "Concentrated": the held-out top-k recovers ≥ 0.5 at k ≤ 4,096 neurons (44M parameters, 0.7% of
     the non-embedding weights) in both directions (sufficiency and necessity), and is above every
     random draw.
   - "Distributed within the band": the held-out curve stays within about 2× the random curve at every
     k. Neuron granularity then adds nothing over "the MLPs of layers 12–25".
   - Anything between is reported as is, with the curve.
2. **Specificity.** Do neurons ranked on decisive tokens carry the shift at decisive tokens more than
   at inconsequential ones (both continuation branches correct) or both-wrong ones, compared with
   neurons ranked on those token sets? The component maps were identical across these token sets
   ([stage2.md](stage2.md), "Specificity within the traces"). This is the finer test that paragraph
   asked for.
3. **Code-to-math reuse.** Do neurons ranked on math decisive tokens recover AZR's shift on CRUXEval
   decisive tokens as well as neurons ranked on CRUXEval tokens (held-out), and the reverse? We also
   report how often the top-k lists overlap, against the overlap expected for random lists with the
   same count in each layer. At the component level, overlap was expected from the shared depth band
   alone.
4. **AZR-specific or shared with code RL** (written while the AceCoder job ran, before its results).
   How much of AZR's held-out effect at its top-k neurons does AceCoder's version of the same neurons
   reproduce? Compare that ratio with the all-component ratio (AceCoder moves the base's margin at
   AZR's token by 0.34 vs 1.35 for AZR, about 0.25). About 0.25 means the same neurons at AceCoder's
   lower strength, as at the component level. Much lower means AZR-specific neurons. We also report
   the overlap of AceCoder's own top neurons with AZR's, against the per-layer null.

## Results (2026-11-26)

All numbers are on the 126 decisive tokens (95 problems), in the margin metric, as a share of the
all-component patch in the same run. "Held-out" means the neurons were ranked on the other half of
the problems. Brackets are 95% problem-bootstrap CIs. Tables:
`outputs/stage2/analysis/neurons_base_from_azr_decisive_*.csv`. Figure: `paper/fig_neurons.pdf`.

**Checks.**
- The 13 MLPs patched as 246,272 neurons plus the 3 heads give exactly the component result in all
  three runs (0.898 / 0.972 / 0.863).
- AtP matches actual patching. Per-layer sums vs single-MLP patches: Pearson 0.999 (n = 28). The 32 top
  single neurons: Pearson 0.986 (Spearman 0.94). The 32 most negative: 0.999. For example, L18.N5037
  has AtP 11.79 and an actual effect of 11.79, in summed logit difference over the decisive tokens; the
  all-component total is 179.
- The ranking is stable. The two halves' top-256 lists share 178 neurons (70%), where random lists with
  the same counts per layer would share 0.2. Top-1,024: 604 (59%). Top-4,096: 2,304 (56%).

**1. Concentration: concentrated** (rule 1 met at k = 64 for sufficiency and k = 32 for necessity).

| top-k neurons | parameters | share of non-embedding weights | sufficiency, held-out | necessity, held-out | random, same layers (sufficiency) |
|---|---|---|---|---|---|
| 16 | 0.17M | 0.003% | 0.38 [0.34, 0.42] | 0.47 [0.42, 0.51] | 0.00 |
| 64 | 0.69M | 0.01% | 0.56 [0.51, 0.60] | 0.68 [0.64, 0.73] | 0.00 |
| 256 | 2.8M | 0.04% | 0.69 [0.64, 0.73] | 0.85 [0.79, 0.90] | 0.00 |
| 1,024 | 11.0M | 0.17% | 0.77 [0.72, 0.82] | 0.93 [0.87, 0.98] | −0.01 |
| 4,096 | 44.0M | 0.67% | 0.88 [0.83, 0.93] | 1.04 [0.98, 1.09] | −0.04 |
| 16,384 | 176M | 2.7% | 0.97 [0.92, 1.02] | 1.12 [1.07, 1.17] | −0.30 |
| *components:* L18.MLP | 204M | 3.1% | 0.30 (in-sample) | 0.34 | |
| *components:* top-16 | 2.65B | 41% | 0.90 (in-sample) | 0.97 | |

- The top-k set beats all 20 random draws at every k (p = 1/21, the floor).
- With the 3 heads added (ranking from all problems, so in-sample), 1,024 neurons (13.8M parameters)
  give 0.87 / 0.97, the same as the 16 components at 0.5% of their parameters.
- Shares above 1 at large k come from the signed ranking, which leaves out neurons that hurt.
- Random draws turn negative at large k: −0.30 at 16,384 neurons and −1.6 at 65,536 (cause not
  checked).
- The readout-free baseline (largest contribution change) is weak: 0.13 at 1,024 and 0.34 at 4,096.
  The neurons that matter are not the ones that changed most; the readout direction matters.
- The top 16 neurons, in order:
  L18.N5037, L19.N17493, L13.N18212, L23.N13210, L22.N17559, L18.N386, L24.N15250, L10.N8851,
  L19.N7542, L25.N10157, L23.N1727, L18.N11414, L20.N3243, L14.N744, L17.N3721, L14.N18924.
  Patched alone, each moves the summed logit difference by 4–12 (2–7% of the total).
- The top 1,024 are spread over all layers, most in L17 (148), L27 (88), L16 and L18 (74 each), L15
  and L19 (53), L26 (49) and L12 (48). So the component-level "depth band" is a sparse neuron set
  peaking at L15–L19. It also includes neurons in L27, although the L27 MLP as a whole hurts (−0.63).

**2. Specificity: no decisive-specific neuron set.**
- Held-out, sufficiency, k = 1,024: neurons ranked on decisive / inconsequential / both-wrong tokens
  recover 0.77 / 0.73 / 0.77 at decisive tokens, and 0.67 / 0.67 / 0.69 at inconsequential tokens.
- The decisive-ranked and inconsequential-ranked top-256 share 172 neurons (67%). The two halves of
  the decisive ranking share 178.
- The decisive ranking has a small edge on its own tokens: 0.88 vs 0.81 at k = 4,096.
- So the same small set of neurons carries AZR's next-token preference shift at every candidate token,
  not a mechanism selected by outcome. This is the component-level finding at neuron resolution.

**3. Code-to-math reuse: math- and code-ranked neurons are nearly interchangeable.**
- On math tokens (sufficiency): math-ranked (held-out) 0.77 vs CRUXEval-ranked 0.68 at k = 1,024;
  0.88 vs 0.77 at 4,096.
- On CRUXEval tokens: CRUXEval-ranked (held-out) 0.57 vs math-ranked 0.57 at k = 1,024; 0.70 vs 0.66
  at 4,096.
- The math and code top-256 share 132 neurons (52%). That is close to the agreement between two halves
  of the code data (141, 55%), against 0.2 for random lists with the same counts per layer.
- AZR's code-token shift is less concentrated (0.57 at k = 1,024 vs 0.77 on math) and leans more on the
  three heads (0.30 vs 0.41 of the effect).
- Caveat: shared neurons are not yet a shared computation. Given result 2, what is shared is the
  general preference shift.

**4. AceCoder: same neurons, about 30% of the strength** (`neurons_base_from_acecoder_decisive_vs_azr*.csv`).
- At AZR's top-k neurons, AceCoder's version reproduces 0.27–0.31 of AZR's held-out effect, at every k
  from 16 to 65,536 (k = 1,024: 0.31 [0.26, 0.35]).
- AceCoder's all-component patch gives 0.25 [0.20, 0.31] of AZR's.
- AceCoder's 16 AZR-top neurons alone give 0.11 of AZR's effect, 45% of AceCoder's whole effect.
- AceCoder's own top-256 shares 97 neurons (38%) with AZR's, against 0.2 for random lists with the same
  counts per layer. The two AtP maps correlate at 0.63 over all 530k neurons.
- So "shared locus, AZR-specific magnitude" holds at the neuron level too.

## Method

- **Neuron patch** (`src/stage2/patching.py`, `PatchSet`). The target's MLP output at layer l becomes
  W_down,tgt (a_tgt with a_n = 0 for patched n) + W_down,src[:, N] a_src[N], at all positions; a_src
  comes from a clean source run on the same tokens. Patching every neuron of a layer equals patching
  that layer's MLP (tested). Neuron and component patches can share a batch row.
- **Ranking by attribution patching (AtP)** (`src/stage2/neurons.py`). With g_t the gradient of the
  summed logit difference l[y_t] − l[b_t] over a token set, taken with respect to layer l's MLP output
  on the target's clean run:
  s_n = Σ_t [a_src,t,n (g_t · W_down,src[:, n]) − a_tgt,t,n (g_t · W_down,tgt[:, n])].
  That is one forward and one backward pass per problem and token set for all 530k neurons. AtP is a
  first-order estimate: in fp64 its error falls as ε² for a source ε away from the target (tested). It
  only ranks neurons. Every reported effect comes from actual patching.
  - A readout-free baseline ranks neurons by the size of their contribution change,
    Σ_t ‖a_src,n w_src,n − a_tgt,n w_tgt,n‖ (`dnorm`).
- **Cross-fitting.** Picking the top of 530k noisy scores and measuring on the same tokens would
  inflate recovery: on the toy integration data, in-sample top-16 gave 0.69 and held-out 0.08. The 95
  math problems are split into two halves, balanced within benchmark (seed 0). Rankings come from each
  half, and each half's top-k is patched on the other half. Code rankings on math tokens, and math
  rankings on code tokens, are out of sample as they are.
- **Controls.**
  - Random neurons with the same count in each layer as the top-k set, disjoint from it (20 draws per
    k for the math ranking, 10 for the code ranking).
  - The control is dropped at any k where a layer would need more than half its neurons, so the
    forced-draw problem of the component controls cannot recur.
- **Reference sets in the same run.**
  - `all` (812 components): the denominator.
  - `mlps`: all 28 MLPs.
  - `comp_top16`: the component result.
  - `mlp13_neurons+heads3`: must equal `comp_top16`, a live check of the neuron patch on the 7B.
  - `heads3`: the three heads alone.
  - top-k neurons + the 3 heads.
- **Size grid.** k = 16, 32, …, 65,536 (13 sizes), reported with parameter counts (k × 10,752).
- **Checking AtP against actual patching.**
  - The 32 best neurons, 32 random neurons from the same layers and the 32 most negative, each patched
    alone.
  - Per-layer AtP sums against the actual single-MLP effects of the 812-component sweep.

## Runs

`sbatch --job-name=s2nrn --export=ALL,STAGE=neurons slurm/stage2.slurm` runs everything in order
(1 h 27 min on one A100-80GB: AtP scores 3 min, sets 1 min, the three patch runs the rest):

| step | script | output |
|---|---|---|
| AtP scores, math (95 problems; decisive / both-correct / both-wrong tokens) | `stage2_neuron_scores.py --source azr` | `outputs/stage2/neurons/base_from_azr/decisive/scores/` |
| AtP scores, CRUXEval (45 problems) | same, `--tag _code` + code div/traces | `outputs/stage2/neurons/base_from_azr_code/decisive/scores/` |
| rankings, halves, sets (≈770 sets) | `stage2_neuron_sets.py --code-tag _code` | `.../base_from_azr/decisive/sets/{neuron_sets.npz, .manifest.json, halves.json, rankings.npz}` |
| patch, sufficiency (AZR → base), math | `stage2_patch.py --source azr --mode sets --sets <npz>` | `outputs/stage2/base_from_azr/decisive/neuron_sets/` |
| patch, necessity (base → AZR), math | `stage2_patch.py --target azr --source base ...` | `outputs/stage2/azr_from_base/decisive/neuron_sets/` |
| patch, sufficiency, CRUXEval | same + code div/traces, `--tag _code` | `outputs/stage2/base_from_azr_code/decisive/neuron_sets/` |
| analysis (CPU) | `stage2_neuron_analyze.py --code-tag _code` | `outputs/stage2/analysis/neurons_base_from_azr_decisive_*.csv` |
| figure (CPU) | `python scripts/stage2_figures.py` | `paper/fig_neurons.pdf` (made once the curves exist) |
| AceCoder: AtP scores + AZR's sets patched from AceCoder (`STAGE=neurons_ace`) | `stage2_neuron_scores.py --source acecoder`, `stage2_patch.py --source acecoder --sets <npz>` | `outputs/stage2/neurons/base_from_acecoder/...`, `outputs/stage2/base_from_acecoder/decisive/neuron_sets/` |
| AceCoder comparison (CPU) | `stage2_neuron_acecoder.py` | `outputs/stage2/analysis/neurons_base_from_acecoder_decisive_vs_azr{,_overlap}.csv` |

Analysis tables:
- `_sets.csv.gz`: every set × run × token set, with recovery, bootstrap CI and parameter count
  (gzipped; `pd.read_csv` reads it directly).
- `_curves.csv`: per ranking and k, in-sample vs held-out recovery against the random draws.
- `_transfer.csv`: ranked-on × evaluated-on recovery at k = 256 … 16,384.
- `_overlap.csv`: top-k overlap against the per-layer null.
- `_atp_check.csv`: AtP vs actual patching.
- `_layers.csv`: where the top neurons sit.

Scores, sets and patch runs stay on /scratch (git-ignored); the analysis CSVs are small and tracked.

Tests:
- `tests/test_neurons.py`: neuron patch identities, AtP vs actual patching in fp64, set helpers.
- `tests/test_neuron_pipeline.py`: all seven steps on two tiny saved models and fake traces, CPU,
  about 2.5 min. Device and output root come from `STAGE2_DEVICE` / `STAGE2_OUTPUT_DIR`; the defaults
  are the real ones.

## Component-level controls (fixed alongside)

`stage2.analysis.control_diagnostics` checks each random control of a top-k set file:
- distinct sets and distinct MLP subsets drawn
- draws that contain L27.MLP (alone −0.63)
- whether the ±2-layer band had to widen
- the p-value floor over distinct sets

For the 7B math file, the usable controls are any-layer (`randkind`) at k ≤ 8 and ±2 layers
(`randband`) at k ≤ 4:

| k | randkind: distinct MLP subsets / with L27 | randband: distinct MLP subsets / with L27 | usable |
|---|---|---|---|
| 1 | 27 / 3 | 4 / 0 (p floor 0.20) | both |
| 2 | 89 / 13 | 6 / 0 (p floor 0.14) | both |
| 4 | 99 / 20 | 14 / 0 (p floor 0.07) | both |
| 8 | 100 / 30 | 3 / 51 (band widened) | randkind only |
| 16 | 62 / 94 | 1 / 100 | neither |

Selection bias at the component level is small. Ranking the 812 components on each half of the 95
problems gives top-16 sets that share 15 of 16 members with the full-data top-16; half 1 swaps in
L19.H4, half 2 swaps in L15.MLP, and the two halves share 14. The 16-component result is therefore not
an artifact of selecting and measuring on the same problems. Its limit is size, not selection.

`stage2_make_sets.py` now writes these diagnostics and warns when it builds a set file; its draws are
unchanged (byte-identical to the committed file). `stage2_topk_analyze.py` adds them as columns to
`{base_from_azr,azr_from_base}_decisive_controls.csv` (all earlier numbers unchanged).
`paper/fig_topk.pdf` now draws only the usable bands.

## Next

The result makes a much smaller attribution unit possible. The MDA-style score can be restricted to
1,024–4,096 neurons (their gate/up rows and down columns: 11–44M parameters, 0.2–0.7% of the weights)
instead of 41% of the weights; MDA's unit is one head. Then re-score the logged samples on a few
intervals (k = 80, 120) and rerun the counterfactual retraining with only those parameters trainable.

What this needs:
- index slices in `src/stage2/attribution.py` (`ParamSlice` takes contiguous ranges today);
- a gradient mask in `stage2_counterfactual.py`, so only the selected rows and columns train.

The dynamics tool could also track these neurons' patching effect across the re-run checkpoints.
