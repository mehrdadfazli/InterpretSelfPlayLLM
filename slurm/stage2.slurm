#!/bin/bash
#SBATCH --job-name=s2
#SBATCH --partition=contrib-gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=outputs/stage2/logs/%x_%j.out

# Submit from the repo root with --export=ALL,STAGE=<stage>[,EXTRA="..."]
#   sanity_azr   sets=sanity, source AZR (none / all / heads / mlps / 28 layer blocks)
#   sweep_azr    812 single components, source AZR
#   sanity_ace   sets=sanity, source AceCoder
#   sweep_ace    812 single components, source AceCoder
#   azr_both / ace_both   sanity sets, then the sweep, in one job
#   sampled      D5 sampled token effect (k = 8 per branch) on the 314 confirmed + reverse tokens
#   code_sample  step 3: CRUXEval o/i sampling, 16 per prompt (MODELS="base azr acecoder")
#   code_div     step 3: select, traces, margins, continuations, assemble code divergence tokens
#   code_patch   step 3: sanity sets + 812-component sweep (AZR -> base) on the code divergence tokens
#   sample_model Stage 1 discovery sampling (16 per problem) for MODEL=<name> (e.g. base3b, azr3b)
#   div3b        3B pair: select, traces, margins, continuations, assemble (after sample_model base3b/azr3b)
#   patch3b      3B pair: sanity sets + 612-component sweep, azr3b -> base3b
#   dynamics     step 4: internals + accuracy for base, released AZR and re-run checkpoints (EXTRA="--ckpt-dir ...")
#   patch        free-form: python scripts/stage2_patch.py $EXTRA
#   code_sample_one  CRUXEval sampling for one model: MODEL=<name|path> ROLE=<base|azr> [SPLIT=heldout] [TAG=_3b_full]
#   code_div_pair    code divergence pipeline for one pair: TAG=<suffix> PAIR="base=base3b,azr=/path/to/ckpt"
#   localize     sanity sets + sweep, then stage2_analyze.py and stage2_make_sets.py (top-k sets):
#                TARGET SOURCE DIV TRACES TAG CHECK_COLS (e.g. m_base,m_azr) [SCOPE=decisive] [TOKENS=decisive]
#   attribution  python scripts/stage2_attribution.py $EXTRA
#   neurons      neuron-level localization, AZR -> base: AtP scores (math + CRUXEval tokens), neuron sets,
#                patch runs (math sufficiency, math necessity, CRUXEval sufficiency), analysis
#   neurons_ace  AceCoder as source at the neuron level (after `neurons` made the sets): AtP scores
#                acecoder -> base on math tokens, and AZR's neuron sets patched from AceCoder into base
set -euo pipefail
: "${STAGE:?}"
cd "$SLURM_SUBMIT_DIR"
source env.sh
mkdir -p outputs/stage2/logs
exec 9>"outputs/stage2/${STAGE}_${SLURM_JOB_NAME}.lock"
flock -n 9 || { echo "Another stage2 ${STAGE}/${SLURM_JOB_NAME} job holds the lock; exiting."; exit 0; }
nvidia-smi --query-gpu=name,memory.total --format=csv
case "$STAGE" in
  sanity_azr) python scripts/stage2_patch.py --source azr --mode sets --sets sanity ${EXTRA:-} ;;
  sweep_azr)  python scripts/stage2_patch.py --source azr --mode sweep ${EXTRA:-} ;;
  azr_both)   python scripts/stage2_patch.py --source azr --mode sets --sets sanity
              python scripts/stage2_patch.py --source azr --mode sweep ;;
  ace_both)   python scripts/stage2_patch.py --source acecoder --mode sets --sets sanity
              python scripts/stage2_patch.py --source acecoder --mode sweep ;;
  sanity_ace) python scripts/stage2_patch.py --source acecoder --mode sets --sets sanity ${EXTRA:-} ;;
  sweep_ace)  python scripts/stage2_patch.py --source acecoder --mode sweep ${EXTRA:-} ;;
  sampled)    python scripts/stage2_sampled_effect.py ${EXTRA:-} ;;
  code_sample) for m in ${MODELS:-base azr acecoder}; do python scripts/stage2_code_sample.py --model "$m"; done ;;
  code_patch) C="--div outputs/stage2/code/code_divergence.parquet --traces outputs/stage2/code/code_traces.jsonl --tag _code"
              python scripts/stage2_patch.py --source azr --mode sets --sets sanity $C
              python scripts/stage2_patch.py --source azr --mode sweep $C ;;
  sample_model) python scripts/run_stage1_generation.py --mode sample --model "${MODEL:?}" --input outputs/stage1/splits/discovery.jsonl ;;
  div3b)      for s in select traces margins continuations assemble; do
                python scripts/stage2_math_divergence.py --base base3b --azr azr3b --tag math3b --step "$s"; done ;;
  patch3b)    C="--target base3b --source azr3b --div outputs/stage2/math3b/divergence.parquet --traces outputs/stage2/math3b/traces.jsonl"
              python scripts/stage2_patch.py --mode sets --sets sanity $C
              python scripts/stage2_patch.py --mode sweep $C ;;
  dynamics)   python scripts/stage2_dynamics.py --part internals ${EXTRA:-}
              python scripts/stage2_dynamics.py --part accuracy ${EXTRA:-} ;;
  code_div)   for s in select traces margins continuations assemble; do
                python scripts/stage2_code_divergence.py --step "$s"; done ;;
  patch)      python scripts/stage2_patch.py ${EXTRA:?} ;;
  code_sample_one) python scripts/stage2_code_sample.py --model "${MODEL:?}" --role "${ROLE:?}" \
                     --split "${SPLIT:-discovery}" --tag "${TAG:-}" ;;
  code_div_pair) for s in select traces margins continuations assemble; do
                   python scripts/stage2_code_divergence.py --tag "${TAG:?}" --models "${PAIR:?}" --step "$s"; done ;;
  localize)   SC="${SCOPE:-decisive}"; TK="${TOKENS:-decisive}"
              C="--target ${TARGET:?} --source ${SOURCE:?} --div ${DIV:?} --traces ${TRACES:?} --tag ${TAG:?} --scope $SC"
              python scripts/stage2_patch.py --mode sets --sets sanity $C
              python scripts/stage2_patch.py --mode sweep $C
              L=$(basename "$SOURCE")  # stage2_patch.py names the folder <target>_from_<basename(source)><tag>
              python scripts/stage2_analyze.py --target "$TARGET" --source "$L" --tag "$TAG" --scope "$SC" \
                --div "$DIV" --check-cols "${CHECK_COLS:?}" --main-tokens "$TK"
              python scripts/stage2_make_sets.py --target "$TARGET" --source "$L" --tag "$TAG" --scope "$SC" --tokens "$TK" ;;
  attribution) python scripts/stage2_attribution.py ${EXTRA:?} ;;
  neurons)    C="--div outputs/stage2/code/code_divergence.parquet --traces outputs/stage2/code/code_traces.jsonl --tag _code"
              N=outputs/stage2/neurons/base_from_azr/decisive/sets/neuron_sets.npz
              python scripts/stage2_neuron_scores.py --source azr
              python scripts/stage2_neuron_scores.py --source azr $C
              python scripts/stage2_neuron_sets.py --code-tag _code
              python scripts/stage2_patch.py --source azr --mode sets --sets $N
              python scripts/stage2_patch.py --target azr --source base --mode sets --sets $N
              python scripts/stage2_patch.py --source azr --mode sets --sets $N $C
              python scripts/stage2_neuron_analyze.py --code-tag _code ;;
  neurons_ace) N=outputs/stage2/neurons/base_from_azr/decisive/sets/neuron_sets.npz
              python scripts/stage2_neuron_scores.py --source acecoder
              python scripts/stage2_patch.py --source acecoder --mode sets --sets $N ;;
  *) echo "unknown STAGE=$STAGE"; exit 2 ;;
esac
