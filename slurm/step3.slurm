#!/bin/bash
#SBATCH --job-name=s1_step3
#SBATCH --partition=contrib-gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/stage1/logs/%x_%j.out

# Submit with --export=ALL,STAGE=pilot|full[,CAP=50]
#   pilot: teacher-force margins for all selected problems (3 models), then continuations on 20
#   full:  continuations on all selected problems (resumes; pilot problems are reused)
#   azr:   step 3f matched control, base continues from AZR's own token (all candidates)
set -euo pipefail
: "${STAGE:?}"
cd "$SLURM_SUBMIT_DIR"
source env.sh
exec 9>"outputs/stage1/step3_${STAGE}.lock"
flock -n 9 || { echo "Another step3 ${STAGE} job holds the lock; exiting."; exit 0; }
nvidia-smi
if [ "$STAGE" = pilot ]; then
  for model in azr base acecoder; do
    python scripts/step3_margins.py --model "$model"
  done
  python scripts/step3_continuations.py --pilot
elif [ "$STAGE" = azr ]; then
  python scripts/step3_continuations.py --branch azr
else
  python scripts/step3_continuations.py ${CAP:+--cap "$CAP"}
fi
