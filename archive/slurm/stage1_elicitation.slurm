#!/bin/bash
#SBATCH --job-name=s1_elicit
#SBATCH --partition=contrib-gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=outputs/stage1/logs/%x_%j.out

set -euo pipefail
: "${MODEL:?Submit with --export=ALL,MODEL=base|azr|acecoder}"
cd "$SLURM_SUBMIT_DIR"
source env.sh
exec 9>"outputs/stage1/prompt_elicitation_${MODEL}.lock"
flock -n 9 || { echo "Another ${MODEL} elicitation job holds the lock; exiting."; exit 0; }
nvidia-smi
python scripts/run_stage1_generation.py --mode elicitation --model "$MODEL" \
  --benchmarks math500 --chunk-size 16
