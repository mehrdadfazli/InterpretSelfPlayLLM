#!/bin/bash
#SBATCH --job-name=s1_repro
#SBATCH --partition=contrib-gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/stage1/logs/%x_%j.out

set -euo pipefail
: "${MODEL:?Submit with --export=ALL,MODEL=base|azr|acecoder}"
cd "$SLURM_SUBMIT_DIR"
source env.sh
nvidia-smi
python scripts/run_stage1_generation.py --mode repro --model "$MODEL" \
  --benchmarks math500 olympiadbench --chunk-size 16
