#!/bin/bash
#SBATCH --job-name=s1_qwenboxed
#SBATCH --partition=contrib-gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=outputs/stage1/logs/%x_%j.out

# Submit with --export=ALL,MODEL=base|azr|acecoder,MODE=repro|gate|sample[,LIMIT=20]
#   repro:  OlympiadBench, greedy      -> outputs/stage1/repro_qwenboxed/<model>
#   gate:   GSM8K discovery, greedy    -> outputs/stage1/gsm8k_gate_qwenboxed/<model>
#   sample: discovery split, 16x T=0.6 -> outputs/stage1/samples_qwenboxed/<model>
#           (with LIMIT=20             -> outputs/stage1/pilot_qwenboxed/<model>)
set -euo pipefail
: "${MODEL:?}" "${MODE:?}"
cd "$SLURM_SUBMIT_DIR"
source env.sh
exec 9>"outputs/stage1/qwenboxed_${MODE}_${MODEL}${LIMIT:+_pilot}.lock"
flock -n 9 || { echo "Another ${MODE}/${MODEL} qwen-boxed job holds the lock; exiting."; exit 0; }
nvidia-smi
case "$MODE" in
  repro)  extra=(--benchmarks olympiadbench --chunk-size 16) ;;
  gate)   extra=(--input outputs/stage1/splits/discovery.jsonl --benchmarks gsm8k --chunk-size 64) ;;
  sample) extra=(--input outputs/stage1/splits/discovery.jsonl --chunk-size 8 ${LIMIT:+--limit "$LIMIT"}) ;;
  *) echo "unknown MODE=$MODE"; exit 2 ;;
esac
python scripts/run_stage1_generation.py --mode "$MODE" --prompt qwen-boxed --model "$MODEL" "${extra[@]}"
