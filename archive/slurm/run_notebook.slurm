#!/bin/bash
#SBATCH --job-name=azr_format_check
#SBATCH --partition=contrib-gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/logs/%x_%j.out

# Submit from the project root: `sbatch scripts/run_notebook.slurm`
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source env.sh
nvidia-smi
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=azr \
    notebooks/01_format_check.ipynb
