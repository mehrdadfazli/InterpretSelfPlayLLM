# Copy to env.sh, fill in the <placeholders>, then `source env.sh` (do not execute it).
# env.sh is git-ignored. src/stage1/config.py reads the paths below.

export SCRATCH_DIR=<large-disk directory, e.g. /scratch/$USER>
export CONDA_ROOT=<conda/miniforge install root>
export AZR_ENV_NAME=azr

export PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export AZR_PROJECT_DIR="$PROJECT_DIR"
# Clone of https://github.com/LeapLabTHU/Absolute-Zero-Reasoner checked out at the commit in configs/stage1.yaml
export AZR_REPO_DIR=<path to Absolute-Zero-Reasoner clone>
# AceCoder: the pinned GGUF download and the bf16 checkpoint converted from it (scripts/convert_acecoder_gguf.py)
export ACECODER_GGUF_DIR="$SCRATCH_DIR/gguf/acecoder"
export ACECODER_MODEL_DIR="$SCRATCH_DIR/models/acecoder-base-rule-bf16"

export HF_HOME="$SCRATCH_DIR/hf_cache"
export HF_DATASETS_CACHE="$SCRATCH_DIR/hf_cache/datasets"
export TRANSFORMERS_CACHE="$SCRATCH_DIR/hf_cache"
export PIP_CACHE_DIR="$SCRATCH_DIR/pip_cache"
export CONDA_PKGS_DIRS="$SCRATCH_DIR/conda_pkgs"
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"

if [ -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]; then
    source "$CONDA_ROOT/etc/profile.d/conda.sh"
    conda activate "$AZR_ENV_NAME"
fi
