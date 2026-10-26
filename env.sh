# Source this file (do not execute): `source env.sh`
# Large artifacts (weights, datasets, caches) live on /scratch; the conda env lives on /projects.

export HF_HOME=/scratch/$USER/hf_cache
export HF_DATASETS_CACHE=/scratch/$USER/hf_cache/datasets
export TRANSFORMERS_CACHE=/scratch/$USER/hf_cache
export PIP_CACHE_DIR=/scratch/$USER/pip_cache
export CONDA_PKGS_DIRS=/scratch/$USER/conda_pkgs

export CONDA_ROOT=/projects/zzhu20/Mehrdad/miniforge
export AZR_ENV_NAME=azr
export AZR_PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$AZR_PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"

if [ -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]; then
    source "$CONDA_ROOT/etc/profile.d/conda.sh"
    if [ -d "$CONDA_ROOT/envs/$AZR_ENV_NAME" ]; then
        conda activate "$AZR_ENV_NAME"
    fi
fi
