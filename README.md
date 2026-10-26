# azr-interp

Sandbox comparing **AZR-Coder-7B** (`andrewzh/Absolute_Zero_Reasoner-Coder-7b`, the checkpoint linked from
[LeapLabTHU/Absolute-Zero-Reasoner](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner)) with its base model
**Qwen/Qwen2.5-Coder-7B** on MATH-500 (`HuggingFaceH4/MATH-500`).

## Where things live

| What | Path |
|---|---|
| Code, notebooks, small outputs | `/projects/zzhu20/Mehrdad/InterpLLM/azr-interp` |
| Conda env `azr` (Python 3.11) | `/projects/zzhu20/Mehrdad/miniforge/envs/azr` |
| HF cache (weights + datasets) | `/scratch/$USER/hf_cache` |
| pip / conda package caches | `/scratch/$USER/pip_cache`, `/scratch/$USER/conda_pkgs` |

`/scratch` is purged after 90 days. If the weights disappear, re-download with `python scripts/download.py`.

## Activate the environment

```bash
cd /projects/zzhu20/Mehrdad/InterpLLM/azr-interp
source env.sh          # sets HF_HOME etc. to /scratch and activates the `azr` conda env
```

The env is registered as the Jupyter kernel **Python (azr)**.

## Run the notebook as a batch job (simplest)

```bash
sbatch scripts/run_notebook.slurm     # executes notebooks/01_format_check.ipynb in place on 1 A100-80GB
squeue -u $USER                       # log: outputs/logs/azr_format_check_<jobid>.out
```

Results: `outputs/format_check.jsonl` (one row per model x format x problem).
The login node has no GPU. Use `--partition=gpuq` in the script if `contrib-gpuq` is busy.

## Interactive Jupyter on a compute node

1. Get a GPU node (from the login node):
   ```bash
   salloc -p contrib-gpuq --qos=gpu --gres=gpu:A100.80gb:1 -c 4 --mem=64G -t 4:00:00
   ```
2. On the compute node:
   ```bash
   cd /projects/zzhu20/Mehrdad/InterpLLM/azr-interp && source env.sh
   jupyter lab --no-browser --ip=$(hostname) --port=8888
   ```
   Note the node name (e.g. `gpu029`) and the token URL it prints.
3. On your laptop, tunnel through the login node and open `http://localhost:8888/?token=...`:
   ```bash
   ssh -N -L 8888:gpu029:8888 mfazli@hopper.orc.gmu.edu
   ```

Alternatively, in Cursor/VS Code: open the notebook, choose "Existing Jupyter Server", paste
`http://<node>:8888/?token=...`, and select the **Python (azr)** kernel.

## Notebook: `notebooks/01_format_check.ipynb`

Plain `transformers`, bf16, greedy. Both models are loaded at once (~31 GB). Edit the **Config** cell to change
`N_PROBLEMS`, `PROBLEM_IDS`, `SEED`, `BATCH_SIZE` or the formats:

- **A_direct**: `{problem}\nAnswer:` (32 tokens)
- **B_direct_instr**: `{problem}\nRespond with only the final answer.\nAnswer:` (32 tokens)
- **C_azr_train**: AZR training template, verbatim from `absolute_zero_reasoner/data_construction/process_data.py`, ending in `Assistant: <think>` (4096 tokens)
- **D_azr_boxed_eval**: AZR's `azr_boxed` MATH eval template from `evaluation/math_eval/eval/utils.py`, the one used for Coder-7B (4096 tokens)

Prompts are fed as raw strings (AZR's training uses a pass-through chat template). `BATCH_SIZE>1` uses left-padded
batched greedy decoding, which can differ from single-prompt greedy in rare tokens. Set `BATCH_SIZE=1` for exactness.
