# Setup

Everything here was tested on GMU Hopper (Slurm, A100-80GB). Other clusters need only the Slurm
overrides at the end.

## 1. Environment

A conda env with Python 3.11 and the pinned [`requirements.txt`](../requirements.txt):

```bash
conda create -n azr python=3.11 -y
conda activate azr
pip install -r requirements.txt
```

The Stage 1 env (`azr`) had these versions; `requirements.txt` pins them.

| component | version |
|---|---|
| Python | 3.11.17 |
| torch | 2.5.1+cu124 |
| vLLM | 0.7.3 (xformers 0.0.28.post3) |
| transformers | 4.48.3 |
| math-verify | 0.7.0 (`[antlr4_11_0]`), with latex2sympy2_extended 1.10.1, sympy 1.13.1 |
| timeout-decorator | 0.5.0 |
| Pebble | 5.2.3 (harness process pool) |
| huggingface-hub / datasets / safetensors / gguf | 0.28.1 / 3.5.0 / 0.8.0 / 0.10.0 |
| numpy / pandas / pyarrow / scipy / statsmodels | 1.26.4 / 3.0.6 / 19.0.1 / 1.17.1 / 0.15.0 |
| matplotlib / seaborn / PyYAML / pytest | 3.11.2 / 0.13.2 / 6.0.3 / 9.1.1 |

**Hardware:** 1× A100-80GB per GPU job. Everything is bf16 on one GPU; nothing needs more. The
analysis scripts, notebooks, tests and `scripts/smoke_check.py` run on CPU.

## 2. `env.sh`

```bash
cp env.example.sh env.sh   # then fill in the <placeholders>
source env.sh              # source it; don't execute it
```

`env.sh` is git-ignored. Every script and Slurm job expects it to be sourced.
[`src/stage1/config.py`](../src/stage1/config.py) reads the paths. Fixed settings such as models,
prompt and sampling are in [`configs/stage1.yaml`](../configs/stage1.yaml), not here.

| variable | meaning |
|---|---|
| `SCRATCH_DIR` | Large-disk directory for caches and model folders (e.g. `/scratch/$USER`). Default for the AceCoder paths below. If unset, `config.py` falls back to `<repo>/local/`. |
| `CONDA_ROOT` | Conda/miniforge install root. `env.sh` sources `$CONDA_ROOT/etc/profile.d/conda.sh` and activates the env. |
| `AZR_ENV_NAME` | Name of the conda env to activate (`azr`). |
| `PROJECT_DIR` | Repo root (set automatically from the location of `env.sh`). |
| `AZR_PROJECT_DIR` | Same as `PROJECT_DIR`; kept for older scripts. |
| `AZR_REPO_DIR` | Clone of `LeapLabTHU/Absolute-Zero-Reasoner` at the pinned commit (§3). Source of the harness and the benchmark files. |
| `ACECODER_GGUF_DIR` | Where the AceCoder f16 GGUF is downloaded (`$SCRATCH_DIR/gguf/acecoder`). Only needed to convert. |
| `ACECODER_MODEL_DIR` | The converted bf16 AceCoder checkpoint (`$SCRATCH_DIR/models/acecoder-base-rule-bf16`). |
| `HF_HOME`, `HF_DATASETS_CACHE`, `TRANSFORMERS_CACHE` | Hugging Face caches, under `$SCRATCH_DIR/hf_cache`. Base and AZR weights go here. |
| `PIP_CACHE_DIR`, `CONDA_PKGS_DIRS` | Package caches, under `$SCRATCH_DIR`. |
| `PYTHONPATH` | Prepends `$PROJECT_DIR/src`, so `import stage1` works from any script. |

## 3. AZR repo (harness and benchmarks)

```bash
git clone https://github.com/LeapLabTHU/Absolute-Zero-Reasoner.git
cd Absolute-Zero-Reasoner
git checkout 484afa480c8f6fd77faa3d35451f24f287f58ee1
```

Set `AZR_REPO_DIR` in `env.sh` to this folder. Nothing from it is copied into this repo. The code uses
two things from it (paths in `configs/stage1.yaml` under `azr_repo`):

- **Harness:** `evaluation/math_eval/eval/{parser,evaluate,grader}.py`, the Qwen2.5-Math evaluation
  code as vendored by AZR. [`src/stage1/harness.py`](../src/stage1/harness.py) calls it unchanged
  (`extract_answer`, `strip_string`, `new_math_equal_process`).
- **Benchmarks:** `evaluation/math_eval/eval/data/{gsm8k,math500,minerva_math,olympiadbench}/test.jsonl`.
  The discovery and held-out splits in `outputs/stage1/splits/` index into these files.

`scripts/smoke_check.py` and three of the four test files need this clone; they fail at import without
it. Only `tests/test_skill.py` runs without it.

## 4. Models

| model | source | local path |
|---|---|---|
| base | `Qwen/Qwen2.5-Coder-7B` @ `0396a76181e127dfc13e5c5ec48a8cee09938b02` | `$HF_HOME` |
| AZR | `andrewzh/Absolute_Zero_Reasoner-Coder-7b` @ `17dc88673738c515f5c399c007dcdcbac44949d5` (fp32 on the Hub, loaded as bf16) | `$HF_HOME` |
| AceCoder | converted from GGUF, see below | `$ACECODER_MODEL_DIR` |

**Base and AZR:**

```bash
source env.sh
python scripts/download.py
```

[`scripts/download.py`](../scripts/download.py) downloads both at the pinned revisions into `$HF_HOME`.

**AceCoder:** the original `TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Base-Rule` repo was removed from the
Hub. We use a bf16 checkpoint converted from a third-party f16 GGUF export
(`mradermacher/AceCoder-Qwen2.5-Coder-7B-Base-Rule-GGUF` @ `3c66f4f4898082f5acacfb0ded01109e967dfebc`,
file `AceCoder-Qwen2.5-Coder-7B-Base-Rule.f16.gguf`, SHA256
`d5e9f7b2a1134e881478d85e191c272cd880d7b29b16893910dcea7bd52039dc`). Download and convert it on CPU
(about 32 GB RAM and 30 GB disk). The conversion took under 3 minutes on Hopper, plus the 15 GB download:

```bash
source env.sh
python scripts/convert_acecoder_gguf.py
```

[`scripts/convert_acecoder_gguf.py`](../scripts/convert_acecoder_gguf.py) downloads the pinned GGUF into
`$ACECODER_GGUF_DIR` if it's missing, converts it to bf16 safetensors with the base tokenizer into
`$ACECODER_MODEL_DIR`, writes `conversion_meta.json`, and runs these checks:
1. the GGUF SHA256 matches the pinned hash;
2. the config fields (`model_type`, hidden and intermediate size, layers, heads, KV heads,
   `rope_theta`, `vocab_size`, `tie_word_embeddings`) equal the pinned base;
3. every base-tokenizer token has the same id in the GGUF vocab, and the 399 extra GGUF entries are
   `[PADn]` padding slots;
4. all 339 tensor names and shapes equal the base checkpoint.

To re-run the checks later on an existing folder:

```bash
python scripts/convert_acecoder_gguf.py --check-only
```

It should print `All checks passed: SHA256, config, tokenizer, 339 tensors match the base.` It needs the
GGUF file in `$ACECODER_GGUF_DIR` as well as the converted folder, and stops with `FileNotFoundError`
without it.

**Optional shortcut:** if a teammate shares a copy of the converted `acecoder-base-rule-bf16/` folder
(it is not in the OneDrive bundle), you can copy it into `$ACECODER_MODEL_DIR` instead of converting. Its `conversion_meta.json`
records the original checks (`structural_checks_passed: true`); to re-run them, put the GGUF in
`$ACECODER_GGUF_DIR` first:

```bash
huggingface-cli download mradermacher/AceCoder-Qwen2.5-Coder-7B-Base-Rule-GGUF \
    AceCoder-Qwen2.5-Coder-7B-Base-Rule.f16.gguf \
    --revision 3c66f4f4898082f5acacfb0ded01109e967dfebc --local-dir "$ACECODER_GGUF_DIR"
python scripts/convert_acecoder_gguf.py --check-only
```

The GPU functional check [`scripts/validate_acecoder.py`](../scripts/validate_acecoder.py) compares
generations and teacher-forced NLL with the base. Its Stage 1 result is
[`outputs/stage1/acecoder_functional_check.json`](../outputs/stage1/acecoder_functional_check.json).

## 5. Slurm

- **Submit from the repo root.** Both scripts in [`slurm/`](../slurm/) `cd "$SLURM_SUBMIT_DIR"` and then
  `source env.sh`, so they fail if you submit from anywhere else.
- **Partition, QOS and GPU names are Hopper-specific:**
  ```
  #SBATCH --partition=contrib-gpuq
  #SBATCH --qos=gpu
  #SBATCH --gres=gpu:A100.80gb:1
  ```
  `#SBATCH` lines can't read environment variables, so on another cluster override them on the command
  line, e.g.:
  ```bash
  sbatch -p <gpu-partition> --qos <qos> --gres gpu:<a100-80gb-name>:1 \
         --export=ALL,STAGE=azr slurm/step3.slurm
  ```
- **Logs** go to `outputs/stage1/logs/%x_%j.out`. Create the folder once (`mkdir -p outputs/stage1/logs`),
  because Slurm doesn't create it.
- **Ad-hoc `--wrap` jobs must source `env.sh` by absolute path.** `sbatch --wrap` runs `/bin/sh`, and
  there a bare `source env.sh` doesn't look in the current directory. This is what made the first two
  AceCoder re-checks fail. Use:
  ```bash
  sbatch -p normal -c 4 --mem 48G -t 01:00:00 --chdir="$PWD" \
         --wrap "source $PWD/env.sh && python scripts/convert_acecoder_gguf.py --check-only"
  ```
- The Slurm scripts take a `flock` on `outputs/stage1/*.lock`, so a second copy of the same job exits
  at once instead of writing to the same files.
