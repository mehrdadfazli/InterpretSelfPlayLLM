#!/usr/bin/env python
"""Prepare a logged re-run of AZR-Coder self-play from the official code base.

The released AZR checkpoints are final-only (no intermediate weights, no task buffer), so training
dynamics and data attribution need our own run. This script:

1. Clones github.com/LeapLabTHU/Absolute-Zero-Reasoner into RUN_DIR/Absolute-Zero-Reasoner and
   checks out the pinned commit (configs/stage1.yaml azr_repo.commit; = master HEAD on 2026-11-18).
2. Patches azr_ray_trainer.py with a per-step batch dump: right after the step's propose + solve
   batches are concatenated (just before update_actor), every trained sample's token ids, response
   mask, advantages and rewards (ids int32, floats fp16) plus the non-tensor fields (problem type,
   program / input / output text) go to $AZR_DUMP_DIR/step_XXXXX.pt. Training is unchanged.
3. Writes launch scripts that run the official scripts/selfplay/coder{3b,7b}.sh with Hydra overrides
   appended (they come last, so they win):
     - model path = local snapshot of the pinned base revision
     - checkpoints every SAVE_FREQ steps into RUN_DIR/<exp>/verl_ckpt (trainer still keeps only the
       latest full checkpoint, for resuming); a sidecar (keep_hf_checkpoints.py) merges each new
       actor checkpoint into a bf16 HF model under RUN_DIR/<exp>/hf_checkpoints before it is deleted
     - console logging only (no wandb)
     - safety guard (deviation from the official config): the executor's banned-import list also
       bans filesystem / network / process modules, since model-written code runs on the node
4. Writes the data-processing command (CRUXEval + LiveCodeBench execution -> test_answer.parquet).

    python scripts/rerun/prepare_azr_rerun.py --run-dir /scratch/$USER/azr_rerun
"""

import argparse
import json
import subprocess
from pathlib import Path

import yaml

REPO_URL = "https://github.com/LeapLabTHU/Absolute-Zero-Reasoner.git"
PROJECT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((PROJECT / "configs" / "stage1.yaml").read_text())

HOOK_ANCHOR = "                    batch = DataProto.concat(list(batches.values()))\n"
HOOK = '''
                    # --- InterpretSelfPlayLLM: per-step batch dump for training-dynamics analysis ---
                    _dump_dir = os.environ.get("AZR_DUMP_DIR")
                    if _dump_dir:
                        _d = Path(_dump_dir)
                        _d.mkdir(parents=True, exist_ok=True)
                        _t = {}
                        for _k in ("prompts", "responses", "attention_mask", "response_mask"):
                            if _k in batch.batch.keys():
                                _t[_k] = batch.batch[_k].to(torch.int32).cpu()
                        for _k in ("advantages", "token_level_scores", "token_level_rewards"):
                            if _k in batch.batch.keys():
                                _t[_k] = batch.batch[_k].to(torch.float16).cpu()
                        _nt = {_k: [str(_x) for _x in _v] for _k, _v in batch.non_tensor_batch.items()}
                        torch.save({"step": self.global_steps, "tensors": _t, "non_tensor": _nt,
                                    "problem_types": list(batches.keys()),
                                    "rows_per_type": {_k: len(_b) for _k, _b in batches.items()}},
                                   _d / f"step_{self.global_steps:05d}.pt")
                    # --- end dump ---
'''

OFFICIAL_BANNED = ["logging", "random", "multiprocessing", "pebble", "subprocess", "threading", "datetime",
                   "time", "hashlib", "hmac", "bcrypt", "os.sys", "os.path", "sys.exit", "os.environ",
                   "calendar"]
# ImportFrom is matched by substring, so no short names like "io" (would hit "collections").
EXTRA_BANNED = ["os", "shutil", "pathlib", "socket", "glob", "requests", "urllib", "http", "ftplib",
                "importlib", "ctypes", "signal", "tempfile", "pickle", "builtins"]

LAUNCH = r'''#!/bin/bash
# Logged AZR self-play run: official scripts/selfplay/{script} + batch dumps + kept bf16 HF checkpoints.
# Usage (from {run_dir}): sbatch {name}.slurm   -- resubmit the same script to resume (resume_mode=auto).
#SBATCH --job-name={name}
#SBATCH --partition=contrib-gpuq
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:A100.80gb:{ngpu}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --output={run_dir}/logs/%x_%j.out
set -euo pipefail
source {run_dir}/env_train.sh
EXP={name}
OUT={run_dir}/$EXP
mkdir -p "$OUT"
export AZR_DUMP_DIR="$OUT/batch_dumps"
export RAY_TMPDIR=/tmp/ray_$SLURM_JOB_ID
# Slurm here also sets the AMD variable; verl refuses ROCR_VISIBLE_DEVICES next to CUDA_VISIBLE_DEVICES
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
mkdir -p "$RAY_TMPDIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
cd {run_dir}/Absolute-Zero-Reasoner
python {project}/scripts/rerun/keep_hf_checkpoints.py --ckpt-dir "$OUT/verl_ckpt" \
    --keep-dir "$OUT/hf_checkpoints" --base-model {model_path} > "$OUT/sidecar_$SLURM_JOB_ID.log" 2>&1 &
SIDECAR=$!
trap 'kill $SIDECAR 2>/dev/null || true; ray stop --force >/dev/null 2>&1 || true' EXIT
bash scripts/selfplay/{script} \
    actor_rollout_ref.model.path={model_path} \
    trainer.experiment_name=$EXP \
    trainer.default_local_dir="$OUT/verl_ckpt" \
    trainer.save_freq={save_freq} \
    trainer.logger="[console]" \
    "azr.data_selection_strategy.banned_words=[{banned}]" {extra}
# give the sidecar time to convert the final checkpoint
sleep 600
'''

ENV = '''# Training env for the AZR re-run (venv on the shared spack python 3.10.13; pip pins = azr_env.yml)
source /scratch/bwei2/envs/azr-train/bin/activate
export HF_HOME=/scratch/bwei2/hf_cache
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export TMPDIR=/scratch/bwei2/tmp
# JIT kernels (flashinfer via vLLM) must be built with nvcc 12.4 like the official conda env;
# the nodes' /usr/local/cuda is 13.2, which flashinfer 0.2.2 does not compile with.
export CUDA_HOME=/opt/sw/other/apps/cuda/12.4.0
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_CUDA_ARCH_LIST=8.0
# flashinfer / triton / torch-extension caches live under $HOME; keep them off the small home quota
export HOME=/scratch/bwei2/azr_rerun/home
mkdir -p "$HOME"
'''


def snapshot(repo: str, revision: str | None = None) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=revision, local_files_only=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    repo = run_dir / "Absolute-Zero-Reasoner"
    commit = CONFIG["azr_repo"]["commit"]
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", commit], check=True)

    trainer = repo / "absolute_zero_reasoner/trainer/ppo/azr_ray_trainer.py"
    code = trainer.read_text()
    if "InterpretSelfPlayLLM: per-step batch dump" not in code:
        assert code.count(HOOK_ANCHOR) == 1, "hook anchor not found exactly once"
        trainer.write_text(code.replace(HOOK_ANCHOR, HOOK_ANCHOR + HOOK))
    for s in ("coder3b.sh", "coder7b.sh"):
        assert "$@" in (repo / "scripts/selfplay" / s).read_text(), f"{s} no longer forwards extra args"

    (run_dir / "env_train.sh").write_text(ENV)
    banned = ",".join(OFFICIAL_BANNED + EXTRA_BANNED)
    base7 = snapshot(CONFIG["models"]["base"]["repo"], CONFIG["models"]["base"]["revision"])
    runs = {
        # 2-step smoke test of the whole pipeline on the 3B coder (2 GPUs)
        "azr_coder3b_smoke": dict(script="coder3b.sh", ngpu=2, cpus=16, mem="200G", time="02:00:00",
                                  model="Qwen/Qwen2.5-Coder-3B", save_freq=1,
                                  extra="trainer.total_training_steps=2 trainer.test_freq=-1"),
        # first full run: Qwen2.5-Coder-3B (2 GPUs), to build and test the attribution pipeline
        "azr_coder3b_logged": dict(script="coder3b.sh", ngpu=2, cpus=16, mem="200G", time="5-00:00:00",
                                   model="Qwen/Qwen2.5-Coder-3B", save_freq=10, extra=""),
        # the 7B run: Qwen2.5-Coder-7B at the Stage 1 base revision, 4 GPUs, resumable (later)
        "azr_coder7b_logged": dict(script="coder7b.sh", ngpu=4, cpus=32, mem="400G", time="5-00:00:00",
                                   model_path=base7, save_freq=10, extra=""),
    }
    meta = {"repo": REPO_URL, "commit": commit, "hook": "per-step batch dump before update_actor",
            "banned_words_official": OFFICIAL_BANNED, "banned_words_added": EXTRA_BANNED, "runs": {}}
    for name, r in runs.items():
        model_path = r.get("model_path")
        if model_path is None:
            try:
                model_path = snapshot(r["model"])
            except Exception:
                print(f"{name}: {r['model']} not in the HF cache; download it first")
                continue
        (run_dir / f"{name}.slurm").write_text(LAUNCH.format(
            name=name, script=r["script"], ngpu=r["ngpu"], cpus=r["cpus"], mem=r["mem"], time=r["time"],
            run_dir=run_dir, project=PROJECT, model_path=model_path, save_freq=r["save_freq"],
            banned=banned, extra=r["extra"]))
        meta["runs"][name] = {**r, "model_path": model_path}
    (run_dir / "rerun_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"prepared {repo} @ {commit}")
    print(f"next: source {run_dir}/env_train.sh && cd {repo} && "
          "python -m absolute_zero_reasoner.data_construction.process_code_reasoning_data")
    print(f"then: sbatch {run_dir}/azr_coder3b_smoke.slurm  (smoke), sbatch {run_dir}/azr_coder7b_logged.slurm")


if __name__ == "__main__":
    main()
