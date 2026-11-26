#!/usr/bin/env python
"""Sidecar for the AZR re-run: keep a bf16 HF copy of every saved actor checkpoint.

The trainer saves CKPT_DIR/global_step_N/actor/model_world_size_W_rank_R.pt every save_freq steps
and deletes the previous step at the next save (remove_previous_ckpt_in_save=True in the official
script). This polls CKPT_DIR and, for each step whose save is complete (N <= the number in
latest_checkpointed_iteration.txt), merges the FSDP shards exactly like AZR's convert2hf.py
(DTensor.to_local, concatenated along dim 0), casts to bf16, and saves a HF model with the base
tokenizer to KEEP_DIR/global_step_N. Runs on CPU inside the training job.
"""

import argparse
import re
import shutil
import time
import traceback
from collections import defaultdict
from pathlib import Path

import torch


def checkpoint_roots(ckpt: Path) -> list[Path]:
    """AZR nests checkpoints (default_local_dir/test_answer/<model>/<extraction_type>/global_step_N)."""
    return sorted({f.parent for f in ckpt.rglob("latest_checkpointed_iteration.txt")})


def latest_complete(root: Path) -> int:
    try:
        return int((root / "latest_checkpointed_iteration.txt").read_text().strip())
    except (FileNotFoundError, ValueError):
        return -1


def convert(actor: Path, base_model: str, out: Path) -> None:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    shards = sorted(actor.glob("model_world_size_*_rank_*.pt"))
    world = int(re.search(r"world_size_(\d+)", shards[0].name).group(1))
    assert len(shards) == world, f"{len(shards)} shards for world size {world}"
    state = defaultdict(list)
    for rank in range(world):
        sd = torch.load(actor / f"model_world_size_{world}_rank_{rank}.pt", map_location="cpu", weights_only=False)
        for k, v in sd.items():
            state[k].append(v.to_local() if hasattr(v, "to_local") else v)
        del sd
    merged = {k: torch.cat(v, dim=0).to(torch.bfloat16) for k, v in state.items()}
    hf_dir = actor / "huggingface"
    config = AutoConfig.from_pretrained(hf_dir if (hf_dir / "config.json").exists() else base_model)
    model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict(merged, strict=False)
    allowed_missing = {"lm_head.weight"} if config.tie_word_embeddings else set()
    assert set(missing) <= allowed_missing and not unexpected, (missing, unexpected)
    tmp = out.with_name("." + out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(tmp, max_shard_size="5GB", safe_serialization=True)
    AutoTokenizer.from_pretrained(base_model).save_pretrained(tmp)
    tmp.rename(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--keep-dir", required=True)
    parser.add_argument("--base-model", required=True, help="base model path (tokenizer, fallback config)")
    parser.add_argument("--poll", type=int, default=60)
    args = parser.parse_args()
    ckpt, keep = Path(args.ckpt_dir), Path(args.keep_dir)
    keep.mkdir(parents=True, exist_ok=True)
    failed = set()
    while True:
        for root in checkpoint_roots(ckpt):
            done = latest_complete(root)
            for step_dir in sorted(root.glob("global_step_*"), key=lambda p: int(p.name.split("_")[-1])):
                step = int(step_dir.name.split("_")[-1])
                out = keep / step_dir.name
                if out.exists() or step > done or step in failed:
                    continue
                start = time.time()
                try:
                    convert(step_dir / "actor", args.base_model, out)
                    print(f"kept {out} ({time.time() - start:.0f} s)", flush=True)
                except Exception:
                    failed.add(step)
                    print(f"conversion failed for {step_dir}:\n{traceback.format_exc()}", flush=True)
        time.sleep(args.poll)

if __name__ == "__main__":
    main()
