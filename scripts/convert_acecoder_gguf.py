#!/usr/bin/env python
"""Convert the pinned AceCoder f16 GGUF export to a bf16 HF safetensors checkpoint.

The original TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Base-Rule repo is no longer public. This downloads
the pinned f16 GGUF (configs/stage1.yaml: models.acecoder) into $ACECODER_GGUF_DIR if it is missing,
verifies its SHA256, checks the config and tokenizer against the pinned base model, converts to bf16
safetensors in $ACECODER_MODEL_DIR (tokenizer files copied from the base), and checks that every
tensor name and shape matches the base checkpoint. Needs ~32 GB CPU RAM and ~30 GB disk.

    source env.sh
    python scripts/convert_acecoder_gguf.py               # download if needed, convert, check
    python scripts/convert_acecoder_gguf.py --check-only  # re-run the checks on an existing folder
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from gguf import GGUFReader
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from stage1.config import (
    ACE_GGUF_DIR,
    ACE_GGUF_FILE,
    ACE_GGUF_REPO,
    ACE_GGUF_REVISION,
    ACE_GGUF_SHA256,
    ACE_MODEL_DIR,
    BASE_REPO,
    BASE_REVISION,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gguf_tokens(path: Path) -> list[str]:
    field = GGUFReader(path, "r").fields["tokenizer.ggml.tokens"]
    return [bytes(field.parts[index]).decode("utf-8", errors="replace") for index in field.data]


def indexed_shapes(model_dir: Path) -> dict[str, list[int]]:
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    by_shard: dict[str, list[str]] = {}
    for key, shard in index["weight_map"].items():
        by_shard.setdefault(shard, []).append(key)
    shapes: dict[str, list[int]] = {}
    for shard, keys in by_shard.items():
        with safe_open(model_dir / shard, framework="pt", device="cpu") as handle:
            for key in keys:
                shapes[key] = list(handle.get_slice(key).get_shape())
    return shapes


def base_snapshot() -> Path:
    try:
        return Path(snapshot_download(BASE_REPO, revision=BASE_REVISION, local_files_only=True))
    except Exception:  # not cached yet
        return Path(snapshot_download(BASE_REPO, revision=BASE_REVISION))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true",
                        help="verify the GGUF and an existing converted folder; write nothing")
    args = parser.parse_args()

    gguf_path = ACE_GGUF_DIR / ACE_GGUF_FILE
    if not gguf_path.exists():
        if args.check_only:
            raise FileNotFoundError(gguf_path)
        hf_hub_download(ACE_GGUF_REPO, ACE_GGUF_FILE, revision=ACE_GGUF_REVISION, local_dir=ACE_GGUF_DIR)
    actual_hash = sha256(gguf_path)
    if actual_hash != ACE_GGUF_SHA256:
        raise RuntimeError(f"GGUF SHA256 mismatch: {actual_hash}")

    base_dir = base_snapshot()
    base_config = AutoConfig.from_pretrained(base_dir)
    converted_config = AutoConfig.from_pretrained(ACE_GGUF_DIR, gguf_file=ACE_GGUF_FILE)
    fields = [
        "model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "rope_theta",
        "vocab_size", "tie_word_embeddings",
    ]
    mismatch = {f: (getattr(base_config, f), getattr(converted_config, f)) for f in fields
                if getattr(base_config, f) != getattr(converted_config, f)}
    if mismatch:
        raise RuntimeError(f"Config mismatch: {mismatch}")

    tokenizer = AutoTokenizer.from_pretrained(base_dir)
    vocab = tokenizer.get_vocab()
    embedded_tokens = gguf_tokens(gguf_path)
    mismatches = [
        (index, token, embedded_tokens[index])
        for token, index in vocab.items()
        if index >= len(embedded_tokens) or embedded_tokens[index] != token
    ]
    if mismatches:
        raise RuntimeError(f"GGUF tokenizer differs at defined base IDs: {mismatches[:5]}")
    max_defined_id = max(vocab.values())
    bad_padding = [
        (index, token) for index, token in enumerate(embedded_tokens[max_defined_id + 1:], max_defined_id + 1)
        if token != f"[PAD{index}]"
    ]
    if bad_padding:
        raise RuntimeError(f"Unexpected GGUF-only tokenizer entries: {bad_padding[:5]}")

    if not args.check_only:
        model = AutoModelForCausalLM.from_pretrained(
            ACE_GGUF_DIR,
            gguf_file=ACE_GGUF_FILE,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        ACE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ACE_MODEL_DIR, safe_serialization=True, max_shard_size="4GB")
        del model

        for name in [
            "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
            "special_tokens_map.json", "generation_config.json", "added_tokens.json",
        ]:
            source = base_dir / name
            if source.exists():
                shutil.copy2(source, ACE_MODEL_DIR / name)

    base_shapes = indexed_shapes(base_dir)
    ace_shapes = indexed_shapes(ACE_MODEL_DIR)
    if base_shapes != ace_shapes:
        missing = sorted(base_shapes.keys() - ace_shapes.keys())
        extra = sorted(ace_shapes.keys() - base_shapes.keys())
        wrong = {k: (base_shapes[k], ace_shapes[k]) for k in base_shapes.keys() & ace_shapes.keys()
                 if base_shapes[k] != ace_shapes[k]}
        raise RuntimeError(f"State dict mismatch: missing={missing}, extra={extra}, wrong={wrong}")
    if args.check_only:
        print(f"All checks passed: SHA256, config, tokenizer, {len(ace_shapes)} tensors match the base.")
        return

    metadata = {
        "source_repo": ACE_GGUF_REPO,
        "source_revision": ACE_GGUF_REVISION,
        "source_file": ACE_GGUF_FILE,
        "source_sha256": actual_hash,
        "output_dtype": "bfloat16",
        "base_repo": BASE_REPO,
        "base_revision": BASE_REVISION,
        "tensor_count": len(ace_shapes),
        "tokenizer_defined_vocab_identical": True,
        "gguf_padding_token_count": len(embedded_tokens) - len(vocab),
        "structural_checks_passed": True,
        "torch_version": torch.__version__,
    }
    (ACE_MODEL_DIR / "conversion_meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
