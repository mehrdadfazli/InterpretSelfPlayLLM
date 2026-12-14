#!/bin/bash
# Work-queue worker: runs every not-yet-done, not-locked eval in the queue file ($1), one at a time.
set -u
source "$SLURM_SUBMIT_DIR/env.sh"; cd "$SLURM_SUBMIT_DIR"
Q="$1"; E=outputs/stage2/eval
while IFS='|' read -r tag model args; do
  [ -z "$tag" ] && continue
  [ -f "$E/$tag/results.jsonl" ] && continue
  if [[ "$model" == /* ]] && [ ! -f "$model/config.json" ]; then echo "skip $tag: $model not ready"; continue; fi
  mkdir "$E/$tag.lock" 2>/dev/null || { echo "skip $tag: locked"; continue; }
  echo "== $tag ($model $args) on $(hostname) $(date)"
  python scripts/stage2_eval_math.py --model "$model" --tag "$tag" $args || echo "FAILED $tag"
  rmdir "$E/$tag.lock"
done < "$Q"
