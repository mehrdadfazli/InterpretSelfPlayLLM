#!/usr/bin/env python
"""Step 3a: pick AZR's lowest-index correct sample per selected problem and trim stop-string tokens.

vLLM trims a matched stop string from `text`, but `output_token_ids` can still hold the tokens that
formed it. Each trace is cut to the longest token prefix whose decoding is a prefix of the saved
text, so it ends at the last token before the stop string. A trailing stop-token id
(<|endoftext|>/<|im_end|>) that ended generation is kept.
"""

import json
from collections import Counter

from transformers import AutoTokenizer

from stage1.harness import STOP_TOKEN_IDS
from stage1.step3 import SAMPLES_DIR, SELECTED_PATH, TRACES_PATH, resolve_model


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(resolve_model("azr"))
    selected = {
        row["problem_id"]: row
        for row in (json.loads(line) for line in SELECTED_PATH.read_text().splitlines())
    }
    best = {}
    with (SAMPLES_DIR / "azr" / "results.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            pid = row["problem_id"]
            if pid in selected and row["correct"]:
                if pid not in best or row["sample_idx"] < best[pid]["sample_idx"]:
                    best[pid] = row
    missing = set(selected) - set(best)
    if missing:
        raise RuntimeError(f"no correct AZR sample for {sorted(missing)}")

    counts = Counter()
    with TRACES_PATH.open("w") as handle:
        for pid in sorted(best):
            row = best[pid]
            ids = list(row["output_token_ids"])
            ending = [ids.pop()] if ids and ids[-1] in STOP_TOKEN_IDS else []
            text = row["text"]
            keep = len(ids)
            while keep and not text.startswith(tokenizer.decode(ids[:keep])):
                keep -= 1
            trimmed = len(ids) - keep
            output_ids = ids[:keep] + ending
            exact = tokenizer.decode(ids[:keep]) == text
            counts["trimmed" if trimmed else "untrimmed"] += 1
            counts["decode_matches_text" if exact else "decode_is_strict_prefix"] += 1
            problem = selected[pid]
            handle.write(json.dumps({
                "problem_id": pid,
                "benchmark": row["benchmark"],
                "gold_answer": row["gold_answer"],
                "sample_idx": row["sample_idx"],
                "prompt_token_ids": row["prompt_token_ids"],
                "output_token_ids": output_ids,
                "T": len(output_ids),
                "tokens_trimmed": trimmed,
                "kept_stop_token": ending[0] if ending else None,
                "finish_reason": row["finish_reason"],
                "stop_reason": row["stop_reason"],
                "text": text,
                **{k: problem[k] for k in
                   ["phat_base", "phat_acecoder", "phat_azr", "delta_base", "delta_ace"]},
            }) + "\n")
    print(f"{len(best)} traces -> {TRACES_PATH}")
    print(dict(counts))


if __name__ == "__main__":
    main()
