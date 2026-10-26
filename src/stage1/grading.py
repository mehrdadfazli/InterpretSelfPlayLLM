"""Thin wrappers around the official AZR math-evaluation parser and math-verify grader."""

import json
import sys
from pathlib import Path
from typing import Any

from math_verify import parse as math_parse
from math_verify import verify

from stage1.config import AZR_DATA_ROOT, AZR_EVAL_ROOT

# The official parser imports its sibling `utils` as a top-level module.
if str(AZR_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(AZR_EVAL_ROOT))
from parser import parse_ground_truth, parse_question, run_execute  # noqa: E402


def load_azr_benchmark(data_name: str) -> list[dict[str, Any]]:
    path = AZR_DATA_ROOT / data_name / "test.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows.sort(key=lambda row: row.get("idx", 0))
    return rows


def prepare_example(example: dict[str, Any], data_name: str, index: int) -> dict[str, Any]:
    _, gold = parse_ground_truth(example, data_name)
    return {
        "problem_id": f"{data_name}/{index}",
        "benchmark": data_name,
        "index": index,
        "question": parse_question(example, data_name),
        "gold_answer": gold,
        "source": example,
    }


def extract_azr_prediction(text: str, data_name: str) -> str:
    prediction, _ = run_execute(
        executor=None, result=text, prompt_type="azr_boxed",
        data_name=data_name, execute=False, azr=True,
    )
    return prediction or ""


def math_equal(prediction: str, gold: str) -> bool:
    if not prediction:
        return False
    try:
        pred = math_parse("\\boxed{" + prediction + "}")
        target = math_parse("\\boxed{" + gold + "}")
        return bool(verify(target, pred))
    except Exception:
        return False


def grade_text(text: str, gold: str, data_name: str) -> tuple[str, bool]:
    prediction = extract_azr_prediction(text, data_name)
    return prediction, math_equal(prediction, gold)


def failure_label(correct: bool, extracted_answer: str, finish_reason: str) -> str:
    """Assign the mutually exclusive Stage 1 generation outcome label."""
    if finish_reason == "length":
        return "truncated"
    if correct:
        return "correct"
    if finish_reason == "stop" and not extracted_answer:
        return "no_answer"
    return "wrong"

