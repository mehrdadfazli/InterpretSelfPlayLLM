"""The Qwen2.5-Math evaluation harness exactly as vendored in the AZR repo (evaluation/math_eval).

For a non-AZR prompt such as qwen-boxed, `math_eval.py` does, per output:
  1. code = output.rstrip().strip(), cut at the first occurrence of each stop word;
  2. pred = run_execute(code, prompt_type, data_name, azr=False)
     -> parser.extract_answer(code, data_name) -> parser.strip_string(...);
  3. a multiple-choice clean-up when the gold is a letter;
and `evaluate.py` then scores pred against parse_ground_truth(example, data_name) with
`new_math_equal_process` (math_verify on "\\boxed{pred}" vs "\\boxed{gt}"), 3 s timeout each.

Nothing here adds extraction rules; the functions below call the vendored code directly.
"""

import importlib.util
import string
import sys
from concurrent.futures import TimeoutError

from pebble import ProcessPool

from stage1.config import AZR_EVAL_ROOT, STOP_TOKEN_IDS, STOP_WORDS
from stage1.grading import failure_label  # also puts AZR_EVAL_ROOT on sys.path

from parser import choice_answer_clean, run_execute  # noqa: E402

_spec = importlib.util.spec_from_file_location("azr_harness_evaluate", AZR_EVAL_ROOT / "evaluate.py")
_evaluate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _evaluate  # so worker processes can unpickle its functions
_spec.loader.exec_module(_evaluate)
new_math_equal_process = _evaluate.new_math_equal_process

PROMPT_TYPE = "qwen-boxed"
# STOP_WORDS (math_eval.py's base stop words plus the extra ones for any prompt type containing
# "qwen") and STOP_TOKEN_IDS (its qwen2 ids <|im_end|>, <|endoftext|>) come from configs/stage1.yaml.
LETTERS = list(string.ascii_uppercase)[:10]  # math_eval.py
TIMEOUT_SECONDS = 3  # evaluate.py


def harness_code(text: str) -> str:
    code = text.rstrip().strip()
    for stop_word in STOP_WORDS:
        if stop_word in code:
            code = code.split(stop_word)[0].strip()
    return code


def _is_multi_choice(answer: str) -> bool:
    return all(c in LETTERS for c in answer)


def harness_extract(text: str, data_name: str) -> str:
    code = harness_code(text)
    prediction, _ = run_execute(None, code, PROMPT_TYPE, data_name, execute=False, azr=False)
    return prediction or ""


def harness_prediction(text: str, gold: str, data_name: str) -> str:
    """Prediction after math_eval.py's multiple-choice clean-up (a no-op unless gold is letters)."""
    code = harness_code(text)
    prediction = harness_extract(text, data_name)
    if gold in LETTERS and prediction not in LETTERS:
        prediction = choice_answer_clean(code)
    elif _is_multi_choice(gold) and not _is_multi_choice(prediction):
        prediction = "".join(c for c in prediction if c in LETTERS)
    return prediction


def harness_correct(prediction: str, gold: str) -> bool:
    """Single comparison, as evaluate.py does it but without its process pool."""
    return bool(new_math_equal_process((0, prediction, gold)))


def harness_score_batch(pairs: list[tuple[str, str]], workers: int = 8) -> list[bool]:
    """Score (prediction, gold) pairs like evaluate.py: process pool, 3 s timeout -> False."""
    params = [(i, prediction, gold) for i, (prediction, gold) in enumerate(pairs)]
    scores = []
    with ProcessPool(max_workers=workers) as pool:
        iterator = pool.map(new_math_equal_process, params, timeout=TIMEOUT_SECONDS).result()
        while True:
            try:
                scores.append(bool(next(iterator)))
            except StopIteration:
                break
            except TimeoutError:
                scores.append(False)
    return scores


def harness_grade(text: str, gold: str, data_name: str, finish_reason: str) -> dict:
    prediction = harness_prediction(text, gold, data_name)
    correct = harness_correct(prediction, gold)
    return {
        "extracted_answer": prediction,
        "correct": correct,
        "failure_label": failure_label(correct, prediction, finish_reason),
    }
