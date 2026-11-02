import pytest

from stage1.grading import load_azr_benchmark, prepare_example
from stage1.harness import harness_code, harness_extract, harness_grade, harness_score_batch


@pytest.mark.parametrize("benchmark", ["math500", "minerva_math", "olympiadbench", "gsm8k"])
def test_round_trip(benchmark):
    example = prepare_example(load_azr_benchmark(benchmark)[0], benchmark, 0)
    text = f"Some reasoning.\nThe final answer is $\\boxed{{{example['gold_answer']}}}$."
    result = harness_grade(text, example["gold_answer"], benchmark, "stop")
    assert result["correct"], result


def test_stop_words_trim_like_math_eval():
    assert harness_code("x = 1 \\boxed{1}<|im_end|>\nuser: more") == "x = 1 \\boxed{1}"
    # The harness also cuts at the plain word "user", even inside reasoning.
    assert harness_code("the user wants \\boxed{2}") == "the"


def test_no_box_uses_last_number():
    assert harness_extract("so it is 7 and then 12", "gsm8k") == "12"


def test_score_batch_matches_single():
    assert harness_score_batch([("\\frac{1}{2}", "0.5"), ("3", "4")], workers=2) == [True, False]
