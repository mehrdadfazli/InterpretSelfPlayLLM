import pytest

from stage1.grading import (
    extract_azr_prediction, failure_label, grade_text, load_azr_benchmark, math_equal,
    prepare_example,
)


@pytest.mark.parametrize(
    ("prediction", "gold"),
    [
        (r"\frac{1}{2}", r"\frac12"),
        (r"2\sqrt{3}", r"\sqrt{12}"),
        ("0.5", r"\frac{1}{2}"),
        ("4.5e33", "4.5e33"),
    ],
)
def test_math_verify_equivalence(prediction, gold):
    assert math_equal(prediction, gold)


@pytest.mark.parametrize("benchmark", ["math500", "minerva_math", "olympiadbench"])
def test_official_benchmark_round_trip(benchmark):
    raw = load_azr_benchmark(benchmark)[0]
    example = prepare_example(raw, benchmark, 0)
    output = rf"<think>test</think><answer>\boxed{{{example['gold_answer']}}}</answer>"
    extracted, correct = grade_text(output, example["gold_answer"], benchmark)
    assert extracted
    assert correct


def test_minerva_answer_with_unit_is_graded():
    output = r"<answer>\boxed{1.6}\,\mathrm{cm}</answer>"
    assert extract_azr_prediction(output, "minerva_math") == r"\boxed{1.6}"
    assert grade_text(output, "1.6", "minerva_math")[1]


def test_missing_answer_is_extraction_failure():
    extracted, correct = grade_text("No tagged or boxed result.", "1", "math500")
    assert extracted == ""
    assert not correct


@pytest.mark.parametrize(
    ("correct", "answer", "finish_reason", "expected"),
    [
        (True, "1", "stop", "correct"),
        (False, "2", "stop", "wrong"),
        (False, "", "stop", "no_answer"),
        (True, "1", "length", "truncated"),
        (False, "", "length", "truncated"),
    ],
)
def test_failure_labels(correct, answer, finish_reason, expected):
    assert failure_label(correct, answer, finish_reason) == expected

