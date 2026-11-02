import pytest

from extract_v2 import extract_v2, find_boxed, grade_v2, has_words
from stage1.grading import grade_text


def answer(inner, think="reasoning"):
    return f"<think>{think}</think> <answer>{inner}</answer>"


def test_gsm8k_260_sentence():
    text = answer(" Carla will need 11 cups of water and soap mixture. ")
    result = grade_v2(text, "11", "gsm8k")
    assert result["rule"] == "answer_number"
    assert result["answer"] == "11"
    assert result["correct"]
    assert not grade_text(text, "11", "gsm8k")[1]  # v1 got this wrong


@pytest.mark.parametrize("inner", [
    r"$(3, \frac{\pi}{2})$",
    r"\[\boxed{(3, \frac{\pi}{2})}\]",
])
def test_polar_point(inner):
    result = grade_v2(answer(inner), r"(3,\frac{\pi}{2})", "math500")
    assert result["correct"], result


def test_polar_point_rules():
    assert extract_v2(answer(r"$(3, \frac{\pi}{2})$"), "math500")["rule"] == "answer_math"
    assert extract_v2(answer(r"\[\boxed{(3, \frac{\pi}{2})}\]"), "math500")["rule"] == "boxed_answer"


@pytest.mark.parametrize(("inner", "gold"), [
    ("1,234", "1234"),
    ("-7", "-7"),
    ("3/4", r"\frac{3}{4}"),
    ("$18.50", "18.5"),
    ("The total is 1,234 dollars.", "1234"),
    ("She has -7 degrees left.", "-7"),
    ("He drank 3/4 of the bottle.", r"\frac{3}{4}"),
    ("It costs $18.50 in total.", "18.5"),
])
def test_numbers(inner, gold):
    result = grade_v2(answer(inner), gold, "gsm8k")
    assert result["correct"], result


def test_gsm8k_gold_with_commas():
    assert grade_v2(answer("The answer is 70,000."), "70,000", "gsm8k")["correct"]


def test_equation_takes_value():
    result = grade_v2(answer("-6 + 0 - 35 = -41"), "-41", "math500")
    assert result["correct"], result


def test_sentence_without_number_is_no_answer():
    result = grade_v2(answer("I could not determine the result."), "5", "math500")
    assert result["rule"] == "none"
    assert result["failure_label"] == "no_answer"


def test_nested_boxed():
    assert find_boxed(r"so \boxed{\frac{\pi}{2}} done") == [(3, r"\frac{\pi}{2}")]
    assert grade_v2(answer(r"\boxed{\frac{\pi}{2}}"), r"\frac{\pi}{2}", "math500")["correct"]


def test_box_after_answer_block():
    text = answer("The maximum profit is $125.") + "\n\\boxed{125}"
    result = grade_v2(text, "125", "gsm8k")
    assert result["rule"] == "boxed_answer"
    assert result["correct"]


def test_think_box_does_not_override_answer_block():
    text = answer("So the answer is 7.", think=r"first guess \boxed{5}, check again")
    result = grade_v2(text, "7", "gsm8k")
    assert result["rule"] == "answer_number"
    assert result["answer"] == "7"
    assert result["think_box_disagrees"]


def test_answer_number_multi_flag():
    result = extract_v2(answer("Peter can go to the movies 3 times with his $42."), "gsm8k")
    assert result["answer"] == "42"
    assert result["answer_number_multi"]
    single = extract_v2(answer("Janet makes $18 every day."), "gsm8k")
    assert not single["answer_number_multi"]


def test_truncated_skips_tail_number():
    text = "We compute 3 + 4 = 7 and then"
    assert extract_v2(text, "gsm8k", "length")["rule"] == "none"
    result = grade_v2(text, "7", "gsm8k", "length")
    assert result["failure_label"] == "truncated"
    assert not result["correct"]


def test_tail_number_without_tags():
    result = grade_v2("We compute 3 + 4 = 7.", "7", "gsm8k", "stop")
    assert result["rule"] == "tail_number"
    assert result["correct"]


def test_tail_number_not_used_with_answer_block():
    assert extract_v2(answer("no idea") + " 7", "gsm8k")["rule"] == "none"


def test_boxed_any_without_answer_block():
    result = grade_v2(r"Thus the result is $\boxed{12}$.", "12", "math500")
    assert result["rule"] == "boxed_any"
    assert result["correct"]


def test_text_dollars_rejected_by_answer_math():
    result = extract_v2(answer(r"18 \text{dollars}"), "gsm8k")
    assert result["rule"] == "answer_number"
    assert result["answer"] == "18"


def test_inline_math_fraction():
    result = grade_v2(answer(r"The answer is $\frac{1}{2}$."), r"\frac{1}{2}", "math500")
    assert result["rule"] == "answer_inline_math"
    assert result["answer"] == r"\frac{1}{2}"
    assert result["correct"]


def test_inline_math_equation():
    result = grade_v2(answer("So $x = 5$."), "5", "math500")
    assert result["rule"] == "answer_inline_math"
    assert result["answer"] == "5"
    assert result["correct"]


def test_has_words():
    assert not has_words(r"\frac{\pi}{2} + \sqrt{3}")
    assert has_words("Carla will need 11 cups")
    assert not has_words(r"1.6\,\text{cm}")
    assert not has_words(r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}")
    assert not has_words("sqrt(15)")
    assert has_words(r"18 \text{dollars}")


def test_matrix_answer():
    text = answer(r" $\begin{pmatrix} \frac{16}{49} \\ \frac{48}{49} \end{pmatrix}$ ")
    result = grade_v2(text, r"\begin{pmatrix}16/49\\48/49\end{pmatrix}", "math500")
    assert result["rule"] == "answer_math"
    assert result["correct"], result


def test_plain_sqrt():
    result = grade_v2(answer(" sqrt(15) "), r"\sqrt{15}", "olympiadbench")
    assert result["rule"] == "answer_math"
    assert result["correct"], result


def test_boxed_with_unit_in_answer_block():
    text = r"<answer>\boxed{1.6}\,\mathrm{cm}</answer>"
    result = grade_v2(text, "1.6", "minerva_math")
    assert result["rule"] == "boxed_answer"
    assert result["correct"]


def test_prices_are_not_inline_math():
    text = answer("The total earnings for the week are $10 * 40 + $12 * 5 = $460. ")
    result = grade_v2(text, "460", "gsm8k")
    assert result["correct"], result


def test_empty_box_from_echoed_prompt_is_skipped():
    text = answer("\n3\n") + "\nAnd your final answer will be extracted automatically by the \\boxed{} tag."
    result = grade_v2(text, "3", "gsm8k")
    assert result["answer"] == "3"
    assert result["correct"]


def test_boxed_text_answer():
    text = answer("\neven\n") + r" Thus the function is \(\boxed{\text{even}}\)."
    result = grade_v2(text, "even", "math500")
    assert result["rule"] == "boxed_answer"
    assert result["correct"], result


def test_currency_symbol_in_box():
    assert grade_v2(answer("€77") + r" \boxed{€77}", "77", "gsm8k")["correct"]


def test_inline_math_list_is_joined():
    text = answer(r" $x=1$, $x=\frac{3+\sqrt{21}}{2}$, and $x=\frac{3-\sqrt{21}}{2}$")
    result = grade_v2(text, r"1,\frac{3+\sqrt{21}}{2},\frac{3-\sqrt{21}}{2}", "olympiadbench")
    assert result["rule"] == "answer_inline_math"
    assert result["correct"], result


@pytest.mark.parametrize(("inner", "gold"), [
    ("Probability = 33 / 100", r"\frac{33}{100}"),
    ("The smallest positive integer k with the given property is k = 2n.", "2n"),
    ("The smallest positive real x is x = 1 + 1 / 35", r"\frac{36}{35}"),
    ("there will be $3000 - $2400 = $600 remaining in the account after 2 years.", "600"),
    ("After it tripled, he had $90 ($30 x 3 = $90).", "90"),
    (r"worth $\frac{1,000,000}{1200} \times 1.50 = \$1,250$.", "1250"),
])
def test_answer_rhs(inner, gold):
    result = grade_v2(answer(inner), gold, "olympiadbench")
    assert result["rule"] == "answer_rhs"
    assert result["correct"], result


def test_nested_answer_blocks_use_last_open_tag():
    text = (r"<answer> <think> x^3 + 3x^2 - 3x^2 + 3x - 6 </think> <answer> x^3 + 3x - 6 "
            "</answer> </answer> </answer>")
    result = grade_v2(text, "x^3+3x-6", "math500")
    assert result["rule"] == "answer_math"
    assert result["correct"], result


def test_escaped_dollar_value():
    result = grade_v2(answer(r" $x = \$36.00$ "), "36", "math500")
    assert result["correct"], result


def test_half_open_interval():
    text = answer(r" $\left(\frac{3}{5}, \frac{8}{3}\right]$")
    assert grade_v2(text, r"(\frac{3}{5},\frac{8}{3}]", "math500")["correct"]
