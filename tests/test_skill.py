import pytest

from stage1.skill import answer_type, gsm8k_features, is_code_like, minerva_has_units

POSITIVE = [
    "Let's compute it.\n```python\nx = 3\nprint(x * 2)\n```\nSo the answer is 6.",
    "def f(n):\n    return n * (n + 1) // 2\nf(10) gives 55.",
    "We loop: for i in range(1, 11): total += i, so the sum is 55.",
    "eggs = 16\neaten = 3\nbaked = 4\nleft = eggs - eaten - baked\nSo she sells 9.",
    "Keep halving: while n > 1 we divide by 2, which takes 4 steps.",
]
NEGATIVE = [
    "Janet has 16 eggs. She eats 3 and bakes 4, so 16 - 3 - 4 = 9 remain. \\boxed{18}",
    "Let $x = 5$. Then $2x + 3 = 13$, so the answer is \\boxed{13}.",
    "We have x = 2 and y = 3, hence x + y = 5.",
    "For each integer in the range from 1 to 10, the sum is 55. \\boxed{55}",
    "The function returns to its starting value after 4 steps; print the answer: 4.",
]


@pytest.mark.parametrize("text", POSITIVE)
def test_code_like_positive(text):
    assert is_code_like(text)


@pytest.mark.parametrize("text", NEGATIVE)
def test_code_like_negative(text):
    assert not is_code_like(text)


@pytest.mark.parametrize("gold,kind", [
    ("27", "integer"), ("-4", "integer"), ("6,250", "integer"), ("9.6", "decimal"),
    ("2.19e6", "decimal"), ("\\frac{3}{2}", "fraction"), ("-\\frac{3}{8}", "fraction"),
    ("2-\\sqrt{3}", "expression"), ("2n", "expression"), ("\\frac{1}{s+a}", "expression"),
    ("(3,\\frac{\\pi}{2})", "tuple_or_set"), ("(3,0),(-3,1)", "tuple_or_set"),
    ("\\frac{1}{3},1,9", "tuple_or_set"), ("\\begin{pmatrix}-1/3\\\\2/3\\end{pmatrix}", "tuple_or_set"),
    ("(-\\infty,-5)", "interval"), ("(\\frac{3}{5},\\frac{8}{3}]", "interval"),
    ("(-\\infty,2)\\cup(3,\\infty)", "interval"), ("even", "text"),
])
def test_answer_type(gold, kind):
    assert answer_type(gold) == kind


def test_minerva_units():
    assert minerva_has_units("so \\[ \\boxed{1.6} \\mathrm{~cm} \\]")
    assert minerva_has_units("is $\\boxed{4.49}$ cm.")
    assert minerva_has_units("\\boxed{1.2} arcseconds.")
    assert not minerva_has_units("\\boxed{20.39} \\\\\n\\end{aligned}")
    assert not minerva_has_units("$\\boxed{e^{t} / 3}$ is the solution of the required form.")


def test_gsm8k_features():
    f = gsm8k_features("She has 1,200 apples and 3 bags.", "1200/3 = <<1200/3=400>>400\n#### 400")
    assert f == {"n_calc_steps": 1, "max_number": 1200.0, "n_numbers": 2}
