from stage2.code_tasks import build_prompt, grade, last_boxed, parse_input_answer

REC = {"code": "def f(nums):\n    return sorted(set(nums))", "input": "[3, 1, 3]", "output": "[1, 3]", "id": "x"}


def test_last_boxed_balanced():
    assert last_boxed(r"a \boxed{1} b \boxed{{'a': {1, 2}}}") == "{'a': {1, 2}}"
    assert last_boxed("no box") is None
    assert last_boxed(r"\boxed{unclosed") is None


def test_parse_input_answer_forms():
    assert parse_input_answer("[1, 2], 3") == ([1, 2], 3)
    assert parse_input_answer("f([1, 2], 3) == 5") == ([1, 2], 3)
    assert parse_input_answer("`'ab'`") == ("ab",)


def test_parse_input_answer_rejects_code():
    import pytest
    with pytest.raises(ValueError):
        parse_input_answer("__import__('os').system('true')")


def test_grade_output_task():
    texts = [r"so \boxed{[1, 3]}", r"\boxed{[3, 1]}", "nothing", r"\boxed{f([3,1,3]) == [1, 3]}"]
    labels = [g["label"] for g in grade("o", REC, texts)]
    assert labels == ["correct", "wrong", "no_answer", "correct"]


def test_grade_input_task_executes_f_on_literals_only():
    texts = [r"\boxed{[1, 3, 3]}", r"\boxed{[2]}", r"\boxed{__import__('os').getcwd()}",
             r"\boxed{f([3, 1]) == [1, 3]}"]
    assert [g["correct"] for g in grade("i", REC, texts)] == [True, False, False, True]


def test_grade_input_task_timeout_is_wrong():
    rec = {"code": "def f(x):\n    while True:\n        pass", "output": "1"}
    assert [g["correct"] for g in grade("i", rec, [r"\boxed{1}"])] == [False]


def test_prompt_uses_qwen_boxed_template():
    p = build_prompt("o", REC)
    assert p.startswith("<|im_start|>system") and "f([3, 1, 3])" in p and p.endswith("<|im_start|>assistant\n")
