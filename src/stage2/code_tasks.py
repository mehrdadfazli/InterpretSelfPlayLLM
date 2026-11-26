"""Code-reasoning probe tasks for step 3 (does AZR's math circuitry also serve its code tasks?).

CRUXEval (800 short Python functions) gives the two AZR task types that are pure reasoning:
  o  (deduction)  given f and an input, predict the output
  i  (abduction)  given f and an output, give an input with f(input) == output
Prompts use the same qwen-boxed chat template as the math pipeline, so teacher forcing and patching
are identical. Answers are the last \\boxed{...}. Grading never executes model text: answers are
parsed as Python literals; for abduction, f (from the dataset) is called on the parsed literals in a
separate isolated process with a per-call timeout.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap

from stage1.config import QWEN_BOXED_TEMPLATE

QUESTION = {
    "o": ("Here is a Python function:\n```python\n{code}\n```\n"
          "What does `f({input})` return? Give the answer as a Python literal."),
    "i": ("Here is a Python function:\n```python\n{code}\n```\n"
          "Find an input such that `f(??) == {output}`. Give the arguments of `f` as Python literals "
          "(what goes between the parentheses). If there are several, give any one."),
}


def build_prompt(task: str, rec: dict) -> str:
    return QWEN_BOXED_TEMPLATE.format(input=QUESTION[task].format(**rec))


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, with balanced braces (dict/set literals allowed)."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth, out = start + len("\\boxed{"), 1, []
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
        out.append(ch)
        i += 1
    return None


def _clean(ans: str) -> str:
    ans = ans.strip().strip("`").strip()
    for wrapper in ("\\text{", "\\texttt{", "\\verb|"):
        if ans.startswith(wrapper):
            ans = ans[len(wrapper):].rstrip("}|")
    return ans.replace("\\_", "_").replace("\\{", "{").replace("\\}", "}").replace("\\%", "%")


def parse_output_answer(ans: str):
    """Deduction answer -> Python value (raises ValueError if not a literal)."""
    ans = _clean(ans)
    if "==" in ans:
        ans = ans.split("==")[-1].strip()
    return ast.literal_eval(ans)


def parse_input_answer(ans: str) -> tuple:
    """Abduction answer -> tuple of argument values (raises ValueError if not literals)."""
    ans = _clean(ans)
    if "==" in ans:
        ans = ans.split("==")[0].strip()
    if ans.startswith("f(") and ans.endswith(")"):
        ans = ans[2:-1]
    node = ast.parse(f"_({ans})", mode="eval").body
    if not isinstance(node, ast.Call) or node.keywords:
        raise ValueError("not a positional argument list")
    return tuple(ast.literal_eval(arg) for arg in node.args)


_RUNNER = textwrap.dedent('''
    import ast, json, signal, sys
    payload = json.loads(sys.stdin.read())
    ns = {}
    exec(payload["code"], ns)
    gold = ast.literal_eval(payload["output"])
    def _timeout(*a): raise TimeoutError()
    signal.signal(signal.SIGALRM, _timeout)
    res = []
    for args in payload["args"]:
        if args is None:
            res.append(False); continue
        try:
            signal.alarm(2)
            ok = ns["f"](*ast.literal_eval(args)) == gold
        except BaseException:
            ok = False
        finally:
            signal.alarm(0)
        res.append(bool(ok))
    print(json.dumps(res))
''')


def check_inputs(code: str, gold_output: str, answers: list[str | None], timeout: float = 120) -> list[bool]:
    """Abduction: for each answer, does f(*parsed literals) == gold? One isolated process per call."""
    args = []
    for ans in answers:
        try:
            args.append(repr(parse_input_answer(ans)) if ans is not None else None)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            args.append(None)
    if all(a is None for a in args):
        return [False] * len(answers)
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", _RUNNER],
                              input=json.dumps({"code": code, "output": gold_output, "args": args}),
                              capture_output=True, text=True, timeout=timeout)
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (subprocess.TimeoutExpired, json.JSONDecodeError, IndexError):
        return [False] * len(answers)


def check_outputs(gold_output: str, answers: list[str | None]) -> list[bool]:
    gold = ast.literal_eval(gold_output)
    out = []
    for ans in answers:
        try:
            out.append(ans is not None and parse_output_answer(ans) == gold)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            out.append(False)
    return out


def grade(task: str, rec: dict, texts: list[str]) -> list[dict]:
    answers = [last_boxed(t) for t in texts]
    ok = check_outputs(rec["output"], answers) if task == "o" else check_inputs(rec["code"], rec["output"], answers)
    return [{"answer": a, "correct": bool(c), "label": "correct" if c else ("no_answer" if a is None else "wrong")}
            for a, c in zip(answers, ok)]
