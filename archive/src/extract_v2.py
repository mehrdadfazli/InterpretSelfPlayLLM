r"""v2 answer extraction: tolerant of sentences inside <answer> blocks.

Rules are tried in order; the first that yields an answer wins and is recorded as `rule`:

1. boxed_answer       last non-empty \boxed{} inside the last <answer> block or after it
2. answer_math        the whole last <answer> block, if it is a math expression (no words)
3. answer_inline_math last $...$ / \(...\) / \[...\] segment in that block, if it has no words;
                      a list of segments separated only by commas/"and"/"or" is joined
4. answer_rhs         right-hand side of the last `=` in that block, if it is math; otherwise the
                      number right after that `=` ("... = $600 remaining after 2 years" -> 600)
5. answer_number      last number inside that block
6. boxed_any          last \boxed{} anywhere, only when no answer block yields anything
7. tail_number        last number in the output; only with no box, no answer block, and not truncated
8. none

"The last <answer> block" starts at the last `<answer>` tag, as in the v1 AZR extractor.
Every candidate is passed through the official `strip_string`, as v1 does.
"""

import re
from typing import Optional

from math_verify import parse as math_parse

from stage1.grading import failure_label, math_equal

from parser import STRIP_EXCEPTIONS, strip_string  # noqa: E402  (path set by stage1.grading)

RULES = [
    "boxed_answer", "answer_math", "answer_inline_math", "answer_rhs", "answer_number",
    "boxed_any", "tail_number", "none",
]

NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?|[-+]?\.\d+")
LATEX_COMMAND_RE = re.compile(r"\\(?:begin|end)\{[A-Za-z*]+\}|\\[A-Za-z]+")
WORD_RE = re.compile(r"[A-Za-z]{3,}")
# Function names models write without a backslash, e.g. "sqrt(15)"; these are not prose.
MATH_WORDS = {
    "sqrt", "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "log", "exp", "inf", "infty", "max", "min", "gcd", "lcm", "mod",
}
# A single-$ segment may not start or end with whitespace, so "$10 * 4 + $12" (two prices)
# is not read as the math segment "10 * 4 + ".
INLINE_MATH_RE = re.compile(
    r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<!\\)\$(?!\s)([^$]+?)(?<![\s\\])\$", re.DOTALL
)
LIST_SEPARATOR_RE = re.compile(r"(?:[\s,;.]|\band\b|\bor\b)*", re.IGNORECASE)
DANGLING_RE = re.compile(r"(^[*/=^,)]|[-+*/=^,(]$)")
SIMPLE_FRAC_RE = re.compile(r"\\[dt]?frac\{\s*(-?\d+)\s*\}\{\s*(-?\d+)\s*\}")
CURRENCY_RE = re.compile(r"[€£¥]")
ANSWER_OPEN, ANSWER_CLOSE = "<answer>", "</answer>"


def find_boxed(text: str) -> list[tuple[int, str]]:
    r"""(start, content) for every balanced, non-empty \boxed{...}, \fbox{...} or `\boxed x`."""
    found = []
    for match in re.finditer(r"\\(?:boxed|fbox)", text):
        start, i = match.start(), match.end()
        content = ""
        if i < len(text) and text[i] == "{":
            depth = 0
            for j in range(i, len(text)):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        content = text[i + 1:j]
                        break
        elif i < len(text) and text[i] == " ":
            content = re.split(r"[$\s]", text[i + 1:], maxsplit=1)[0]
        if content.strip():  # skip e.g. the prompt's "by the \boxed{} tag" echoed back
            found.append((start, content))
    return found


def find_answer_blocks(text: str) -> list[tuple[int, int, str]]:
    """(start, end, inner) for each <answer> tag; a block runs to the next </answer> or the end.

    Blocks may nest or overlap; the last block starts at the last <answer> tag.
    """
    blocks = []
    for match in re.finditer(re.escape(ANSWER_OPEN), text):
        inner_start = match.end()
        close = text.find(ANSWER_CLOSE, inner_start)
        end = len(text) if close < 0 else close
        blocks.append((match.start(), end, text[inner_start:end]))
    return blocks


def has_words(expr: str) -> bool:
    """True if expr has a run of 3+ letters outside LaTeX command names (i.e. looks like prose)."""
    words = WORD_RE.findall(LATEX_COMMAND_RE.sub(" ", expr))
    return any(word.lower() not in MATH_WORDS for word in words)


def _strip_delimiters(expr: str) -> str:
    expr = expr.strip()
    for left, right in [("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")]:
        if expr.startswith(left) and expr.endswith(right) and len(expr) >= len(left) + len(right):
            expr = expr[len(left):len(expr) - len(right)].strip()
    return expr.rstrip(".").strip()


def _parses(expr: str) -> bool:
    try:
        return bool(math_parse("\\boxed{" + expr + "}"))
    except Exception:
        return False


def _clean(expr: str, benchmark: str) -> str:
    return strip_string(CURRENCY_RE.sub("", expr), skip_unit=benchmark in STRIP_EXCEPTIONS)


def _balanced(expr: str) -> bool:
    # ( and [ are pooled so half-open intervals like (a, b] count as balanced.
    opens = expr.count("(") + expr.count("[")
    closes = expr.count(")") + expr.count("]")
    return opens == closes and expr.count("{") == expr.count("}")


def _math_candidate(expr: str, benchmark: str) -> Optional[str]:
    expr = CURRENCY_RE.sub("", _strip_delimiters(expr)).replace("\\$", "").replace("π", "\\pi")
    # A currency sign before a number is fine; any other `$` left means prose mixed with math.
    expr = re.sub(r"^\\?\$(?=\s*[-+]?[\d.])", "", expr).strip()
    if (not expr or "$" in expr or has_words(expr) or DANGLING_RE.search(expr)
            or not _balanced(expr) or not _parses(expr)):
        return None
    return _clean(expr, benchmark) or None


def _inline_math(inner: str, benchmark: str, pick) -> Optional[str]:
    matches = list(INLINE_MATH_RE.finditer(inner))
    if not matches:
        return None
    segments = [next(g for g in m.groups() if g is not None) for m in matches]
    rest = _outside(inner, matches)
    if len(segments) > 1 and LIST_SEPARATOR_RE.fullmatch(rest):
        parts = [_math_candidate(seg, benchmark) for seg in segments]
        if all(parts):
            return ",".join(parts)
    return _math_candidate(pick(segments), benchmark)


def _outside(inner: str, matches) -> str:
    pieces, pos = [], 0
    for match in matches:
        pieces.append(inner[pos:match.start()])
        pos = match.end()
    pieces.append(inner[pos:])
    return "".join(pieces)


def _rhs(inner: str, benchmark: str) -> Optional[str]:
    plain = inner.replace("\\$", " ").replace("\\(", " ").replace("\\)", " ").replace("$", " ")
    if "=" not in plain:
        return None
    rhs = plain.rsplit("=", 1)[1]
    candidate = _math_candidate(rhs, benchmark)
    if candidate:
        return candidate
    leading = re.match(r"\s*(?:" + NUMBER_RE.pattern + r")", CURRENCY_RE.sub("", rhs))
    return leading.group(0).strip().replace(",", "") if leading else None


def _numbers(segment: str) -> list[str]:
    cleaned = SIMPLE_FRAC_RE.sub(r"\1/\2", segment)
    cleaned = cleaned.replace("\\$", " ").replace("$", " ").replace("\\%", " ").replace("%", " ")
    return [n.replace(",", "") for n in NUMBER_RE.findall(cleaned)]


def _boxed_answer(content: str, benchmark: str) -> str:
    return _clean(content.strip(), benchmark)


def _distinct_numbers(numbers: list[str]) -> int:
    values = set()
    for n in numbers:
        try:
            if "/" in n:
                a, b = n.split("/")
                values.add(float(a) / float(b) if float(b) else n)
            else:
                values.add(float(n))
        except ValueError:
            values.add(n)
    return len(values)


def _from_block(inner: str, benchmark: str, pick, result: dict) -> None:
    for rule, finder in [
        ("answer_math", lambda: _math_candidate(inner, benchmark)),
        ("answer_inline_math", lambda: _inline_math(inner, benchmark, pick)),
        ("answer_rhs", lambda: _rhs(inner, benchmark)),
    ]:
        candidate = finder()
        if candidate:
            result.update(answer=candidate, rule=rule)
            return
    numbers = _numbers(CURRENCY_RE.sub(" ", inner))
    if numbers:
        result.update(answer=pick(numbers), rule="answer_number",
                      answer_number_multi=_distinct_numbers(numbers) > 1)


def extract_v2(text: str, benchmark: str, finish_reason: str = "stop",
               which: str = "last") -> dict:
    """Return {answer, rule, answer_number_multi, think_box_disagrees}."""
    pick = (lambda xs: xs[-1]) if which == "last" else (lambda xs: xs[0])
    boxes = find_boxed(text)
    blocks = find_answer_blocks(text)
    result = {"answer": "", "rule": "none", "answer_number_multi": False,
              "think_box_disagrees": False}

    if blocks:
        start, end, inner = pick(blocks)
        later_boxes = [b for b in boxes if b[0] >= start]
        if which == "first":
            later_boxes = [b for b in later_boxes if b[0] < end + len(ANSWER_CLOSE)] or later_boxes
        if later_boxes:
            result.update(answer=_boxed_answer(pick(later_boxes)[1], benchmark), rule="boxed_answer")
        else:
            _from_block(inner, benchmark, pick, result)
        if result["answer"]:
            think_boxes = [b for b in boxes if b[0] < start]
            if think_boxes:
                think = _boxed_answer(think_boxes[-1][1], benchmark)
                result["think_box_disagrees"] = (
                    think != result["answer"] and not math_equal(result["answer"], think)
                )
            return result

    if boxes:
        result.update(answer=_boxed_answer(pick(boxes)[1], benchmark), rule="boxed_any")
    elif not blocks and finish_reason != "length":
        numbers = _numbers(text)
        if numbers:
            result.update(answer=pick(numbers), rule="tail_number")
    return result


def _unbox(answer: str) -> str:
    match = re.fullmatch(r"\\boxed\{(.*)\}", answer.strip())
    return match.group(1) if match else answer


def numeric_equal(prediction: str, gold: str) -> bool:
    try:
        return float(_unbox(prediction).replace(",", "")) == float(str(gold).replace(",", ""))
    except ValueError:
        return False


def is_correct_v2(answer: str, gold: str, benchmark: str) -> bool:
    if not answer:
        return False
    if math_equal(answer, gold):
        return True
    return benchmark == "gsm8k" and numeric_equal(answer, gold)


def grade_v2(text: str, gold: str, benchmark: str, finish_reason: str = "stop",
             which: str = "last") -> dict:
    """extract_v2 plus `correct` and the (unchanged) failure label."""
    result = extract_v2(text, benchmark, finish_reason, which=which)
    correct = is_correct_v2(result["answer"], gold, benchmark)
    result["correct"] = correct
    result["failure_label"] = failure_label(correct, result["answer"], finish_reason)
    return result


def starts_with_assistant(text: str) -> bool:
    return text.lstrip().startswith("Assistant:")


def load_graded(path, grades: str = "v1"):
    """Load a results.jsonl; with grades="v2", swap in the v2 sidecar grades.

    The v1 columns are kept as `correct_v1`, `failure_label_v1` and `extracted_answer_v1`.
    """
    import pandas as pd

    frame = pd.read_json(path, lines=True)
    if grades == "v1":
        return frame
    sidecar = pd.read_json(path.with_name("grades_v2.jsonl"), lines=True)
    if len(sidecar) != len(frame) or not (
        (sidecar.problem_id.values == frame.problem_id.values).all()
        and (sidecar.sample_idx.values == frame.sample_idx.values).all()
    ):
        raise RuntimeError(f"{path}: grades_v2.jsonl is not row-aligned; re-run regrade_v2.py")
    for column in ["correct", "failure_label", "extracted_answer"]:
        frame[f"{column}_v1"] = frame[column]
    frame["correct"] = sidecar.correct_v2.values
    frame["failure_label"] = sidecar.failure_label_v2.values
    frame["extracted_answer"] = sidecar.extracted_answer_v2.values
    for column in ["extract_rule", "answer_number_multi", "think_box_disagrees",
                   "starts_with_assistant"]:
        frame[column] = sidecar[column].values
    return frame
