import importlib.util
from pathlib import Path

import torch

from stage1.step3 import starts_stop_string, stops_generation, token_type

_spec = importlib.util.spec_from_file_location(
    "step3_margins", Path(__file__).resolve().parents[1] / "scripts" / "step3_margins.py")
step3_margins = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step3_margins)


def test_position_stats_matches_full_logits():
    step3_margins.CHUNK = 3
    hidden, weight = torch.randn(7, 4), torch.randn(10, 4)
    targets = torch.randint(0, 10, (7,))
    stats = step3_margins.position_stats(hidden, weight, targets)
    logits = hidden @ weight.T
    for i, y in enumerate(targets.tolist()):
        other = torch.cat([logits[i, :y], logits[i, y + 1:]]).max()
        assert abs(stats["margin"][i] - (logits[i, y] - other)) < 1e-5
        assert abs(stats["logprob"][i] - torch.log_softmax(logits[i], 0)[y]) < 1e-5
    assert (stats["top5_ids"][:, 0] == logits.argmax(1).numpy()).all()


def test_token_types():
    assert token_type(1, " 42") == "number"
    assert token_type(1, " \\frac") == "operator_math"
    assert token_type(1, " =") == "operator_math"
    assert token_type(1, "\\boxed") == "format"
    assert token_type(1, "\n\n") == "format"
    assert token_type(151643, "<|endoftext|>") == "end_of_text"
    assert token_type(1, " the") == "word"
    assert token_type(1, ",") == "punct_space"


def test_stop_detection():
    assert stops_generation(151643, "") == 151643
    assert stops_generation(1, " user") == "user"
    assert stops_generation(1, " the") is None
    assert starts_stop_string(1, " ass")
    assert not starts_stop_string(1, " a")


def test_token_types_markdown_and_latex_fragments():
    assert token_type(1, " **") == "format"
    assert token_type(1, " (\\") == "operator_math"
