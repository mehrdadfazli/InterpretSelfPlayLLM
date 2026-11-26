"""control_diagnostics on the committed 7B top-k control file and on a toy file."""

import json
from pathlib import Path

import pytest

from stage2.analysis import control_diagnostics

SETS = Path(__file__).resolve().parents[1] / "outputs/stage2/sets/base_from_azr_decisive_decisive_topk_controls.json"


def test_toy_forced_draw_is_invalid():
    sets = {"top2": ["L1.MLP", "L2.MLP"],
            "randkind2_0": ["L0.MLP", "L3.MLP"], "randkind2_1": ["L3.MLP", "L0.MLP"],
            "randband2_0": ["L0.MLP", "L3.MLP"], "randband2_1": ["L0.MLP", "L3.MLP"]}
    d = control_diagnostics(sets, n_layers=4).set_index("control")
    assert not d.loc["randkind", "valid"]          # 2 MLPs drawn from a pool of 2
    assert not d.loc["randband", "valid"]          # one distinct subset
    assert d.loc["randkind", "n_distinct_sets"] == 1 and d.loc["randband", "p_floor_distinct"] == 0.5


@pytest.mark.skipif(not SETS.exists(), reason="7B control file not present")
def test_committed_7b_controls():
    d = control_diagnostics(json.loads(SETS.read_text()), n_layers=28).set_index(["k", "control"])
    assert d.loc[(16, "randband"), "n_distinct_mlp_subsets"] == 1
    assert d.loc[(16, "randkind"), "draws_with_last_mlp"] == 94
    assert d.loc[(8, "randband"), "draws_with_last_mlp"] == 51 and d.loc[(8, "randband"), "band_widened"]
    valid = d[d.valid].index.tolist()
    assert valid == [(1, "randkind"), (1, "randband"), (2, "randkind"), (2, "randband"),
                     (4, "randkind"), (4, "randband"), (8, "randkind")]
