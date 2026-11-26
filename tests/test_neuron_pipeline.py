"""End-to-end CPU run of the neuron-level pipeline (scores -> sets -> patch fwd / rev / code -> analysis)
on two tiny saved Qwen2 models and fake traces. Checks the plumbing between the scripts; the numerics
are covered by test_neurons.py. Takes about a minute (seven script launches)."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CFG = dict(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
           num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=False)


def fake_problems(prefixes, rng):
    """Traces and divergence rows: 4 read positions per problem, the last one decisive."""
    traces, rows = [], []
    for prefix in prefixes:
        for i in range(3):
            pid = f"{prefix}/{i}"
            prompt = rng.integers(0, 64, 8).tolist()
            output = rng.integers(0, 64, 24).tolist()
            traces.append({"problem_id": pid, "prompt_token_ids": prompt, "output_token_ids": output})
            labels = [("correct", "correct"), ("wrong", "wrong"), ("correct", "correct"), ("wrong", "correct")]
            for t, (base_lab, azr_lab) in zip((3, 7, 12, 18), labels):
                rows.append({"problem_id": pid, "benchmark": prefix, "t": t, "y_t": output[t],
                             "base_token": (output[t] + 1) % 64, "decisive": t == 18,
                             "continuation_label": base_lab, "azr_branch_label": azr_lab})
    return traces, pd.DataFrame(rows)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("neurons")
    torch.manual_seed(0)
    tgt = Qwen2ForCausalLM(Qwen2Config(**CFG)).eval()
    src = copy.deepcopy(tgt)
    g = torch.Generator().manual_seed(1)
    for layer in src.model.layers:
        for lin in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj, layer.self_attn.o_proj):
            lin.weight.data.mul_(1 + 0.2 * torch.randn(lin.weight.shape, generator=g))
    tgt.save_pretrained(tmp / "tgt")
    src.save_pretrained(tmp / "src")
    rng = np.random.default_rng(0)
    for name, prefixes in (("math", ["gsm8k", "math500"]), ("code", ["crux_o", "crux_i"])):
        traces, div = fake_problems(prefixes, rng)
        div.to_parquet(tmp / f"{name}_div.parquet", index=False)
        (tmp / f"{name}_traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))

    env = {**os.environ, "STAGE2_DEVICE": "cpu", "STAGE2_OUTPUT_DIR": str(tmp / "out"),
           "PYTHONPATH": str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    T, S = str(tmp / "tgt"), str(tmp / "src")
    math = ["--div", str(tmp / "math_div.parquet"), "--traces", str(tmp / "math_traces.jsonl")]
    code = ["--div", str(tmp / "code_div.parquet"), "--traces", str(tmp / "code_traces.jsonl"), "--tag", "_code"]
    sets = str(tmp / "out" / "neurons" / "tgt_from_src" / "decisive" / "sets" / "neuron_sets.npz")
    steps = [
        ["stage2_neuron_scores.py", "--target", T, "--source", S, *math],
        ["stage2_neuron_scores.py", "--target", T, "--source", S, *code],
        ["stage2_neuron_sets.py", "--target", T, "--source", S, "--code-tag", "_code", "--ks", "4", "8", "16",
         "--n-random", "3", "--n-random-code", "2", "--n-single", "3"],
        ["stage2_patch.py", "--target", T, "--source", S, "--mode", "sets", "--sets", sets, "--batch", "4", *math],
        ["stage2_patch.py", "--target", S, "--source", T, "--mode", "sets", "--sets", sets, "--batch", "4", *math],
        ["stage2_patch.py", "--target", T, "--source", S, "--mode", "sets", "--sets", sets, "--batch", "4", *code],
        ["stage2_neuron_analyze.py", "--target", T, "--source", S, "--code-tag", "_code", "--n-boot", "200",
         "--report-ks", "8", "--div", str(tmp / "math_div.parquet"), "--code-div", str(tmp / "code_div.parquet")],
    ]
    logs = []
    for step in steps:
        res = subprocess.run([sys.executable, str(REPO / "scripts" / step[0]), *step[1:]], env=env, cwd=REPO,
                             capture_output=True, text=True)
        logs.append(res.stdout + res.stderr)
        assert res.returncode == 0, f"{step[0]} failed:\n{res.stdout}\n{res.stderr}"
    return tmp / "out", logs


def test_scores_written(pipeline):
    out, _ = pipeline
    files = sorted((out / "neurons" / "tgt_from_src" / "decisive" / "scores").glob("*.npz"))
    assert len(files) == 6
    data = np.load(files[0])
    assert data["atp_decisive"].shape == (3, 48) and data["dnorm"].shape == (3, 48)
    assert int(data["n_decisive"]) == 1 and int(data["n_both_correct"]) == 2 and int(data["n_both_wrong"]) == 1


def test_sets_and_halves(pipeline):
    out, _ = pipeline
    sets_dir = out / "neurons" / "tgt_from_src" / "decisive" / "sets"
    spec = json.loads((sets_dir / "neuron_sets.manifest.json").read_text())["sets"]
    halves = json.loads((sets_dir / "halves.json").read_text())
    assert len(halves["math"]["h1"]) + len(halves["math"]["h2"]) == 6 and "code" in halves
    for name in ("all", "mlps", "md_all_k8", "md_h1_k8", "md_h2_k8", "cd_all_k8", "dn_h2_k16", "rnd_md_k8_2",
                 "rnd_cd_k4_1", "one_top_0", "one_rnd_2", "one_neg_1"):
        assert name in spec, name
    assert spec["md_all_k16"]["n_neurons"] == 16


def test_analysis_tables(pipeline):
    out, _ = pipeline
    stem = out / "analysis" / "neurons_tgt_from_src_decisive"
    sets_tab = pd.read_csv(f"{stem}_sets.csv.gz")
    assert set(sets_tab.run) == {"fwd", "rev", "code"}
    allrow = sets_tab[(sets_tab.patch == "all") & (sets_tab.tokens == "decisive")]
    assert np.allclose(allrow.recovery, 1.0)
    curves = pd.read_csv(f"{stem}_curves.csv")
    fwd = curves[(curves.run == "fwd") & (curves.family == "md") & (curves.tokens == "decisive")]
    assert fwd.held_out.notna().all() and fwd.rand_mean.notna().all()
    code = curves[(curves.run == "code") & (curves.family == "md") & (curves.tokens == "decisive")]
    assert code.held_out.notna().all() and code.in_sample.isna().all()  # math ranking: out of sample on code
    assert len(pd.read_csv(f"{stem}_atp_check.csv")) == 9
    assert len(pd.read_csv(f"{stem}_overlap.csv")) > 0
