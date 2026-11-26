"""CPU checks of the attribution scores on a tiny random Qwen2 model (fp32)."""

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from stage2.attribution import (  # noqa: E402
    component_slices, delta_dot, grad_target, sample_loss, score_sample, score_sample_multi, set_trainable,
    target_value, unpack_dump_row,
)
from stage2.patching import Component  # noqa: E402

CFG = dict(vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
           num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=False)


@pytest.fixture()
def model():
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(**CFG, attn_implementation="eager")).eval()


def probes():
    g = torch.Generator().manual_seed(1)
    return [{"input_ids": torch.randint(0, 50, (10,), generator=g).tolist(), "pos": [3, 7], "y": [5, 9], "alt": [6, 1]}]


def test_slices_cover_head_and_mlp(model):
    s = component_slices(model, [Component(1, 2), Component(2, -1)])
    names = [x.name for x in s]
    assert "model.layers.2.mlp.down_proj.weight" in names and "model.layers.1.self_attn.o_proj.weight" in names
    o = [x for x in s if x.name.endswith("o_proj.weight")][0]
    assert (o.dim, o.start, o.stop) == (1, 16, 24)


def test_score_is_first_order_change_in_target(model):
    """score = <dF, -dL> on the subset equals the centered directional derivative of F along -dL.

    The model runs in float64 (Qwen2's RMSNorm and rotary still compute in float32, so F is only
    accurate to ~1e-8); the centered difference cancels the second-order term.
    """
    model = model.double()
    for comps in ([Component(2, -1)], [Component(1, 0)], [Component(1, 0), Component(2, -1)]):
        slices = component_slices(model, comps)
        params = set_trainable(model, slices)
        pr = probes()
        g_f, _ = grad_target(model, pr, params, slices)
        ids = torch.randint(0, 50, (12,), generator=torch.Generator().manual_seed(2))
        adv = torch.full((7,), 0.7, dtype=torch.float64)
        score = score_sample(model, params, slices, g_f, ids, 5, adv)
        sample_loss(model, ids, 5, adv).backward()
        step = {s.name + str(s.dim): s.take(params[s.name].grad).clone() for s in slices}
        for p in params.values():
            p.grad = None
        eps = 1e-3
        vals = []
        for sign in (1, -1):
            with torch.no_grad():
                for s in slices:
                    s.take(params[s.name]).sub_(sign * eps * step[s.name + str(s.dim)])
                vals.append(float(target_value(model, pr)))
                for s in slices:
                    s.take(params[s.name]).add_(sign * eps * step[s.name + str(s.dim)])
        centered = (vals[0] - vals[1]) / (2 * eps)
        assert abs(centered - score) < 0.01 * abs(score), (comps, centered, score)


def test_multi_target_scores_match_single_and_pool_linearly(model):
    """score_sample_multi gives the same score per target as score_sample, and a token-weighted pool of
    group gradients scores like the pooled target (F is a token mean)."""
    model = model.double()
    slices = component_slices(model, [Component(1, 0), Component(2, -1)])
    params = set_trainable(model, slices)
    g = torch.Generator().manual_seed(3)
    a = [{"input_ids": torch.randint(0, 50, (10,), generator=g).tolist(), "pos": [3, 7], "y": [5, 9], "alt": [6, 1]}]
    b = [{"input_ids": torch.randint(0, 50, (9,), generator=g).tolist(), "pos": [4], "y": [2], "alt": [8]}]
    g_a, _ = grad_target(model, a, params, slices)
    g_b, _ = grad_target(model, b, params, slices)
    g_ab, _ = grad_target(model, a + b, params, slices)
    # RMSNorm / rotary still run in float32, so agreement is ~1e-7 relative, not float64 precision
    assert float((g_ab - (2 * g_a + 1 * g_b) / 3).norm() / g_ab.norm()) < 1e-5
    ids = torch.randint(0, 50, (12,), generator=torch.Generator().manual_seed(2))
    adv = torch.full((7,), -0.4, dtype=torch.float64)
    multi = score_sample_multi(model, params, slices, {"a": g_a, "b": g_b}, ids, 5, adv)
    assert multi["a"] == pytest.approx(score_sample(model, params, slices, g_a, ids, 5, adv), rel=1e-9)
    assert multi["b"] == pytest.approx(score_sample(model, params, slices, g_b, ids, 5, adv), rel=1e-9)


def test_delta_dot_predicts_change_in_target(model):
    """<g_F, theta' - theta> over the slices matches F(theta') - F(theta) for a small change of those slices."""
    model = model.double()
    slices = component_slices(model, [Component(1, 0), Component(2, -1)])
    params = set_trainable(model, slices)
    pr = probes()
    g_f, f0 = grad_target(model, pr, params, slices)
    torch.manual_seed(4)
    other = {n: p.detach().clone() for n, p in params.items()}
    for s in slices:
        s.take(other[s.name]).add_(1e-4 * torch.randn_like(s.take(other[s.name])))
    dots, dnorm = delta_dot({"F": g_f}, params, slices, other)
    lin = dots["F"]
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(other[n])
    f1 = float(target_value(model, pr))
    assert dnorm > 0
    assert abs((f1 - f0) - lin) < 0.02 * abs(lin), (f1 - f0, lin)


def test_unpack_dump_row_strips_padding():
    P, R = 6, 5
    d = {"tensors": {
        "prompts": torch.tensor([[0, 0, 11, 12, 13, 14]], dtype=torch.int32),
        "responses": torch.tensor([[21, 22, 23, 0, 0]], dtype=torch.int32),
        "attention_mask": torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.int32),
        "response_mask": torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.int32),
        "advantages": torch.tensor([[0.5, 0.5, 0.5, 0.0, 0.0]], dtype=torch.float16)}}
    ids, n_prompt, adv = unpack_dump_row(d, 0)
    assert ids.tolist() == [11, 12, 13, 14, 21, 22, 23] and n_prompt == 4 and adv.tolist() == [0.5, 0.5, 0.5]


def test_long_dot_matches_plain_dot_in_chunks():
    from stage2.attribution import long_dot
    a, b = torch.randn(10_001, dtype=torch.float64), torch.randn(10_001, dtype=torch.float64)
    assert abs(long_dot(a, b, chunk=1000) - float(a @ b)) < 1e-9
