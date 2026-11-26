"""CPU checks of neuron-level patching and AtP scores on tiny random Qwen2 models (fp32)."""

import copy

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from stage2.neurons import (  # noqa: E402
    atp_scores, capture_mlp_acts, delta_norms, load_neuron_sets, matched_random, save_neuron_sets,
    split_halves, top_k, unflat,
)
from stage2.patching import Component, PatchSet, cache_source, readout, run_patched  # noqa: E402

CFG = dict(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
           num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
           tie_word_embeddings=False)
L, D, I = 3, 32, 48


def tiny(seed: int) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(Qwen2Config(**CFG, attn_implementation="eager")).eval()
    for p in model.parameters():
        if p.dim() == 1:
            p.data.uniform_(0.5, 1.5)
        p.requires_grad_(False)
    return model


def perturbed(model, eps: float, seed: int) -> Qwen2ForCausalLM:
    """A copy whose MLP weights differ by a relative eps (for first-order checks)."""
    g = torch.Generator().manual_seed(seed)
    out = copy.deepcopy(model)
    for layer in out.model.layers:
        for lin in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
            lin.weight.data.mul_(1 + eps * torch.randn(lin.weight.shape, generator=g))
    return out


@pytest.fixture(scope="module")
def setup():
    target, source = tiny(0), tiny(1)
    ids = torch.randint(0, CFG["vocab_size"], (1, 12), generator=torch.Generator().manual_seed(3))
    pos = torch.tensor([4, 7, 11])
    y = ids[0, pos] % CFG["vocab_size"]
    alt = (y + 1) % CFG["vocab_size"]
    return target, source, ids, pos, y, alt


def neurons(layer_units: dict[int, list[int]]) -> dict[int, torch.Tensor]:
    return {l: torch.tensor(u, dtype=torch.long) for l, u in layer_units.items()}


def test_flat_ids_roundtrip():
    ids = np.array([5, 1 * I + 7, 2 * I + 0, 2 * I + 47, 3])
    parts = unflat(ids, I)
    assert sorted(parts) == [0, 1, 2]
    assert parts[0].tolist() == [3, 5] and parts[1].tolist() == [7] and parts[2].tolist() == [0, 47]
    scores = np.arange(L * I, dtype=float).reshape(L, I)
    assert top_k(scores, 3).tolist() == [L * I - 3, L * I - 2, L * I - 1]


def test_all_neurons_equal_mlp_patch(setup):
    target, source, ids, pos, y, alt = setup
    w = target.lm_head.weight
    cache = cache_source(source, ids, neuron_layers=range(L))
    sets = [frozenset({Component(1, -1)}), PatchSet(neurons=neurons({1: list(range(I))})),
            frozenset({Component(0, -1), Component(2, -1)}), PatchSet(neurons=neurons({0: list(range(I)), 2: list(range(I))}))]
    out = run_patched(target, cache, ids, sets, pos, y, alt, w)
    for key in out:
        assert torch.allclose(out[key][0], out[key][1], atol=1e-4)
        assert torch.allclose(out[key][2], out[key][3], atol=1e-4)


def test_neuron_self_patch_is_noop(setup):
    target, _, ids, pos, y, alt = setup
    w = target.lm_head.weight
    cache = cache_source(target, ids, neuron_layers=range(L))
    sets = [frozenset(), PatchSet(neurons=neurons({0: [1, 5], 2: [7]})),
            PatchSet(frozenset({Component(1, 2)}), neurons(({1: list(range(0, I, 3))})))]
    out = run_patched(target, cache, ids, sets, pos, y, alt, w)
    for key in out:
        assert torch.allclose(out[key], out[key][0:1].expand_as(out[key]), atol=1e-4)


def test_last_layer_neuron_patch_equals_contribution_swap(setup):
    """Patching neurons N of the last layer = adding sum_n (a_src,n w_src,n - a_tgt,n w_tgt,n)."""
    target, source, ids, pos, y, alt = setup
    w = target.lm_head.weight
    last, units = L - 1, [2, 9, 30]
    cache = cache_source(source, ids, neuron_layers=[last])
    patched = run_patched(target, cache, ids, [PatchSet(neurons=neurons({last: units}))], pos, y, alt, w)
    a_src = capture_mlp_acts(source, ids)[last][:, units]
    a_tgt = capture_mlp_acts(target, ids)[last][:, units]
    delta = a_src @ source.model.layers[last].mlp.down_proj.weight[:, units].T \
        - a_tgt @ target.model.layers[last].mlp.down_proj.weight[:, units].T
    h = target.model.layers[last].mlp.register_forward_hook(lambda m, a, o: o + delta)
    with torch.no_grad():
        hidden = target.model(input_ids=ids).last_hidden_state
    h.remove()
    expected = readout(hidden, w, pos, y, alt)
    assert torch.allclose(patched["margin"], expected["margin"], atol=1e-4)
    assert torch.allclose(patched["logit_diff"], expected["logit_diff"], atol=1e-4)


def test_batch_rows_match_single_row_runs_with_neurons(setup):
    target, source, ids, pos, y, alt = setup
    w = target.lm_head.weight
    cache = cache_source(source, ids, neuron_layers=range(L))
    sets = [PatchSet(neurons=neurons({0: [3]})), frozenset({Component(1, 0)}),
            PatchSet(frozenset({Component(2, 1)}), neurons({1: [0, 4, 8], 2: [11]})),
            PatchSet(neurons=neurons({1: list(range(20))})), frozenset()]
    batched = run_patched(target, cache, ids, sets, pos, y, alt, w)
    for i, s in enumerate(sets):
        single = run_patched(target, cache, ids, [s], pos, y, alt, w)
        assert torch.allclose(batched["margin"][i], single["margin"][0], atol=1e-4)


def test_mlp_and_neurons_in_one_layer_raise(setup):
    target, source, ids, pos, y, alt = setup
    cache = cache_source(source, ids, neuron_layers=[1])
    with pytest.raises(ValueError, match="both its whole MLP"):
        run_patched(target, cache, ids, [PatchSet(frozenset({Component(1, -1)}), neurons({1: [0]}))],
                    pos, y, alt, target.lm_head.weight)
    with pytest.raises(ValueError, match="no MLP activations"):
        run_patched(target, cache, ids, [PatchSet(neurons=neurons({2: [0]}))], pos, y, alt, target.lm_head.weight)


def fp64_rmsnorm(self, x):
    """Qwen2RMSNorm without its internal fp32 cast, so an fp64 model is fp64 throughout."""
    return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))


def test_atp_matches_small_patch_effects(setup, monkeypatch):
    """For a source close to the target, AtP equals the actual single-neuron patch effects to first order,
    and its layer sum equals the actual whole-MLP patch effect. Needs true fp64 (HF's RMSNorm casts to
    fp32, which puts a ~3e-8 floor under the actual effects), so: fp64, SDPA attention, fp64 RMSNorm.
    The error of AtP then scales as eps^2 (about 5e-13 here at eps = 1e-3)."""
    from transformers.models.qwen2 import modeling_qwen2
    monkeypatch.setattr(modeling_qwen2.Qwen2RMSNorm, "forward", fp64_rmsnorm)
    _, _, ids, pos, y, alt = setup
    torch.manual_seed(0)
    target = Qwen2ForCausalLM(Qwen2Config(**CFG, attn_implementation="sdpa")).eval()
    for p in target.parameters():
        if p.dim() == 1:
            p.data.uniform_(0.5, 1.5)
        p.requires_grad_(False)
    target = target.double()
    source = perturbed(target, eps=1e-3, seed=7)
    w = target.lm_head.weight
    masks = {"a": torch.tensor([True, False, True]), "b": torch.tensor([False, True, False])}
    src_acts = capture_mlp_acts(source, ids)
    src_w = [layer.mlp.down_proj.weight for layer in source.model.layers]
    scores, tgt_acts = atp_scores(target, src_acts, src_w, ids, pos, y, alt, masks, w)
    cache = cache_source(source, ids, neuron_layers=range(L))
    units = [(0, 3), (0, 40), (1, 17), (2, 5), (2, 33)]
    sets = [frozenset()] + [PatchSet(neurons=neurons({l: [n]})) for l, n in units] \
        + [frozenset({Component(l, -1)}) for l in range(L)]
    out = run_patched(target, cache, ids, sets, pos, y, alt, w)["logit_diff"].double()
    effect = out[1:] - out[0]
    for name, m in masks.items():
        actual = effect[:, m].sum(1)
        pred_units = torch.tensor([scores[name][l, n] for l, n in units], dtype=torch.float64)
        pred_layers = torch.tensor(scores[name].sum(1), dtype=torch.float64)
        pred = torch.cat([pred_units, pred_layers])
        scale = pred.abs().max()
        assert scale > 0
        assert torch.allclose(actual, pred, atol=1e-4 * float(scale)), (name, actual, pred)
    assert len(tgt_acts) == L and tgt_acts[0].shape == (ids.shape[1], I)


def test_delta_norms_match_direct_computation(setup):
    target, source, ids, *_ = setup
    src_acts, tgt_acts = capture_mlp_acts(source, ids), capture_mlp_acts(target, ids)
    src_w = [layer.mlp.down_proj.weight for layer in source.model.layers]
    dn = delta_norms(target, src_acts, tgt_acts, src_w)
    l, n = 1, 13
    direct = (src_acts[l][:, n, None] * src_w[l][:, n] - tgt_acts[l][:, n, None]
              * target.model.layers[l].mlp.down_proj.weight[:, n]).norm(dim=1).sum()
    assert dn.shape == (L, I)
    assert abs(dn[l, n] - float(direct)) < 1e-4 * max(1.0, float(direct))


def test_matched_random_counts_and_disjointness():
    rng = np.random.default_rng(0)
    top = np.array([0 * I + 1, 0 * I + 2, 2 * I + 5])
    r = matched_random(top, I, rng)
    assert {l: len(u) for l, u in unflat(r, I).items()} == {0: 2, 2: 1}
    assert not set(r.tolist()) & set(top.tolist())
    forced = np.arange(0, I // 2 + 1)  # more than half of layer 0
    assert matched_random(forced, I, rng) is None


def test_split_halves_is_balanced_and_deterministic():
    pids = [f"gsm8k/{i}" for i in range(7)] + [f"math500/{i}" for i in range(5)] + ["minerva/1"]
    h1, h2 = split_halves(pids, seed=0)
    assert sorted(h1 + h2) == sorted(pids) and not set(h1) & set(h2)
    assert abs(len(h1) - len(h2)) <= 1
    for bench in ("gsm8k", "math500"):
        n1, n2 = sum(p.startswith(bench) for p in h1), sum(p.startswith(bench) for p in h2)
        assert abs(n1 - n2) <= 1
    assert split_halves(pids, seed=0) == (h1, h2)


def test_save_load_neuron_sets_roundtrip(tmp_path):
    path = tmp_path / "s.npz"
    sets = {"a": np.array([1, I + 2]), "b": np.zeros(0, np.int64), "c": np.array([2 * I])}
    manifest = {"a": {"kind": "top"}, "b": {"kind": "component", "components": ["L1.H2", "L0.MLP"]},
                "c": {"kind": "combo", "components": ["L2.H0"]}}
    save_neuron_sets(path, sets, manifest)
    loaded = dict(load_neuron_sets(path, I))
    assert list(loaded) == ["a", "b", "c"]
    assert {l: v.tolist() for l, v in loaded["a"].neurons.items()} == {0: [1], 1: [2]}
    assert loaded["b"].components == frozenset({Component(1, 2), Component(0, -1)}) and not loaded["b"].neurons
    assert loaded["c"].n_neurons == 1 and Component(2, 0) in loaded["c"].components
