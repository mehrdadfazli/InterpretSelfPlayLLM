"""CPU checks of the cross-model patching hooks on tiny random Qwen2 models (fp32)."""

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from stage2.patching import (  # noqa: E402
    Component, all_components, cache_source, head_contributions, run_patched,
)

CFG = dict(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
           num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
           tie_word_embeddings=False)


def tiny(seed: int) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(Qwen2Config(**CFG, attn_implementation="eager")).eval()
    # random (non-default) norm weights so the test is not trivially symmetric
    for p in model.parameters():
        if p.dim() == 1:
            p.data.uniform_(0.5, 1.5)
    return model


@pytest.fixture(scope="module")
def setup():
    target, source = tiny(0), tiny(1)
    ids = torch.randint(0, CFG["vocab_size"], (1, 12), generator=torch.Generator().manual_seed(3))
    pos = torch.tensor([4, 7, 11])
    y = ids[0, pos + 1 - 1] % CFG["vocab_size"]  # any tokens
    alt = (y + 1) % CFG["vocab_size"]
    return target, source, ids, pos, y, alt


def clean_readout(model, ids, pos, y, alt, lm_weight):
    return run_patched(model, None, ids, [frozenset()], pos, y, alt, lm_weight)


def test_component_names_roundtrip():
    comps = all_components(3, 4)
    assert len(comps) == 3 * 5
    assert all(Component.parse(c.name) == c for c in comps)


def test_head_contributions_sum_to_o_proj(setup):
    target, _, ids, *_ = setup
    contrib = head_contributions(target, ids, 1)
    grabbed = {}
    h = target.model.layers[1].self_attn.o_proj.register_forward_hook(
        lambda m, a, o: grabbed.__setitem__("o", o[0]))
    with torch.no_grad():
        target.model(input_ids=ids)
    h.remove()
    assert torch.allclose(contrib.sum(0), grabbed["o"], atol=1e-5)


def test_self_patch_is_noop(setup):
    target, _, ids, pos, y, alt = setup
    w = target.lm_head.weight
    cache = cache_source(target, ids)
    sets = [frozenset(), frozenset({Component(0, 1)}), frozenset({Component(2, -1)}),
            frozenset(all_components(3, 4))]
    out = run_patched(target, cache, ids, sets, pos, y, alt, w)
    for key in out:
        assert torch.allclose(out[key], out[key][0:1].expand_as(out[key]), atol=1e-4)


def test_patch_all_reproduces_source_when_embed_and_head_shared(setup):
    target, source, ids, pos, y, alt = setup
    shared = tiny(0)  # target body, but embeddings / final norm / lm_head of the source
    shared.load_state_dict(target.state_dict())
    shared.model.embed_tokens.weight.data.copy_(source.model.embed_tokens.weight.data)
    shared.model.norm.weight.data.copy_(source.model.norm.weight.data)
    shared.lm_head.weight.data.copy_(source.lm_head.weight.data)
    w = source.lm_head.weight
    cache = cache_source(source, ids)
    patched = run_patched(shared, cache, ids, [frozenset(all_components(3, 4))], pos, y, alt, w)
    expected = clean_readout(source, ids, pos, y, alt, w)
    unpatched = clean_readout(shared, ids, pos, y, alt, w)
    assert torch.allclose(patched["margin"], expected["margin"], atol=1e-4)
    assert not torch.allclose(unpatched["margin"], expected["margin"], atol=1e-2)


def test_batch_rows_match_single_row_runs(setup):
    target, source, ids, pos, y, alt = setup
    w = target.lm_head.weight
    cache = cache_source(source, ids)
    sets = [frozenset({c}) for c in all_components(3, 4)[:7]] + [frozenset({Component(1, 0), Component(1, 3)})]
    batched = run_patched(target, cache, ids, sets, pos, y, alt, w)
    for i, s in enumerate(sets):
        single = run_patched(target, cache, ids, [s], pos, y, alt, w)
        assert torch.allclose(batched["margin"][i], single["margin"][0], atol=1e-4)


def test_head_patch_equals_weight_and_activation_swap_in_last_layer(setup):
    """Patching head h of the last layer = adding (src - tgt) head contribution to the residual."""
    target, source, ids, pos, y, alt = setup
    w = target.lm_head.weight
    last, head = 2, 3
    cache = cache_source(source, ids)
    patched = run_patched(target, cache, ids, [frozenset({Component(last, head)})], pos, y, alt, w)
    src_c = head_contributions(source, ids, last)[head]
    tgt_c = head_contributions(target, ids, last)[head]
    delta = src_c - tgt_c
    h = target.model.layers[last].self_attn.o_proj.register_forward_hook(lambda m, a, o: o + delta)
    with torch.no_grad():
        hidden = target.model(input_ids=ids).last_hidden_state
    h.remove()
    from stage2.patching import readout
    expected = readout(hidden, w, pos, y, alt)
    assert torch.allclose(patched["margin"], expected["margin"], atol=1e-4)
