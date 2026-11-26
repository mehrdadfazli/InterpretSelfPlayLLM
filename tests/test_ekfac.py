"""CPU checks of the EK-FAC blocks on a tiny random Qwen2 model (float64)."""

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from stage2.attribution import component_slices, flat_grad, set_trainable, zero_grads  # noqa: E402
from stage2.ekfac import EKFAC, Capture, blocks_from_slices, fisher_backward  # noqa: E402
from stage2.patching import Component  # noqa: E402

CFG = dict(vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
           num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=False)
COMPS = [Component(1, 2), Component(2, -1)]  # one head (q rows + bias, o columns) and one MLP


def setup(n_seq=6):
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(**CFG, attn_implementation="eager")).eval().double()
    slices = component_slices(model, COMPS)
    params = set_trainable(model, slices)
    blocks = blocks_from_slices(model, slices)
    g = torch.Generator().manual_seed(1)
    seqs = [(torch.randint(0, 50, (int(torch.randint(8, 14, (1,), generator=g)),), generator=g), 4) for _ in range(n_seq)]
    return model, slices, params, blocks, seqs


def fit(model, params, blocks, seqs, **kw):
    ek = EKFAC(blocks, dtype=torch.float64, **kw)
    cap = Capture(model, [b.module for b in blocks])
    labels = []
    for ids, n_prompt in seqs:
        labels.append(fisher_backward(model, ids, n_prompt, generator=torch.Generator().manual_seed(len(labels))))
        ek.add_factors(cap)
        cap.clear()
        zero_grads(params)
    ek.eigendecompose()
    return ek, cap, labels


def test_blocks_cover_the_flat_vector_and_attach_the_bias():
    model, slices, params, blocks, _ = setup()
    names = {(b.module.split(".")[-1], b.rows, b.cols, b.b_off is not None) for b in blocks}
    assert ("q_proj", (16, 24), None, True) in names and ("o_proj", None, (16, 24), False) in names
    assert ("down_proj", None, None, False) in names
    n = sum(b.out_dim * b.in_dim + (b.out_dim if b.b_off is not None else 0) for b in blocks)
    assert n == sum(s.take(params[s.name]).numel() for s in slices)


def test_captured_factors_reproduce_the_weight_gradient_and_lambda():
    """sum_t g_t a_t^T from the hooks equals autograd's gradient of each block, so Lambda is the mean
    squared per-sequence gradient in the Kronecker eigenbasis."""
    model, slices, params, blocks, seqs = setup()
    ek, cap, labels = fit(model, params, blocks, seqs)
    expect = [torch.zeros_like(l) for l in ek.lam]
    for (ids, n_prompt), y in zip(seqs, labels):
        fisher_backward(model, ids, n_prompt, labels=y)
        flat = flat_grad(params, slices)
        for i, b in enumerate(blocks):
            a, g = ek._ag(i, cap)
            G = flat[b.w_off:b.w_off + b.out_dim * b.in_dim].view(b.out_dim, b.in_dim)
            if b.b_off is not None:
                G = torch.cat([G, flat[b.b_off:b.b_off + b.out_dim][:, None]], dim=1)
            assert torch.allclose(g.T @ a, G, rtol=1e-6, atol=1e-9), b.module
            expect[i] += (ek.QS[i].T @ G @ ek.QA[i]) ** 2
        ek.add_lambda(cap)
        cap.clear()
        zero_grads(params)
    ek.finish_lambda()
    for i in range(len(blocks)):
        assert torch.allclose(ek.lam[i], expect[i] / len(seqs), rtol=1e-6, atol=1e-12)


def test_ihvp_is_the_identity_for_unit_eigenvalues():
    model, slices, params, blocks, seqs = setup()
    ek, cap, _ = fit(model, params, blocks, seqs, damping_alpha=0.0, damping_min=0.0)
    for lam in ek.lam:
        lam.fill_(1.0)
    v = torch.randn(sum(s.take(params[s.name]).numel() for s in slices), dtype=torch.float64)
    assert torch.allclose(ek.ihvp(v), v, atol=1e-8)


def test_ihvp_matches_an_explicit_solve_per_block():
    model, slices, params, blocks, seqs = setup()
    ek, cap, labels = fit(model, params, blocks, seqs, damping_alpha=0.1, damping_min=1e-5)
    for (ids, n_prompt), y in zip(seqs, labels):
        fisher_backward(model, ids, n_prompt, labels=y)
        ek.add_lambda(cap)
        cap.clear()
        zero_grads(params)
    ek.finish_lambda()
    v = torch.randn(sum(s.take(params[s.name]).numel() for s in slices), dtype=torch.float64)
    out = ek.ihvp(v)
    for i, b in enumerate(blocks):
        if b.out_dim * b.in_aug > 3000:
            continue  # keep the explicit Kronecker matrix small
        K = torch.kron(ek.QS[i], ek.QA[i])  # row-major vec: vec(QS^T G QA) = K^T vec(G)
        H = K @ torch.diag(ek.denom(i).reshape(-1)) @ K.T
        G = v[b.w_off:b.w_off + b.out_dim * b.in_dim].view(b.out_dim, b.in_dim)
        V = out[b.w_off:b.w_off + b.out_dim * b.in_dim].view(b.out_dim, b.in_dim)
        if b.b_off is not None:
            G = torch.cat([G, v[b.b_off:b.b_off + b.out_dim][:, None]], dim=1)
            V = torch.cat([V, out[b.b_off:b.b_off + b.out_dim][:, None]], dim=1)
        assert torch.allclose(H @ V.reshape(-1), G.reshape(-1), rtol=1e-6, atol=1e-8), b.module


def test_factor_matches_exact_fisher_for_single_token_sequences():
    """With one response token per sequence the per-sequence gradient is g a^T, so the EK-FAC matrix has the
    exact Fisher's diagonal in its eigenbasis: v^T H_ekfac v = v^T F v for v a Kronecker eigenvector."""
    model, slices, params, blocks, _ = setup()
    g = torch.Generator().manual_seed(5)
    seqs = [(torch.randint(0, 50, (6,), generator=g), 5) for _ in range(8)]
    ek, cap, labels = fit(model, params, blocks, seqs, damping_alpha=0.0, damping_min=0.0)
    grads = []
    for (ids, n_prompt), y in zip(seqs, labels):
        fisher_backward(model, ids, n_prompt, labels=y)
        grads.append(flat_grad(params, slices).clone())
        ek.add_lambda(cap)
        cap.clear()
        zero_grads(params)
    ek.finish_lambda()
    i = max(range(len(blocks)), key=lambda j: blocks[j].module.endswith("o_proj"))
    b = blocks[i]
    for (r, c) in [(0, 0), (b.out_dim - 1, b.in_dim - 1), (3, 5)]:
        vec = torch.outer(ek.QS[i][:, r], ek.QA[i][:, c]).reshape(-1)
        exact = sum(float(gr[b.w_off:b.w_off + vec.numel()] @ vec) ** 2 for gr in grads) / len(grads)
        assert abs(float(ek.lam[i][r, c]) - exact) < 1e-9 + 1e-6 * abs(exact)
