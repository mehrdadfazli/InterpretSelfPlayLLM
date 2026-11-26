"""EK-FAC curvature for the component subspace: the Hessian term of Mechanistic Data Attribution.

MDA (Chen, Luo, Pan 2026, arXiv 2601.21996, Eq. 2) scores a training sample by
  I(z, D_probe) = - grad L(z)^T  H^-1  grad f_probe        (gradients and H restricted to the unit's parameters)
with H approximated by EK-FAC (George et al. 2018; Grosse et al. 2023). stage2.attribution implements
the same score with H = I. This module supplies H^-1 grad f_probe, so the existing scoring code gives
the MDA score when it is handed that vector instead of grad f_probe.

Settings follow the authors' released code (core/ekfac_blocks.py, core/ekfac_fit.py):
  - one block per linear map of the unit, no curvature between blocks;
  - Fisher with labels sampled from the model's own output distribution, summed cross-entropy;
  - A = E_token[a a^T] (inputs), S = E_token[g g^T] (gradients w.r.t. outputs), jitter 1e-6 * mean diagonal;
  - eigenvalues Lambda = E_sequence[(Q_S^T grad W Q_A)^2], the per-sequence gradient in the Kronecker eigenbasis;
  - H^-1 V = Q_S [ (Q_S^T V Q_A) / max(Lambda + alpha * mean(Lambda), damping_min) ] Q_A^T, alpha = 0.1, damping_min = 1e-5.
Differences: the loss covers the response positions of a logged rollout only (the policy's actions),
and a block can be a row or column slice of a weight (one attention head), with the bias as an extra
input column.

Layout: a block's weight gradient is the matrix G[out, in] = sum_t g_t a_t^T; in the flat vector of
stage2.attribution.flat_grad it is stored row-major, followed (for q_proj) by the bias slice.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from stage2.attribution import ParamSlice


@dataclass
class Block:
    module: str                    # name of the nn.Linear, e.g. model.layers.18.mlp.down_proj
    rows: tuple[int, int] | None   # slice of the outputs (one head's q rows), None = all
    cols: tuple[int, int] | None   # slice of the inputs (one head's o columns), None = all
    w_off: int                     # offset of the weight slice in the flat vector
    out_dim: int
    in_dim: int                    # without the bias column
    b_off: int | None = None       # offset of the bias slice, if the unit includes it

    @property
    def in_aug(self) -> int:
        return self.in_dim + (self.b_off is not None)

    def nbytes(self) -> int:
        return 4 * (self.in_aug ** 2 + self.out_dim ** 2 + self.in_aug * self.out_dim)


def blocks_from_slices(model, slices: list[ParamSlice]) -> list[Block]:
    params = dict(model.named_parameters())
    blocks, off = [], 0
    for s in slices:
        t = s.take(params[s.name])
        rng = None if s.dim is None else (s.start, s.stop)
        if s.name.endswith(".weight"):
            blocks.append(Block(s.name[:-len(".weight")], rng if s.dim == 0 else None, rng if s.dim == 1 else None,
                                off, t.shape[0], t.shape[1]))
        elif s.name.endswith(".bias"):
            own = [b for b in blocks if b.module == s.name[:-len(".bias")] and b.rows == rng and b.cols is None]
            if len(own) != 1:
                raise ValueError(f"no weight block for bias slice {s}")
            own[0].b_off = off
        else:
            raise ValueError(f"unsupported parameter {s.name}")
        off += t.numel()
    return blocks


class Capture:
    """Forward hooks on the blocks' linear modules: inputs and gradients w.r.t. outputs of one pass."""

    def __init__(self, model, modules: list[str]):
        self.a, self.g = {}, {}
        mods = dict(model.named_modules())
        self.handles = [mods[n].register_forward_hook(self._hook(n)) for n in sorted(set(modules))]

    def _hook(self, name: str):
        def fn(_mod, inp, out):
            self.a[name] = inp[0].detach()
            if out.requires_grad:
                out.register_hook(lambda grad: self.g.__setitem__(name, grad.detach()))
        return fn

    def clear(self) -> None:
        self.a.clear()
        self.g.clear()

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.clear()


def fisher_backward(model, input_ids: torch.Tensor, n_prompt: int, generator: torch.Generator | None = None,
                    labels: torch.Tensor | None = None) -> torch.Tensor:
    """Backward pass of the summed cross-entropy to labels sampled from the model at the response positions.

    Returns the labels (pass them back in to repeat the same pass)."""
    hid = model.model(input_ids=input_ids[None], use_cache=False).last_hidden_state[0]
    logits = model.lm_head(hid[n_prompt - 1:-1])
    logits = logits.double() if logits.dtype == torch.float64 else logits.float()
    if labels is None:
        with torch.no_grad():
            p = torch.softmax(logits, dim=-1)
            labels = torch.multinomial(p.cpu() if generator is not None else p, 1, generator=generator).squeeze(1)
    F.cross_entropy(logits, labels.to(logits.device), reduction="sum").backward()
    return labels


class EKFAC:
    def __init__(self, blocks: list[Block], devices: list[str] | None = None, budgets_gb: list[float] | None = None,
                 damping_alpha: float = 0.1, damping_min: float = 1e-5, dtype: torch.dtype = torch.float32):
        self.blocks, self.alpha, self.dmin, self.dtype = blocks, damping_alpha, damping_min, dtype
        devices = devices or ["cpu"]
        left = [b * 2 ** 30 for b in (budgets_gb or [float("inf")] * len(devices))]
        self.dev = []
        for b in blocks:  # greedy fill, largest budget left first
            i = max(range(len(devices)), key=lambda j: left[j])
            if left[i] < b.nbytes():
                raise MemoryError(f"no device has room for block {b.module}")
            left[i] -= b.nbytes()
            self.dev.append(devices[i])
        z = lambda n, m, d: torch.zeros(n, m, device=d, dtype=dtype)
        self.A = [z(b.in_aug, b.in_aug, d) for b, d in zip(blocks, self.dev)]
        self.S = [z(b.out_dim, b.out_dim, d) for b, d in zip(blocks, self.dev)]
        self.QA, self.QS, self.lam = [None] * len(blocks), [None] * len(blocks), [None] * len(blocks)
        self.n_tok, self.n_seq = 0, 0

    def _ag(self, i: int, cap: Capture) -> tuple[torch.Tensor, torch.Tensor]:
        b, d = self.blocks[i], self.dev[i]
        a, g = cap.a[b.module][0], cap.g[b.module][0]  # [T, in], [T, out]
        if b.cols is not None:
            a = a[:, b.cols[0]:b.cols[1]]
        if b.rows is not None:
            g = g[:, b.rows[0]:b.rows[1]]
        a, g = a.to(d, self.dtype), g.to(d, self.dtype)
        if b.b_off is not None:
            a = torch.cat([a, torch.ones(a.shape[0], 1, device=d, dtype=self.dtype)], dim=1)
        return a, g

    def add_factors(self, cap: Capture) -> None:
        """Pass 1, after one fisher_backward: accumulate A and S over the sequence's tokens."""
        for i in range(len(self.blocks)):
            a, g = self._ag(i, cap)
            self.A[i].addmm_(a.T, a)
            self.S[i].addmm_(g.T, g)
        self.n_tok += int(cap.a[self.blocks[0].module].shape[1])

    def eigendecompose(self, eigh_dtype: torch.dtype = torch.float64) -> None:
        for i in range(len(self.blocks)):
            qs = []
            for m in (self.A[i], self.S[i]):
                m = (m / self.n_tok).to(eigh_dtype)
                m = 0.5 * (m + m.T)
                m.diagonal().add_(1e-6 * m.diagonal().mean().abs())
                qs.append(torch.linalg.eigh(m)[1].to(self.dtype))
                del m
            self.QA[i], self.QS[i] = qs
            self.A[i], self.S[i] = None, None
            self.lam[i] = torch.zeros(self.blocks[i].out_dim, self.blocks[i].in_aug, device=self.dev[i], dtype=self.dtype)

    def add_lambda(self, cap: Capture) -> None:
        """Pass 2, after one fisher_backward: squared per-sequence gradient in the Kronecker eigenbasis."""
        for i in range(len(self.blocks)):
            a, g = self._ag(i, cap)
            ge = (g @ self.QS[i]).T @ (a @ self.QA[i])
            self.lam[i].addcmul_(ge, ge)
        self.n_seq += 1

    def finish_lambda(self) -> None:
        for lam in self.lam:
            lam.div_(self.n_seq)

    def denom(self, i: int) -> torch.Tensor:
        lam = self.lam[i]
        return (lam + self.alpha * lam.mean()).clamp_(min=self.dmin)

    def ihvp(self, flat: torch.Tensor) -> torch.Tensor:
        """H^-1 v for a flat vector in flat_grad order (same device and dtype as the input)."""
        out = torch.empty_like(flat)
        covered = 0
        for i, b in enumerate(self.blocks):
            d, n = self.dev[i], b.out_dim * b.in_dim
            G = flat[b.w_off:b.w_off + n].view(b.out_dim, b.in_dim).to(d, self.dtype)
            if b.b_off is not None:
                G = torch.cat([G, flat[b.b_off:b.b_off + b.out_dim].to(d, self.dtype)[:, None]], dim=1)
            ge = self.QS[i].T @ G @ self.QA[i]
            ge.div_(self.denom(i))
            V = self.QS[i] @ ge @ self.QA[i].T
            out[b.w_off:b.w_off + n] = V[:, :b.in_dim].reshape(-1).to(out.device, out.dtype)
            covered += n
            if b.b_off is not None:
                out[b.b_off:b.b_off + b.out_dim] = V[:, b.in_dim].to(out.device, out.dtype)
                covered += b.out_dim
        if covered != flat.numel():
            raise ValueError(f"blocks cover {covered} of {flat.numel()} entries")
        return out

    def summary(self) -> list[dict]:
        rows = []
        for i, b in enumerate(self.blocks):
            lam = self.lam[i]
            rows.append({"module": b.module, "rows": b.rows, "cols": b.cols, "out": b.out_dim, "in": b.in_aug,
                         "device": self.dev[i], "lambda_mean": float(lam.mean()), "lambda_max": float(lam.max()),
                         "lambda_median": float(lam.flatten()[::max(1, lam.numel() // 1_000_000)].median()),
                         "frac_clamped": float(((lam + self.alpha * lam.mean()) < self.dmin).float().mean())})
        return rows

    def free(self) -> None:
        self.A = self.S = self.QA = self.QS = self.lam = None
