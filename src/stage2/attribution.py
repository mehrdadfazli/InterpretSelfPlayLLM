"""Gradient-alignment attribution of the localized mechanism to AZR training samples: MDA's score
(Chen, Luo, Pan, arXiv 2601.21996, Eq. 2) with identity curvature, restricted to the components.

Target F(theta): mean logit difference l[y_t] - l[b_t] over the probe tokens (AZR's token y_t vs the
base's preferred token b_t) on fixed teacher-forced traces, read with the model's own lm_head. The
logit difference is the smooth version of the patching metric.

Per training sample i (one logged rollout of the AZR re-run): the policy-gradient loss
  L_i(theta) = - sum_t A_{i,t} log pi_theta(y_{i,t} | x_i, y_{i,<t})   over response tokens
and its score at checkpoint theta_k
  score_i = < grad F(theta_k), - grad L_i(theta_k) >   restricted to a parameter subset P,
i.e. the first-order change in F from a gradient step on sample i alone. P = the parameters of the
localized components (MLP weights; for heads the q_proj rows and o_proj columns of that head).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stage2.patching import Component


@dataclass
class ParamSlice:
    name: str          # parameter name in model.named_parameters()
    dim: int | None    # None: the whole tensor; 0 / 1: slice along this dim
    start: int = 0
    stop: int = 0

    def take(self, t: torch.Tensor) -> torch.Tensor:
        if self.dim is None:
            return t
        return t.narrow(self.dim, self.start, self.stop - self.start)


def component_slices(model, comps: list[Component]) -> list[ParamSlice]:
    cfg = model.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    out = []
    for c in comps:
        pre = f"model.layers.{c.layer}"
        if c.is_mlp:
            out += [ParamSlice(f"{pre}.mlp.{p}.weight", None) for p in ("gate_proj", "up_proj", "down_proj")]
        else:
            s, e = c.head * hd, (c.head + 1) * hd
            out += [ParamSlice(f"{pre}.self_attn.q_proj.weight", 0, s, e),
                    ParamSlice(f"{pre}.self_attn.q_proj.bias", 0, s, e),
                    ParamSlice(f"{pre}.self_attn.o_proj.weight", 1, s, e)]
    names = dict(model.named_parameters())
    return [p for p in out if p.name in names]


def set_trainable(model, slices: list[ParamSlice]) -> dict[str, torch.nn.Parameter]:
    params = dict(model.named_parameters())
    keep = {s.name for s in slices}
    for n, p in params.items():
        p.requires_grad_(n in keep)
    return {n: params[n] for n in keep}


def flat_grad(params: dict[str, torch.nn.Parameter], slices: list[ParamSlice]) -> torch.Tensor:
    parts = []
    for s in slices:
        g = params[s.name].grad
        dt = torch.float64 if params[s.name].dtype == torch.float64 else torch.float32
        parts.append(torch.zeros(s.take(params[s.name]).numel(), device=params[s.name].device, dtype=dt) if g is None
                     else s.take(g).to(dt).reshape(-1))
    return torch.cat(parts)


def zero_grads(params: dict[str, torch.nn.Parameter]) -> None:
    for p in params.values():
        p.grad = None


def target_value(model, probes: list[dict], lm_weight: torch.Tensor | None = None) -> torch.Tensor:
    """F = mean over probe tokens of l[y] - l[alt]. probes: dicts with input_ids [T], pos, y, alt (lists)."""
    w = model.lm_head.weight if lm_weight is None else lm_weight
    total, n = 0.0, 0
    for pr in probes:
        ids = torch.as_tensor(pr["input_ids"], device=w.device)[None]
        hid = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        pos = torch.as_tensor(pr["pos"], device=w.device)
        y = torch.as_tensor(pr["y"], device=w.device)
        alt = torch.as_tensor(pr["alt"], device=w.device)
        dt = torch.float64 if w.dtype == torch.float64 else torch.float32
        h = hid[pos.to(hid.device)].to(w.device, dt)  # the last layer and lm_head can sit on different GPUs
        total = total + ((h * w[y].to(dt)).sum(-1) - (h * w[alt].to(dt)).sum(-1)).sum()
        n += len(pr["pos"])
    return total / max(n, 1)


def grad_target(model, probes, params, slices) -> tuple[torch.Tensor, float]:
    zero_grads(params)
    f = target_value(model, probes)
    f.backward()
    g = flat_grad(params, slices)
    zero_grads(params)
    return g, float(f.detach())


def sample_loss(model, input_ids: torch.Tensor, n_prompt: int, advantages: torch.Tensor) -> torch.Tensor:
    """L_i = - sum_t A_t log pi(y_t) over the response tokens (input_ids = prompt + response)."""
    logits = model(input_ids=input_ids[None], use_cache=False).logits[0]
    dt = torch.float64 if logits.dtype == torch.float64 else torch.float32
    logp = torch.log_softmax(logits[n_prompt - 1:-1].to(dt), dim=-1)
    resp = input_ids[n_prompt:].to(logp.device)  # logits may sit on another GPU when the model is split
    tok_logp = logp.gather(1, resp[:, None]).squeeze(1)
    return -(advantages.to(device=logp.device, dtype=dt) * tok_logp).sum()


def long_dot(a: torch.Tensor, b: torch.Tensor, chunk: int = 1 << 30) -> float:
    """a . b for flat vectors of any length (cuBLAS dot takes at most 2^31 - 1 elements; the 7B
    component gradients have ~2.65e9), accumulated in float64."""
    total = 0.0
    for i in range(0, a.numel(), chunk):
        total += float((a[i:i + chunk].double() @ b[i:i + chunk].double()) if a.dtype == torch.float64
                       else (a[i:i + chunk] @ b[i:i + chunk]))
    return total


def score_sample_multi(model, params, slices, g_targets: dict[str, torch.Tensor], input_ids, n_prompt,
                       advantages) -> dict[str, float]:
    """One backward pass on sample i, scored against several targets: {name: <g_F_name, -grad L_i>}."""
    zero_grads(params)
    loss = sample_loss(model, input_ids, n_prompt, advantages)
    loss.backward()
    g = flat_grad(params, slices)
    zero_grads(params)
    return {k: -long_dot(g, v) for k, v in g_targets.items()}


def score_sample(model, params, slices, g_target: torch.Tensor, input_ids, n_prompt, advantages) -> float:
    return score_sample_multi(model, params, slices, {"F": g_target}, input_ids, n_prompt, advantages)["F"]


def delta_dot(g_targets: dict[str, torch.Tensor], params: dict[str, torch.nn.Parameter], slices: list[ParamSlice],
              other: dict[str, torch.Tensor]) -> tuple[dict[str, float], float]:
    """<g, theta_other - theta> over the slices, in flat_grad order, for each target; also |theta_other - theta|.

    other: parameter name -> tensor of another checkpoint (e.g. the next kept one). First-order
    prediction of F(theta_other) - F(theta) from the parameters of the component set only.
    """
    dots = {k: 0.0 for k in g_targets}
    sq, off = 0.0, 0
    for s in slices:
        cur = s.take(params[s.name].detach())
        d = (s.take(other[s.name].to(cur.device)).to(torch.float64) - cur.to(torch.float64)).reshape(-1)
        for k, g in g_targets.items():
            dots[k] += float(g[off:off + d.numel()].to(torch.float64) @ d)
        sq += float(d @ d)
        off += d.numel()
    return dots, sq ** 0.5


def unpack_dump_row(d: dict, i: int) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Rebuild (input_ids without padding, n_prompt, per-response-token advantages) for dump row i."""
    t = d["tensors"]
    P = t["prompts"].shape[1]
    am = t["attention_mask"][i].bool()
    prompt = t["prompts"][i][am[:P]]
    rmask = (t["response_mask"][i] if "response_mask" in t else am[P:].to(torch.int32)).bool()
    resp = t["responses"][i][rmask]
    adv = t["advantages"][i][rmask]
    return torch.cat([prompt, resp]).long(), int(prompt.numel()), adv
