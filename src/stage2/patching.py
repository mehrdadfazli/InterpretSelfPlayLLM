"""Cross-model activation patching for Qwen2-architecture checkpoints that share a base.

Components are the 28 x 28 attention heads (residual contribution W_O^h z^h) and the 28 MLP outputs.
Patching component c from a *source* model into a *target* model, at all positions of a
teacher-forced sequence, means:

* head (l, h): the target's o_proj output at layer l becomes
      o_tgt(z_tgt) - W_O,tgt[:, h] z_tgt^h + W_O,src[:, h] z_src^h
  where z_src is the o_proj input cached from a clean source run on the same tokens, and z_tgt is
  the target's own o_proj input in the patched run (so upstream patches propagate).
* MLP l: the target's MLP output at layer l is replaced by the source's cached MLP output.
* neurons N of layer l (hidden units of the MLP, i.e. input coordinates of down_proj; see PatchSet):
  each neuron's residual contribution a_n W_down[:, n] is swapped for the source's, so the target's
  MLP output becomes W_down,tgt (a_tgt with a_n = 0 for n in N) + W_down,src[:, N] a_src[N].
  Patching every neuron of a layer therefore equals patching the layer's MLP.

The target's embeddings, final norm and lm_head are always used. Several patch sets run as rows of
one batch (identical input sequences), so a sweep costs one forward pass per `batch` components.

Readout at selected positions: margin m = l[y] - max_{v != y} l[v] (proposal Eq. 1) and the logit
difference l[y] - l[alt] against a fixed alternative token, both from fp32 logits.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True, order=True)
class Component:
    layer: int
    head: int = -1  # -1 means the layer's MLP

    @property
    def is_mlp(self) -> bool:
        return self.head < 0

    @property
    def name(self) -> str:
        return f"L{self.layer}.MLP" if self.is_mlp else f"L{self.layer}.H{self.head}"

    @staticmethod
    def parse(name: str) -> "Component":
        layer, part = name.split(".")
        return Component(int(layer[1:]), -1 if part == "MLP" else int(part[1:]))


@dataclass
class PatchSet:
    """One batch row's patch: whole components and/or individual MLP neurons.

    neurons maps layer -> 1-D LongTensor of MLP hidden-unit indices (on the model's device). A layer
    may carry neurons or its whole MLP in the same row, not both. A plain frozenset of Components is
    accepted wherever a PatchSet is.
    """
    components: frozenset = frozenset()
    neurons: dict = field(default_factory=dict)

    @property
    def n_neurons(self) -> int:
        return sum(len(v) for v in self.neurons.values())


def all_components(n_layers: int, n_heads: int) -> list[Component]:
    out = []
    for layer in range(n_layers):
        out += [Component(layer, h) for h in range(n_heads)]
        out.append(Component(layer, -1))
    return out


def model_dims(model) -> tuple[int, int, int]:
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return cfg.num_hidden_layers, cfg.num_attention_heads, head_dim


def _layers(model):
    return model.model.layers


@dataclass
class SourceCache:
    """Clean-run activations of the source model on one sequence (batch size 1)."""
    z: list[torch.Tensor]          # per layer: o_proj input [T, n_heads * head_dim]
    mlp: list[torch.Tensor]        # per layer: MLP output [T, d_model]
    w_o: list[torch.Tensor]        # per layer: source o_proj weight [d_model, n_heads * head_dim]
    head_dim: int
    extras: dict = field(default_factory=dict)
    act: dict = field(default_factory=dict)      # layer -> MLP hidden activations (down_proj input) [T, d_mlp]
    w_down: dict = field(default_factory=dict)   # layer -> source down_proj weight [d_model, d_mlp]


@torch.no_grad()
def cache_source(source, input_ids: torch.Tensor, neuron_layers=()) -> SourceCache:
    """Run the source once and keep its per-layer o_proj inputs and MLP outputs, plus the MLP hidden
    activations of the layers in neuron_layers (needed only for neuron patches)."""
    assert input_ids.shape[0] == 1
    n_layers, _, head_dim = model_dims(source)
    z, mlp, act, handles = [None] * n_layers, [None] * n_layers, {}, []
    for l, layer in enumerate(_layers(source)):
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(
            lambda mod, args, l=l: z.__setitem__(l, args[0][0].detach().clone())))
        handles.append(layer.mlp.register_forward_hook(
            lambda mod, args, out, l=l: mlp.__setitem__(l, out[0].detach().clone())))
    for l in sorted(set(neuron_layers)):
        handles.append(_layers(source)[l].mlp.down_proj.register_forward_pre_hook(
            lambda mod, args, l=l: act.__setitem__(l, args[0][0].detach().clone())))
    try:
        source.model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    w_o = [layer.self_attn.o_proj.weight for layer in _layers(source)]
    w_down = {l: _layers(source)[l].mlp.down_proj.weight for l in act}
    return SourceCache(z=z, mlp=mlp, w_o=w_o, head_dim=head_dim, act=act, w_down=w_down)


def _head_dims(heads: list[int], head_dim: int, device) -> torch.Tensor:
    return torch.cat([torch.arange(h * head_dim, (h + 1) * head_dim, device=device) for h in heads])


@torch.no_grad()
def readout(hidden: torch.Tensor, lm_weight: torch.Tensor, pos: torch.Tensor, y: torch.Tensor,
            alt: torch.Tensor) -> dict[str, torch.Tensor]:
    """hidden [B, T, d] (after final norm) -> margin and logit diff at pos, each [B, n_pos].
    Logits are computed in lm_weight's dtype, at least fp32 (fp64 only in the CPU tests)."""
    logits = hidden[:, pos].to(torch.promote_types(lm_weight.dtype, torch.float32)) @ lm_weight.T  # [B, P, V]
    target = logits.gather(2, y[None, :, None].expand(logits.shape[0], -1, 1)).squeeze(2)
    other = logits.scatter(2, y[None, :, None].expand(logits.shape[0], -1, 1), float("-inf"))
    alt_logit = logits.gather(2, alt[None, :, None].expand(logits.shape[0], -1, 1)).squeeze(2)
    return {"margin": target - other.max(2).values, "logit_diff": target - alt_logit}


@torch.no_grad()
def run_patched(target, cache: SourceCache | None, input_ids: torch.Tensor,
                patch_sets: list[PatchSet | frozenset[Component] | set[Component]],
                pos: torch.Tensor, y: torch.Tensor, alt: torch.Tensor,
                lm_weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """One batched forward of the target; row i applies patch_sets[i] (components and/or neurons).

    input_ids: [1, T]. pos: input indices whose next-token logits are read; y / alt: the token
    whose margin is measured and the alternative for the logit difference. Returns tensors [B, P].
    """
    n_layers, _, head_dim = model_dims(target)
    patch_sets = [p if isinstance(p, PatchSet) else PatchSet(frozenset(p)) for p in patch_sets]
    B = len(patch_sets)
    head_rows: dict[int, list[tuple[int, list[int]]]] = {}
    mlp_rows: dict[int, list[int]] = {}
    neuron_rows: dict[int, list[tuple[int, torch.Tensor]]] = {}
    for row, ps in enumerate(patch_sets):
        per_layer: dict[int, list[int]] = {}
        mlp_layers = set()
        for c in ps.components:
            if c.is_mlp:
                mlp_rows.setdefault(c.layer, []).append(row)
                mlp_layers.add(c.layer)
            else:
                per_layer.setdefault(c.layer, []).append(c.head)
        for layer, heads in per_layer.items():
            head_rows.setdefault(layer, []).append((row, sorted(heads)))
        for layer, idx in ps.neurons.items():
            if layer in mlp_layers:
                raise ValueError(f"row {row}: layer {layer} has both its whole MLP and single neurons patched")
            if len(idx):
                neuron_rows.setdefault(layer, []).append((row, idx))
    if (head_rows or mlp_rows or neuron_rows) and cache is None:
        raise ValueError("patching needs a source cache")
    missing = sorted(set(neuron_rows) - set(cache.act)) if neuron_rows else []
    if missing:
        raise ValueError(f"source cache has no MLP activations for layers {missing} (cache_source neuron_layers)")

    handles = []
    layers = _layers(target)

    def o_proj_hook(mod, args, out, l):
        z_tgt = args[0]
        out = out.clone()
        for row, heads in head_rows[l]:
            dims = _head_dims(heads, head_dim, out.device)
            src = cache.z[l][:, dims] @ cache.w_o[l][:, dims].T
            tgt = z_tgt[row][:, dims] @ mod.weight[:, dims].T
            out[row] += src - tgt
        return out

    def mlp_hook(mod, args, out, l):
        out = out.clone()
        out[mlp_rows[l]] = cache.mlp[l].to(out.dtype)
        return out

    def down_proj_hook(mod, args, out, l):
        # out = W_tgt a_tgt; replace the patched neurons' terms W_tgt[:, n] a_tgt,n by W_src[:, n] a_src,n.
        # Recomputing from the zeroed activations (instead of subtracting the target's terms) keeps the
        # all-neurons patch equal to the source's own down_proj output.
        assert mod.bias is None
        a_tgt = args[0]
        out = out.clone()
        for row, idx in neuron_rows[l]:
            idx = idx.to(out.device)
            a = a_tgt[row].clone()
            a[:, idx] = 0
            src = torch.nn.functional.linear(cache.act[l][:, idx].to(a.dtype), cache.w_down[l][:, idx].to(a.dtype))
            out[row] = torch.nn.functional.linear(a, mod.weight) + src
        return out

    for l in head_rows:
        handles.append(layers[l].self_attn.o_proj.register_forward_hook(
            lambda mod, args, out, l=l: o_proj_hook(mod, args, out, l)))
    for l in mlp_rows:
        handles.append(layers[l].mlp.register_forward_hook(
            lambda mod, args, out, l=l: mlp_hook(mod, args, out, l)))
    for l in neuron_rows:
        handles.append(layers[l].mlp.down_proj.register_forward_hook(
            lambda mod, args, out, l=l: down_proj_hook(mod, args, out, l)))
    try:
        hidden = target.model(input_ids=input_ids.expand(B, -1), use_cache=False).last_hidden_state
    finally:
        for h in handles:
            h.remove()
    return readout(hidden, lm_weight, pos, y, alt)


def head_contributions(model, input_ids: torch.Tensor, layer: int) -> torch.Tensor:
    """Per-head residual contributions at one layer, [n_heads, T, d] (for decomposition checks)."""
    _, n_heads, head_dim = model_dims(model)
    grabbed = {}
    o_proj = _layers(model)[layer].self_attn.o_proj
    handle = o_proj.register_forward_pre_hook(lambda mod, args: grabbed.__setitem__("z", args[0][0]))
    try:
        with torch.no_grad():
            model.model(input_ids=input_ids, use_cache=False)
    finally:
        handle.remove()
    z = grabbed["z"]
    return torch.stack([z[:, h * head_dim:(h + 1) * head_dim] @ o_proj.weight[:, h * head_dim:(h + 1) * head_dim].T
                        for h in range(n_heads)])
