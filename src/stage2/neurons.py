"""Neuron-level localization inside the MLPs: attribution-patching scores and neuron patch sets.

A neuron is one hidden unit n of a layer's MLP, i.e. one input coordinate of down_proj. In Qwen2,
a_n = silu(gate_n . x) * (up_n . x) and the neuron writes a_n * W_down[:, n] to the residual stream.
Patching neuron n from a source into a target swaps that contribution (stage2.patching.PatchSet);
patching every neuron of a layer equals patching that layer's MLP. A neuron owns 3 * d_model
parameters (its gate_proj and up_proj rows and its down_proj column).

AtP score: a first-order estimate of each neuron patch's effect on a metric M (attribution patching;
Nanda 2023, Syed et al. 2023, Kramar et al. 2024). With g_t = dM / d(MLP output at position t) on
the target's clean run,
    s_n = sum_t [ a_src,t,n (g_t . W_down,src[:, n]) - a_tgt,t,n (g_t . W_down,tgt[:, n]) ].
Summed over a layer's neurons it is the AtP estimate of patching that layer's MLP. M is the summed
logit difference l[y_t] - l[b_t] over a token set (AZR's token vs the base's), read with the target's
final norm and fp32 lm_head as in the patching runs. AtP only ranks neurons; every reported effect
comes from actual patching.

Neurons are addressed by flat ids, layer * d_mlp + n.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from stage2.patching import Component, PatchSet


def mlp_shape(model) -> tuple[int, int, int]:
    """(n_layers, d_model, d_mlp)."""
    cfg = model.config
    return cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size


def neuron_params(n_neurons: int, d_model: int) -> int:
    return 3 * d_model * n_neurons


def unflat(ids: np.ndarray, d_mlp: int) -> dict[int, np.ndarray]:
    """flat ids -> {layer: sorted unit indices}."""
    ids = np.asarray(ids, dtype=np.int64)
    layers, units = np.divmod(ids, d_mlp)
    return {int(l): np.sort(units[layers == l]) for l in np.unique(layers)}


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Flat ids of the k largest scores (signed; ties broken by id)."""
    flat = scores.reshape(-1)
    return np.sort(np.argsort(-flat, kind="stable")[:k])


def bottom_k(scores: np.ndarray, k: int) -> np.ndarray:
    flat = scores.reshape(-1)
    return np.sort(np.argsort(flat, kind="stable")[:k])


def matched_random(top_ids: np.ndarray, d_mlp: int, rng: np.random.Generator) -> np.ndarray | None:
    """Same number of neurons per layer as top_ids, drawn uniformly from each layer's other neurons.

    Returns None when a layer holds more than half of its neurons in top_ids: a disjoint draw would
    then be (nearly) forced, which is not a control.
    """
    out = []
    for layer, units in unflat(top_ids, d_mlp).items():
        if 2 * len(units) > d_mlp:
            return None
        pool = np.setdiff1d(np.arange(d_mlp), units, assume_unique=True)
        out.append(layer * d_mlp + rng.choice(pool, size=len(units), replace=False))
    return np.sort(np.concatenate(out)) if out else np.zeros(0, np.int64)


def split_halves(problem_ids, seed: int = 0) -> tuple[list[str], list[str]]:
    """Two halves of the problems, balanced within each benchmark (prefix before '/'), seeded."""
    rng = np.random.default_rng(seed)
    by_bench: dict[str, list[str]] = {}
    for p in sorted(problem_ids):
        by_bench.setdefault(p.split("/")[0], []).append(p)
    h1, h2, flip = [], [], 0
    for bench in sorted(by_bench):
        items = list(rng.permutation(by_bench[bench]))
        for i, p in enumerate(items):
            (h1 if (i + flip) % 2 == 0 else h2).append(str(p))
        flip ^= len(items) % 2  # alternate which half gets the odd one out
    return sorted(h1), sorted(h2)


# ---------------------------------------------------------------- AtP scores (GPU) -------------

def _calc_dtype(t: torch.Tensor) -> torch.dtype:
    """fp32 for the bf16 models; fp64 when the model itself is fp64 (CPU tests)."""
    return torch.promote_types(t.dtype, torch.float32)


@torch.no_grad()
def capture_mlp_acts(model, input_ids: torch.Tensor) -> list[torch.Tensor]:
    """Clean-run MLP hidden activations (down_proj inputs) of every layer, each [T, d_mlp]."""
    layers = model.model.layers
    acts, handles = [None] * len(layers), []
    for l, layer in enumerate(layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(
            lambda mod, args, l=l: acts.__setitem__(l, args[0][0].detach().clone())))
    try:
        model.model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return acts


def atp_scores(target, src_acts: list[torch.Tensor], src_w_down: list[torch.Tensor], input_ids: torch.Tensor,
               pos: torch.Tensor, y: torch.Tensor, alt: torch.Tensor, masks: dict[str, torch.Tensor],
               lm_weight: torch.Tensor) -> tuple[dict[str, np.ndarray], list[torch.Tensor]]:
    """AtP score of every neuron for each token set in masks (bool over pos), each [n_layers, d_mlp].

    One forward of the target with a graph from the input embeddings, one backward per token set.
    Also returns the target's clean MLP activations (for delta_norms).
    """
    layers = target.model.layers
    n_layers, _, d_mlp = mlp_shape(target)
    outs, acts, handles = [None] * n_layers, [None] * n_layers, []

    def hook(mod, args, out, l):
        acts[l] = args[0][0].detach()
        out.retain_grad()
        outs[l] = out

    for l, layer in enumerate(layers):
        handles.append(layer.mlp.down_proj.register_forward_hook(lambda m, a, o, l=l: hook(m, a, o, l)))
    scores = {name: np.zeros((n_layers, d_mlp), np.float32) for name in masks}
    try:
        with torch.enable_grad():
            emb = target.model.embed_tokens(input_ids).detach().requires_grad_(True)
            hidden = target.model(inputs_embeds=emb, use_cache=False).last_hidden_state[0]
            w = lm_weight
            h = hidden[pos].to(w.device, w.dtype)
            logit_diff = (h * (w[y] - w[alt])).sum(-1)                       # [P]
            names = [n for n, m in masks.items() if bool(m.any())]
            for i, name in enumerate(names):
                for o in outs:
                    o.grad = None
                logit_diff[masks[name]].sum().backward(retain_graph=i < len(names) - 1)
                with torch.no_grad():
                    for l in range(n_layers):
                        dt = _calc_dtype(outs[l])
                        g = outs[l].grad[0].to(dt)                            # [T, d_model]
                        proj_src = g @ src_w_down[l].to(dt)                   # [T, d_mlp]
                        proj_tgt = g @ layers[l].mlp.down_proj.weight.to(dt)
                        s = (src_acts[l].to(dt) * proj_src - acts[l].to(dt) * proj_tgt).sum(0)
                        scores[name][l] = s.cpu().numpy()
    finally:
        for hd in handles:
            hd.remove()
        for o in outs:
            if o is not None:
                o.grad = None
    return scores, acts


@torch.no_grad()
def delta_norms(target, src_acts: list[torch.Tensor], tgt_acts: list[torch.Tensor],
                src_w_down: list[torch.Tensor]) -> np.ndarray:
    """Readout-free baseline score: sum over positions of ||a_src,n w_src,n - a_tgt,n w_tgt,n||_2,
    the size of each neuron's contribution change. [n_layers, d_mlp]."""
    layers = target.model.layers
    out = np.zeros((len(layers), src_acts[0].shape[-1]), np.float32)
    for l, layer in enumerate(layers):
        dt = _calc_dtype(src_acts[l])
        ws, wt = src_w_down[l].to(dt), layer.mlp.down_proj.weight.to(dt)
        ns, nt, cross = (ws * ws).sum(0), (wt * wt).sum(0), (ws * wt).sum(0)
        a_s, a_t = src_acts[l].to(dt), tgt_acts[l].to(dt)
        sq = a_s ** 2 * ns + a_t ** 2 * nt - 2 * a_s * a_t * cross
        out[l] = sq.clamp_min(0).sqrt().sum(0).cpu().numpy()
    return out


# ---------------------------------------------------------------- set files -------------------

def manifest_path(sets_npz: str | Path) -> Path:
    p = Path(sets_npz)
    return p.with_name(p.name[:-len(".npz")] + ".manifest.json")


def save_neuron_sets(path: str | Path, sets: dict[str, np.ndarray], manifest: dict[str, dict]) -> None:
    """sets: name -> flat neuron ids; manifest: name -> metadata incl. 'components' (list of names)."""
    assert list(sets) == list(manifest)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{name: np.asarray(ids, np.int32) for name, ids in sets.items()})
    manifest_path(path).write_text(json.dumps({"order": list(manifest), "sets": manifest}, indent=1) + "\n")


def load_neuron_sets(path: str | Path, d_mlp: int, device="cpu") -> list[tuple[str, PatchSet]]:
    """Read a set file into (name, PatchSet) pairs in manifest order."""
    spec = json.loads(manifest_path(path).read_text())
    data = np.load(path)
    out = []
    for name in spec["order"]:
        meta = spec["sets"][name]
        comps = frozenset(Component.parse(c) for c in meta.get("components", []))
        neurons = {l: torch.as_tensor(u, dtype=torch.long, device=device)
                   for l, u in unflat(data[name], d_mlp).items()}
        out.append((name, PatchSet(comps, neurons)))
    return out


def set_summary(s) -> object:
    """JSON description of a patch set for the run folder's patch_sets.json."""
    if isinstance(s, PatchSet):
        return {"components": sorted(c.name for c in s.components), "n_neurons": s.n_neurons,
                "neurons_per_layer": {str(l): int(len(v)) for l, v in sorted(s.neurons.items())}}
    return sorted(c.name for c in s) if len(s) <= 64 else f"<{len(s)} components>"
