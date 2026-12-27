"""Projection value gate (arXiv 2609.22005, Eq. 6) on every attention layer of the RTX #422 port.

Each head h scales each source token's projected value before attention averages them:

    g_j = sigmoid(w_h . v_j + b_h),   v_j <- g_j v_j

v_j is the layer's projected value (W_V x_j, as the attention kernel receives it, before the token
value embedding is added on layers 1, 2, 8 and 10; user decision 2026-12-27). Paper init w = 0,
b = 4 (gate 0.982 at the start), no weight decay; Adam settings copied from ssmax_scale.

The weight bank is [attention layers, heads, 128]; the half-width value layers (1 and 8) read its
leading 64 channels, so their other 64 never get a gradient and stay zero.
"""
import torch
from torch import nn

INIT_BIAS = 4.0
LABELS = ("value_gate_w", "value_gate_b")


def init_gate(model, layers, v_dims):
    """Deterministic (no RNG draw), so every other parameter initializes as in the control."""
    model.value_gate_layers = tuple(layers)
    model.value_gate_v_dims = tuple(v_dims)
    width = max(v_dims)
    model.value_gate_w = nn.Parameter(torch.zeros(len(layers), model.num_heads, width, device=model.device))
    model.value_gate_b = nn.Parameter(torch.full((len(layers), model.num_heads), INIT_BIAS, device=model.device))


def used_params(model):
    """Trainable scalars the gate actually uses (the unused half-width channels excluded)."""
    return sum(model.num_heads * (d + 1) for d in model.value_gate_v_dims)


def apply(v, w, b):
    """v [..., T, H, d] (bf16), w [H, >= d], b [H] (fp32). Returns g * v in v's dtype."""
    d = v.size(-1)
    logits = (v.float() * w[:, :d]).sum(-1) + b
    return v * torch.sigmoid(logits).to(v.dtype)[..., None]


@torch.no_grad()
def check_learned_gate(model, print0):
    """After the timer: every layer's gate must have left its initialization, and stay finite."""
    w_max = torch.stack([w[:, :d].abs().amax() for w, d in zip(model.value_gate_w, model.value_gate_v_dims)])
    b_shift = (model.value_gate_b - INIT_BIAS).abs().amax(dim=1)
    stats = torch.cat((w_max, b_shift))
    if not (torch.isfinite(stats) & (stats > 0)).all().item():
        raise RuntimeError(f"Inactive or nonfinite value gate: {stats.tolist()}")
    b = model.value_gate_b
    parts = [f"L{i}_w_max={wm:.4g} L{i}_b_min={lo:.4g} L{i}_b_max={hi:.4g}" for i, wm, lo, hi in zip(
        model.value_gate_layers, w_max.tolist(), b.amin(1).tolist(), b.amax(1).tolist())]
    print0("value_gate " + " ".join(parts), console=True)
    layers = ",".join(map(str, model.value_gate_layers))
    print0(f"VALUE_GATE_CHECK learned=1 active_layers={layers}", console=True)
