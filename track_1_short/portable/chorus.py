"""Chorus n-gram value read (arXiv 2611.23386, Eq. 4) on attention layers 2 and 8 of the RTX #422 port.

z is #422's hashed n-gram vector x0_bigram (signed bigram + trigram rows, 768 wide), computed once per
token and so far only added to the residual stream. On each read layer the head-h value gets

    v_h <- v_h + g_h * r_h,     g = 2 sigmoid(G_l [norm(h)[:6], z[:6]])

The gate has the form of #422's value-embedding gate (its 6 channels of the normed attention input,
then 6 of the added vector; user decision 2026-12-27). The read r:
    identity (variant A): r_h = lam_{l,h} z_h, z viewed as 6 heads x 128
    proj     (variant B): r = P_l z, P_2 [768, 768], P_8 [384, 768] (6 heads x 64; user decision)
Layers 2 and 8 (user decision): value-embedding layers without MUDD's value path (layer 10 has one).

Own choices (labelled, not from the paper): lam and P start at zero and G at zero (gate 1), so step 0
is the control's forward, as the paper's zero-initialized projection makes it. Layer 8's values are
64 wide per head: attention reads the leading 64 channels of each head of aux_v, so the identity read
passes z[h, :64]. Adam settings: G as #422's ve_gate_bank, lam the same without weight decay, P as
MUDD's projections (lr_mul 0.25); the paper trains its projections with Muon.
"""
import torch
import torch.nn.functional as F
from torch import nn

LAYERS = (2, 8)
MODES = ("identity", "proj")
GATE_CHANNELS = 6  # #422's VALUE_EMBED_GATE_CHANNELS


def init_read(model, mode, v_dims):
    """Zero parameters, no RNG draw, so every other parameter starts as in the control."""
    assert mode in MODES and len(v_dims) == len(LAYERS)
    model.chorus_mode = mode
    model.chorus_v_dims = tuple(v_dims)
    H, dim, dev = model.num_heads, model.ngram_dim, model.device
    model.chorus_gate = nn.Parameter(torch.zeros(len(LAYERS), H, 2 * GATE_CHANNELS, dtype=torch.bfloat16, device=dev))
    if mode == "identity":
        model.chorus_scale = nn.Parameter(torch.zeros(len(LAYERS), H, device=dev))
    else:
        model.chorus_proj = nn.Parameter(torch.zeros(len(LAYERS), H * max(v_dims), dim, dtype=torch.bfloat16, device=dev))


def labels(model):
    return ("chorus_gate", "chorus_scale") if model.chorus_mode == "identity" else ("chorus_gate", "chorus_proj")


def used_params(model):
    """Trainable values the read uses (layer 8's unused projection rows excluded)."""
    n = model.chorus_gate.numel()
    if model.chorus_mode == "identity":
        return n + model.chorus_scale.numel()
    return n + sum(model.num_heads * d * model.ngram_dim for d in model.chorus_v_dims)


def weights(model):
    """{layer: (gate [H, 12], read weight)}: lam [H] (fp32) or P [H * v_dim, 768] (bf16)."""
    if model.chorus_mode == "identity":
        reads = model.chorus_scale.unbind(0)
    else:
        reads = [p[:model.num_heads * d] for p, d in zip(model.chorus_proj.unbind(0), model.chorus_v_dims)]
    return {layer: (g, r) for layer, g, r in zip(LAYERS, model.chorus_gate.unbind(0), reads)}


def read(z, gate_head, gate_w, weight, head_dim):
    """z [B, T, 768] and gate_head [B, T, 6] (bf16). Returns the value addition [B, T, H, head_dim]."""
    B, T = z.shape[:2]
    H = gate_w.size(0)
    gate_in = torch.cat([gate_head, z[..., :GATE_CHANNELS]], dim=-1)
    g = 2 * torch.sigmoid(F.linear(gate_in, gate_w)).view(B, T, H, 1)
    if weight.dim() == 1:
        r = z.view(B, T, H, head_dim) * weight.to(z.dtype)[:, None]
    else:
        v_dim = weight.size(0) // H
        r = F.linear(z, weight).view(B, T, H, v_dim)
        if v_dim < head_dim:
            r = F.pad(r, (0, head_dim - v_dim))  # attention reads the leading v_dim of each head
    return g * r


def startup_line(model):
    return (f"RTX_CHORUS mode={model.chorus_mode} layers={','.join(map(str, LAYERS))} "
            f"heads={model.num_heads} params={used_params(model)}")


@torch.no_grad()
def check_learned(model, print0):
    """After the final validation: each layer's read weight must have left zero, and stay finite."""
    if model.chorus_mode == "identity":
        reads = [r.abs().amax() for r in model.chorus_scale]
    else:
        reads = [p[:model.num_heads * d].float().abs().amax() for p, d in zip(model.chorus_proj, model.chorus_v_dims)]
    gates = [g.float().abs().amax() for g in model.chorus_gate]
    stats = torch.stack(reads + gates)
    if not (torch.isfinite(stats).all() and (torch.stack(reads) > 0).all()).item():
        raise RuntimeError(f"Inactive or nonfinite Chorus read: {stats.tolist()}")
    parts = [f"L{l}_read_max={r:.4g} L{l}_gate_max={g:.4g}" for l, r, g in zip(LAYERS, reads, gates)]
    print0("chorus " + " ".join(parts), console=True)
    print0(f"CHORUS_CHECK learned=1 mode={model.chorus_mode} layers={','.join(map(str, LAYERS))}", console=True)
