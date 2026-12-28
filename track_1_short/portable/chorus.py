"""Chorus n-gram value read (arXiv 2611.23386, Eq. 4) on attention layers 2 and 8 of the RTX #422 port.

z is #422's hashed n-gram vector x0_bigram (signed bigram + trigram rows, 768 wide), computed once per
token and so far only added to the residual stream. On each read layer the head-h value gets

    v_h <- v_h + g_h * r_h,     g = 2 sigmoid(G_l [norm(h)[:6], z[:6]])

The gate has the form of #422's value-embedding gate (its 6 channels of the normed attention input,
then 6 of the added vector; user decision 2026-12-27). The read r:
    identity (variant A): r_h = lam_{l,h} z_h, z viewed as 6 heads x 128
    proj     (variant B): r = P_l z, P_2 [768, 768], P_8 [384, 768] (6 heads x 64; user decision)
    lowrank:              r = U_l (V_l z), rank 128 (user decision 2026-12-27), U_2 [768, 128], U_8 [384, 128]
    fp8:                  proj's r = P_l z with the three GEMMs in fp8 (user decision 2026-12-27): e4m3 z and P,
                          e5m2 gradient, each scaled by its own current amax
    stacked:              proj's math, with P_2 and P_8 stacked into one [1152, 768] weight (user decision
                          2026-12-27), so both layers' reads are one GEMM forward and one each for dz and dP
Layers 2 and 8 (user decision): value-embedding layers without MUDD's value path (layer 10 has one).

Own choices (labelled, not from the paper): lam, P and U start at zero and G at zero (gate 1), so step 0
is the control's forward, as the paper's zero-initialized projection makes it. lowrank's V starts with
orthonormal rows (user: U zero, V random), drawn from a private generator so the global RNG stream, and so
every other parameter's start, stays the control's. Layer 8's values are 64 wide per head: attention reads
the leading 64 channels of each head of aux_v, so the identity read passes z[h, :64]. Adam settings: G as
#422's ve_gate_bank, lam the same without weight decay, P, U and V as MUDD's projections (lr_mul 0.25); the
paper trains its projections with Muon. fp8 scales are dynamic (this step's amax), not #422's fixed or
delayed scales: z is not normed and P starts at zero.
"""
import torch
import torch.nn.functional as F
from torch import nn

LAYERS = (2, 8)
MODES = ("identity", "proj", "lowrank", "fp8", "stacked")
GATE_CHANNELS = 6  # #422's VALUE_EMBED_GATE_CHANNELS
RANK = 128         # lowrank (user decision 2026-12-27)
V_SEED = 2611      # lowrank's private generator for V
E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
_FP8_MAX = {E4M3: 448.0, E5M2: 57344.0}


def init_read(model, mode, v_dims):
    """Zero parameters (and lowrank's V from a private generator): the global RNG stream is untouched."""
    assert mode in MODES and len(v_dims) == len(LAYERS)
    model.chorus_mode = mode
    model.chorus_v_dims = tuple(v_dims)
    H, dim, dev = model.num_heads, model.ngram_dim, model.device
    bf16 = torch.bfloat16
    model.chorus_gate = nn.Parameter(torch.zeros(len(LAYERS), H, 2 * GATE_CHANNELS, dtype=bf16, device=dev))
    if mode == "identity":
        model.chorus_scale = nn.Parameter(torch.zeros(len(LAYERS), H, device=dev))
    elif mode == "lowrank":
        model.chorus_up = nn.Parameter(torch.zeros(len(LAYERS), H * max(v_dims), RANK, dtype=bf16, device=dev))
        gen = torch.Generator(device="cpu").manual_seed(V_SEED)
        rows = [torch.linalg.qr(torch.randn(dim, RANK, generator=gen, dtype=torch.float64))[0].T for _ in LAYERS]
        model.chorus_down = nn.Parameter(torch.stack(rows).to(dtype=bf16, device=dev))   # [2, RANK, 768]
    elif mode == "stacked":
        model.chorus_proj = nn.Parameter(torch.zeros(H * sum(v_dims), dim, dtype=bf16, device=dev))  # [1152, 768]
    else:
        model.chorus_proj = nn.Parameter(torch.zeros(len(LAYERS), H * max(v_dims), dim, dtype=bf16, device=dev))


def labels(model):
    return {"identity": ("chorus_gate", "chorus_scale"), "lowrank": ("chorus_gate", "chorus_up", "chorus_down")}.get(
        model.chorus_mode, ("chorus_gate", "chorus_proj"))


def used_params(model):
    """Trainable values the read uses (layer 8's unused rows excluded)."""
    n = model.chorus_gate.numel()
    if model.chorus_mode == "identity":
        return n + model.chorus_scale.numel()
    rows = [model.num_heads * d for d in model.chorus_v_dims]
    if model.chorus_mode == "lowrank":
        return n + sum(r * RANK + RANK * model.ngram_dim for r in rows)
    return n + sum(r * model.ngram_dim for r in rows)


def _stacked_bounds(model):
    """stacked: each layer's [start, end) rows of the stacked P, as Python ints (a tensor's .tolist() inside the
    compiled forward becomes a data-dependent size and fails to compile)."""
    bounds, start = [], 0
    for d in model.chorus_v_dims:
        bounds.append((start, start + model.num_heads * d))
        start += model.num_heads * d
    return bounds


def weights(model):
    """{layer: (gate [H, 12], read)}: read is lam [H] (fp32), P [H * v_dim, 768], ("lowrank", U, V), ("fp8", P)
    or ("stacked", start, end), the layer's columns of prepare()'s one GEMM."""
    mode, H = model.chorus_mode, model.num_heads
    if mode == "identity":
        reads = model.chorus_scale.unbind(0)
    elif mode == "lowrank":
        reads = [("lowrank", u[:H * d], v) for u, v, d in
                 zip(model.chorus_up.unbind(0), model.chorus_down.unbind(0), model.chorus_v_dims)]
    elif mode == "stacked":
        reads = [("stacked", a, b) for a, b in _stacked_bounds(model)]
    else:
        reads = [p[:H * d] for p, d in zip(model.chorus_proj.unbind(0), model.chorus_v_dims)]
        if mode == "fp8":
            reads = [("fp8", p) for p in reads]
    return {layer: (g, r) for layer, g, r in zip(LAYERS, model.chorus_gate.unbind(0), reads)}


# ---- fp8 ------------------------------------------------------------------------------------------------

def quantize(x, fmt):
    """(fp8 copy of x / s, s) with s = amax(x) / fmt max (clamped away from 0, so an all-zero x stays zero)."""
    lim = _FP8_MAX[fmt]
    s = (x.abs().amax().float().clamp(min=1e-12) / lim).reshape(())
    return (x.float() / s).clamp(-lim, lim).to(fmt), s


@torch.library.custom_op("nanogpt::chorus_f8_mm", mutates_args=())
def f8_mm(a: torch.Tensor, b: torch.Tensor, a_scale: torch.Tensor, b_scale: torch.Tensor, fast_accum: bool) -> torch.Tensor:
    """a @ b.T in bf16 from fp8 a [M, K] and b [N, K], both row-major. CPU (tests): the same product in fp32."""
    if a.is_cuda:
        return torch._scaled_mm(a, b.T, out_dtype=torch.bfloat16, scale_a=a_scale.float(), scale_b=b_scale.float(),
                                use_fast_accum=fast_accum)
    return ((a.float() * a_scale) @ (b.float() * b_scale).T).to(torch.bfloat16)


@f8_mm.register_fake
def _(a, b, a_scale, b_scale, fast_accum):
    return a.new_empty((a.shape[0], b.shape[0]), dtype=torch.bfloat16)


class F8Linear(torch.autograd.Function):
    """y = z P^T from fp8 operands; dz = g P and dP = g^T z from the e5m2 gradient. z's fp8 copies come
    from prepare() (once per forward, shared by both layers); z itself only carries the gradient."""

    @staticmethod
    def forward(ctx, z, weight, z_f8, z_f8_t, z_s):
        w_f8, w_s = quantize(weight, E4M3)
        ctx.save_for_backward(z_f8_t, w_f8.t().contiguous(), z_s, w_s)
        return f8_mm(z_f8, w_f8, z_s, w_s, True)

    @staticmethod
    def backward(ctx, grad):
        z_f8_t, w_f8_t, z_s, w_s = ctx.saved_tensors
        g_f8, g_s = quantize(grad.contiguous(), E5M2)
        dz = f8_mm(g_f8, w_f8_t, g_s, w_s, False)                       # [N, 768]
        dw = f8_mm(g_f8.t().contiguous(), z_f8_t, g_s, z_s, False)      # [out, 768]
        return dz, dw, None, None, None


def prepare(model, z):
    """Once per forward. fp8: z's e4m3 copy, its transpose and scale. stacked: both layers' reads, z P^T
    [B, T, 1152], in one GEMM. Else None."""
    if model.chorus_mode == "stacked":
        return F.linear(z, model.chorus_proj)
    if model.chorus_mode != "fp8":
        return None
    z_f8, z_s = quantize(z.detach().reshape(-1, z.size(-1)), E4M3)
    return z_f8, z_f8.t().contiguous(), z_s


# ---- the read ---------------------------------------------------------------------------------------------

def read(z, gate_head, gate_w, weight, head_dim, prep=None):
    """z [B, T, 768] and gate_head [B, T, 6] (bf16). Returns the value addition [B, T, H, head_dim]."""
    B, T = z.shape[:2]
    H = gate_w.size(0)
    gate_in = torch.cat([gate_head, z[..., :GATE_CHANNELS]], dim=-1)
    g = 2 * torch.sigmoid(F.linear(gate_in, gate_w)).view(B, T, H, 1)
    if isinstance(weight, tuple) and weight[0] == "stacked":
        flat = prep[..., weight[1]:weight[2]]
    elif isinstance(weight, tuple) and weight[0] == "lowrank":
        _, up, down = weight
        flat = F.linear(F.linear(z, down), up)
    elif isinstance(weight, tuple):
        flat = F8Linear.apply(z.reshape(B * T, -1), weight[1], *prep)
    elif weight.dim() == 1:
        return g * (z.view(B, T, H, head_dim) * weight.to(z.dtype)[:, None])
    else:
        flat = F.linear(z, weight)
    v_dim = flat.size(-1) // H
    r = flat.view(B, T, H, v_dim)
    if v_dim < head_dim:
        r = F.pad(r, (0, head_dim - v_dim))  # attention reads the leading v_dim of each head
    return g * r


def startup_line(model):
    rank = f" rank={RANK}" if model.chorus_mode == "lowrank" else ""
    return (f"RTX_CHORUS mode={model.chorus_mode}{rank} layers={','.join(map(str, LAYERS))} "
            f"heads={model.num_heads} params={used_params(model)}")


@torch.no_grad()
def check_learned(model, print0):
    """After the final validation: each layer's zero-started read weight must have left zero, and every
    read weight (lowrank's V too) and gate must stay finite."""
    mode, H = model.chorus_mode, model.num_heads
    if mode == "identity":
        reads = [r.abs().amax() for r in model.chorus_scale]
    elif mode == "lowrank":
        reads = [u[:H * d].float().abs().amax() for u, d in zip(model.chorus_up, model.chorus_v_dims)]
    elif mode == "stacked":
        reads = [model.chorus_proj[a:b].float().abs().amax() for a, b in _stacked_bounds(model)]
    else:
        reads = [p[:H * d].float().abs().amax() for p, d in zip(model.chorus_proj, model.chorus_v_dims)]
    gates = [g.float().abs().amax() for g in model.chorus_gate]
    extra = [model.chorus_down.float().abs().amax()] if mode == "lowrank" else []
    stats = torch.stack(reads + gates + extra)
    if not (torch.isfinite(stats).all() and (torch.stack(reads) > 0).all()).item():
        raise RuntimeError(f"Inactive or nonfinite Chorus read: {stats.tolist()}")
    parts = [f"L{l}_read_max={r:.4g} L{l}_gate_max={g:.4g}" for l, r, g in zip(LAYERS, reads, gates)]
    print0("chorus " + " ".join(parts), console=True)
    print0(f"CHORUS_CHECK learned=1 mode={mode} layers={','.join(map(str, LAYERS))}", console=True)
