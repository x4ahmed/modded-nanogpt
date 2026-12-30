"""Chorus n-gram value read (arXiv 2611.23386, Eq. 4) on attention layer 8 (lean) or layers 2 and 8 of #422.

z is #422's hashed n-gram vector x0_bigram (signed bigram + trigram rows, 768 wide), computed once per
token and so far only added to the residual stream. On each read layer the head-h value gets

    v_h <- v_h + g_h * r_h,     g = 2 sigmoid(G_l [norm(h)[:6], z[:6]]),     r = P_l z

P_2 is [768, 768] and P_8 [384, 768] (layer 8's values are 6 heads x 64). Knob CHORUS (config.py):
    lean (default): layer 8 only, fp8 GEMMs; the read stays 64 wide per head (no pad: attention reads only
                    layer 8's leading 64 value channels, so layer 8's aux_v reaches it 64 wide, the same math);
                    the gradient in e4m3 at the fixed scale 2/448 (no amax pass; transposed fp8 copies by #422's
                    glue_fp8_t)
    fp8:            layers 2 and 8, the three GEMMs of P z in fp8 (e4m3 z and P, e5m2 gradient, each scaled by
                    its own current amax); measured on 8xH100 2026-12-29: -4.90 mnat, +0.80 s (does not pay)
    proj:           fp8's read in bf16
    off:            #422 unchanged
The same code was measured on one RTX 5090 (branch experiment/chorus, docs/chorus.md there; five seeds each:
proj -0.003898, fp8 -0.004484, lean -0.002846 validation loss; lean's GPU work 21% of fp8's).
lean (user 2026-12-29/30: layer 8 only, no pad, static scale) is RTX_CHORUS=fp8 RTX_CHORUS_LAYERS=8
RTX_CHORUS_NARROW=1 RTX_CHORUS_SCALE=static there. Its static scale is an own choice: #422 quantizes the same value
gradient to e4m3 at 1/448 (record #360), and the read's gradient is that times a gate below 2.

User decisions (2026-12-27): the read layers (2 and 8: value-embedding layers without MUDD's value path), the
gate (the form of #422's value-embedding gate: 6 channels of the normed attention input, then 6 of z), the
projection, fp8 for the forward and both backward GEMMs.
Own choices (labelled, not from the paper): P and G start at zero (gate 1), so step 0 is #422's forward, as the
paper's zero-initialized projection makes it, and no RNG is drawn. Adam settings: G as #422's ve_gate_bank, P as
MUDD's projections (lr_mul 0.25), both replicated; the paper trains its projections with Muon. fp8 scales are
dynamic (this step's amax), not #422's fixed or delayed scales: z is not normed and P starts at zero. The fp8 read
also runs in validation (as on the 5090), unlike #422's own fp8, which is training-only.
"""
import torch
import torch.nn.functional as F
from torch import nn

LAYERS = (2, 8)
MODES = ("lean", "fp8", "proj")
MODE_LAYERS = {"lean": (8,), "fp8": LAYERS, "proj": LAYERS}
STATIC_GRAD_SCALE = 2.0 / 448.0  # lean: e4m3, saturating beyond |2| (#422's 1/448 times the gate bound 2)
GATE_CHANNELS = 6  # #422's VALUE_EMBED_GATE_CHANNELS
E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
_FP8_MAX = {E4M3: 448.0, E5M2: 57344.0}
LABELS = ("chorus_gate", "chorus_proj")


def init_read(model, mode, v_dims):
    """Zero parameters: the global RNG stream, and so every other parameter's start, is #422's."""
    assert mode in MODES and len(v_dims) == len(MODE_LAYERS[mode])
    model.chorus_mode = mode
    model.chorus_layers = MODE_LAYERS[mode]
    model.chorus_v_dims = tuple(v_dims)
    H, dim, dev = model.num_heads, model.ngram_dim, model.device
    bf16 = torch.bfloat16
    n = len(model.chorus_layers)
    model.chorus_gate = nn.Parameter(torch.zeros(n, H, 2 * GATE_CHANNELS, dtype=bf16, device=dev))
    model.chorus_proj = nn.Parameter(torch.zeros(n, H * max(v_dims), dim, dtype=bf16, device=dev))


def used_params(model):
    """Trainable values the read uses (layer 8's unused rows excluded)."""
    return model.chorus_gate.numel() + sum(model.num_heads * d * model.ngram_dim for d in model.chorus_v_dims)


def weights(model):
    """{layer: (gate [H, 12], P [H * v_dim, 768] or ("fp8", P))}."""
    H = model.num_heads
    reads = [p[:H * d] for p, d in zip(model.chorus_proj.unbind(0), model.chorus_v_dims)]
    if model.chorus_mode in ("fp8", "lean"):
        reads = [("fp8", p) for p in reads]
    return {layer: (g, r) for layer, g, r in zip(model.chorus_layers, model.chorus_gate.unbind(0), reads)}


# ---- fp8 ------------------------------------------------------------------------------------------------

def quantize(x, fmt):
    """(fp8 copy of x / s, s) with s = amax(x) / fmt max (clamped away from 0, so an all-zero x stays zero)."""
    lim = _FP8_MAX[fmt]
    s = (x.abs().amax().float().clamp(min=1e-12) / lim).reshape(())
    return (x.float() / s).clamp(-lim, lim).to(fmt), s


def fp8_t(x):
    """[N, M] row-major transpose of a row-major fp8 [M, N]: #422's coalesced op on the GPU, a copy on the CPU."""
    if x.is_cuda:  # registered by track_1_short/perf/kernels/mlp.py, which gpt.py imports (gpu_check.py too)
        return torch.ops.nanogpt.glue_fp8_t(x)
    return x.t().contiguous()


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
    """y = z P^T from fp8 operands; dz = g P and dP = g^T z from the fp8 gradient (fp8: e5m2 at its amax; lean:
    e4m3 at the fixed STATIC_GRAD_SCALE). z's fp8 copies come from prepare() (once per forward, shared by the read
    layers); z itself only carries the gradient."""

    @staticmethod
    def forward(ctx, z, weight, z_f8, z_f8_t, z_s, static=False):
        w_f8, w_s = quantize(weight, E4M3)
        ctx.static = static
        ctx.save_for_backward(z_f8_t, fp8_t(w_f8) if static else w_f8.t().contiguous(), z_s, w_s)
        return f8_mm(z_f8, w_f8, z_s, w_s, True)

    @staticmethod
    def backward(ctx, grad):
        z_f8_t, w_f8_t, z_s, w_s = ctx.saved_tensors
        if ctx.static:  # fixed scale, e4m3: one cast pass and one coalesced transpose, no amax
            g_s = torch.full((), STATIC_GRAD_SCALE, dtype=torch.float32, device=grad.device)
            g_f8 = (grad.contiguous().float() / g_s).clamp(-448.0, 448.0).to(E4M3)
            g_f8_t = fp8_t(g_f8)
        else:
            g_f8, g_s = quantize(grad.contiguous(), E5M2)
            g_f8_t = g_f8.t().contiguous()
        dz = f8_mm(g_f8, w_f8_t, g_s, w_s, False)                       # [N, 768]
        dw = f8_mm(g_f8_t, z_f8_t, g_s, z_s, False)                     # [out, 768]
        return dz, dw, None, None, None, None


def prepare(model, z):
    """Once per forward. fp8 and lean: z's e4m3 copy, its transpose and scale (lean: and the static flag). proj: None."""
    if model.chorus_mode == "proj":
        return None
    z_f8, z_s = quantize(z.detach().reshape(-1, z.size(-1)), E4M3)
    if model.chorus_mode == "lean":
        return z_f8, fp8_t(z_f8), z_s, True
    return z_f8, z_f8.t().contiguous(), z_s


# ---- the read ---------------------------------------------------------------------------------------------

def read(z, gate_head, gate_w, weight, head_dim, prep=None):
    """z [B, T, 768] and gate_head [B, T, 6] (bf16). Returns the value addition [B, T, H, head_dim]."""
    B, T = z.shape[:2]
    H = gate_w.size(0)
    gate_in = torch.cat([gate_head, z[..., :GATE_CHANNELS]], dim=-1)
    g = 2 * torch.sigmoid(F.linear(gate_in, gate_w)).view(B, T, H, 1)
    if isinstance(weight, tuple):
        flat = F8Linear.apply(z.reshape(B * T, -1), weight[1], *prep)
    else:
        flat = F.linear(z, weight)
    v_dim = flat.size(-1) // H
    r = flat.view(B, T, H, v_dim)
    if v_dim < head_dim:
        r = F.pad(r, (0, head_dim - v_dim))  # attention reads the leading v_dim of each head
    return g * r


def value_add(model, ve_gate, ve_view, z, gate_head, gate_w, weight, head_dim, prep=None):
    """A read layer's aux_v: g_ve * ve + g * r as [B, T, H, width]. fp8, proj: full head width, the read padded.
    lean: width v_dim, the channels attention reads (attention.py views aux_v per head at either width)."""
    if model.chorus_mode != "lean":
        return ve_gate * ve_view + read(z, gate_head, gate_w, weight, head_dim, prep)
    B, T, H = ve_view.shape[:3]
    gate_in = torch.cat([gate_head, z[..., :GATE_CHANNELS]], dim=-1)
    g = 2 * torch.sigmoid(F.linear(gate_in, gate_w)).view(B, T, H, 1)
    flat = F8Linear.apply(z.reshape(B * T, -1), weight[1], *prep)
    v_dim = flat.size(-1) // H
    return ve_gate * ve_view[..., :v_dim] + g * flat.view(B, T, H, v_dim)


def startup_line(model):
    """The proof line the pool statistics look for (rank 0, printed once)."""
    return (f"CHORUS mode={model.chorus_mode} layers={','.join(map(str, model.chorus_layers))} "
            f"heads={model.num_heads} params={used_params(model)}")


@torch.no_grad()
def check_learned(model, print0):
    """After the final validation: each layer's zero-started P must have left zero, and P and the gate stay finite."""
    H = model.num_heads
    reads = [p[:H * d].float().abs().amax() for p, d in zip(model.chorus_proj, model.chorus_v_dims)]
    gates = [g.float().abs().amax() for g in model.chorus_gate]
    stats = torch.stack(reads + gates)
    if not (torch.isfinite(stats).all() and (torch.stack(reads) > 0).all()).item():
        raise RuntimeError(f"Inactive or nonfinite Chorus read: {stats.tolist()}")
    layers = model.chorus_layers
    parts = [f"L{l}_read_max={r:.4g} L{l}_gate_max={g:.4g}" for l, r, g in zip(layers, reads, gates)]
    print0("chorus " + " ".join(parts), console=True)
    print0(f"CHORUS_CHECK learned=1 mode={model.chorus_mode} layers={','.join(map(str, layers))}", console=True)
