"""Chorus n-gram value read (arXiv 2611.23386, Eq. 4) on attention layer 8.

z is the hashed n-gram vector x0_bigram (signed bigram + trigram rows, NGRAM_DIM = 512 wide), computed once per
token and so far only added to the residual stream. Layer 8's head-h value gets, next to its value embedding,

    v_h <- v_h + g_h * r_h,     g = 2 sigmoid(G [norm(h)[:6], z[:6]]),     r = P z,     P [4 heads x 64, 512]

- fp8: the three GEMMs of P z (forward, dz, dP) run in fp8 via torch._scaled_mm: z and P in e4m3 at their amax, the
  incoming gradient in e4m3 at the fixed scale 2/448 (no amax pass; the transposed fp8 copies by glue_fp8_t).
- no pad: layer 8's values are 64 wide per head and attention reads only those channels of aux_v, so the read
  and the value embedding reach attention 64 wide (attention.py views aux_v per head at either width).
Knob CHORUS (config.py): lean (default) or off (this tree's parent, PR #461, unchanged).

Measured on one RTX 5090, port of PR #422 (branch experiment/chorus, five paired seeds): -2.85 +/- 0.37 mnat
validation loss, lower on 5/5. 8xH100 on #422: the two-layer read (layers 2 and 8) gained -4.90 mnat for +0.80 s.
User decisions (2026-12-27 to 2026-12-30): the gate's form (#422's value-embedding gate), the projection, fp8 GEMMs,
layer 8 only, no pad, the static gradient scale, the port to #461.
Own choices (labelled, not from the paper): P and G start at zero (gate 1), so step 0 is the parent's forward and no
RNG is drawn. Adam: G as ve_gate_bank, P as mudd_w1 (lr_mul 0.25), both replicated; the paper trains its
projections with Muon. z and P use this step's amax (z is not normed, P starts at zero); the gradient's fixed scale
is the parent's attention-gradient scale 1/448 (record #360) times the gate's bound 2. The read also runs in fp8 in
validation (as measured on the 5090), unlike the parent's own fp8, which is training-only.
"""
import torch
import torch.nn.functional as F
from torch import nn

MODE_LAYERS = {"lean": (8,)}
STATIC_GRAD_SCALE = 2.0 / 448.0  # e4m3, saturating beyond |2|
GATE_CHANNELS = 6  # VALUE_EMBED_GATE_CHANNELS
E4M3 = torch.float8_e4m3fn
LABELS = ("chorus_gate", "chorus_proj")


def init_read(model, mode, v_dims):
    """Zero parameters: the global RNG stream, and so every other parameter's start, is the parent's."""
    assert mode in MODE_LAYERS and len(v_dims) == len(MODE_LAYERS[mode])
    model.chorus_mode = mode
    model.chorus_layers = MODE_LAYERS[mode]
    model.chorus_v_dims = tuple(v_dims)
    H, dim, dev = model.num_heads, model.ngram_dim, model.device
    n = len(model.chorus_layers)
    model.chorus_gate = nn.Parameter(torch.zeros(n, H, 2 * GATE_CHANNELS, dtype=torch.bfloat16, device=dev))
    model.chorus_proj = nn.Parameter(torch.zeros(n, H * max(v_dims), dim, dtype=torch.bfloat16, device=dev))


def used_params(model):
    return model.chorus_gate.numel() + model.chorus_proj.numel()


def weights(model):
    """{layer: (gate [H, 12], ("fp8", P [H * v_dim, NGRAM_DIM]))}."""
    return {layer: (g, ("fp8", p)) for layer, g, p in
            zip(model.chorus_layers, model.chorus_gate.unbind(0), model.chorus_proj.unbind(0))}


# ---- fp8 ------------------------------------------------------------------------------------------------

def quantize(x, fmt=E4M3):
    """(fp8 copy of x / s, s) with s = amax(x) / 448 (clamped away from 0, so an all-zero x stays zero)."""
    s = (x.abs().amax().float().clamp(min=1e-12) / 448.0).reshape(())
    return (x.float() / s).clamp(-448.0, 448.0).to(fmt), s


def fp8_t(x):
    """[N, M] row-major transpose of a row-major fp8 [M, N]: the coalesced glue_fp8_t on the GPU, a copy on the CPU."""
    if x.is_cuda:  # registered by track_1_short/perf/kernels/mlp.py, which gpt.py imports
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
    """y = z P^T from fp8 operands; dz = g P and dP = g^T z from the e4m3 gradient at STATIC_GRAD_SCALE. z's fp8
    copies come from prepare() (once per forward); z itself only carries the gradient."""

    @staticmethod
    def forward(ctx, z, weight, z_f8, z_f8_t, z_s):
        w_f8, w_s = quantize(weight)
        ctx.save_for_backward(z_f8_t, fp8_t(w_f8), z_s, w_s)
        return f8_mm(z_f8, w_f8, z_s, w_s, True)

    @staticmethod
    def backward(ctx, grad):
        z_f8_t, w_f8_t, z_s, w_s = ctx.saved_tensors
        g_s = torch.full((), STATIC_GRAD_SCALE, dtype=torch.float32, device=grad.device)
        g_f8 = (grad.contiguous().float() / g_s).clamp(-448.0, 448.0).to(E4M3)
        dz = f8_mm(g_f8, w_f8_t, g_s, w_s, False)                       # [N, NGRAM_DIM]
        dw = f8_mm(fp8_t(g_f8), z_f8_t, g_s, z_s, False)                # [H * v_dim, NGRAM_DIM]
        return dz, dw, None, None, None


def prepare(model, z):
    """Once per forward: z's e4m3 copy, its transpose and its scale."""
    z_f8, z_s = quantize(z.detach().reshape(-1, z.size(-1)))
    return z_f8, fp8_t(z_f8), z_s


# ---- the read ---------------------------------------------------------------------------------------------

def value_add(model, ve_gate, ve_view, z, gate_head, gate_w, weight, head_dim, prep):
    """Layer 8's aux_v, g_ve * ve + g * P z, as [B, T, H, v_dim]: the channels attention reads."""
    B, T, H = ve_view.shape[:3]
    gate_in = torch.cat([gate_head, z[..., :GATE_CHANNELS]], dim=-1)
    g = 2 * torch.sigmoid(F.linear(gate_in, gate_w)).view(B, T, H, 1)
    flat = F8Linear.apply(z.reshape(B * T, -1), weight[1], *prep)
    v_dim = flat.size(-1) // H
    return ve_gate * ve_view[..., :v_dim] + g * flat.view(B, T, H, v_dim)


def startup_line(model):
    """The proof line the pool statistics look for (rank 0, printed once per process)."""
    return (f"CHORUS mode={model.chorus_mode} layers={','.join(map(str, model.chorus_layers))} "
            f"heads={model.num_heads} params={used_params(model)}")


@torch.no_grad()
def check_learned(model, print0):
    """After each trial's final validation: P must have left zero, and P and the gate stay finite."""
    reads = [p.float().abs().amax() for p in model.chorus_proj]
    gates = [g.float().abs().amax() for g in model.chorus_gate]
    stats = torch.stack(reads + gates)
    if not (torch.isfinite(stats).all() and (torch.stack(reads) > 0).all()).item():
        raise RuntimeError(f"Inactive or nonfinite Chorus read: {stats.tolist()}")
    layers = model.chorus_layers
    parts = [f"L{l}_read_max={r:.4g} L{l}_gate_max={g:.4g}" for l, r, g in zip(layers, reads, gates)]
    print0("chorus " + " ".join(parts), console=True)
    print0(f"CHORUS_CHECK learned=1 mode={model.chorus_mode} layers={','.join(map(str, layers))}", console=True)
