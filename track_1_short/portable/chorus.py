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

Speed variants (docs/chorus.md, "Speed variants", user 2026-12-29; proj and fp8 only; defaults = the runs above):
    layers=2 or 8   one read layer instead of two (option 4; an architecture variant, its gain is what is tested)
    narrow          layer 8's read stays 64 wide per head: no pad, and its aux_v reaches attention 64 wide (attention
                    reads only the leading v_dim channels of each head, so this is the same math; option 1)
    fused           aux_v = g_ve * ve + g * r in one Triton kernel, its backward in another (chorus_kernels.py; the
                    same math up to bf16 rounding; implies narrow; option 2)
    scale=static    fp8: the read's gradient in e4m3 at the fixed scale 2/448, without an amax pass (option 3). Own
                    choice following #422: it quantizes the same value gradient to e4m3 at 1/448 (record #360), and
                    the read's gradient is that gradient times a gate below 2. z's scale stays dynamic; z's and the
                    gradient's transposed fp8 copies come from #422's coalesced transpose (glue_fp8_t).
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


def init_read(model, mode, v_dims, layers=LAYERS, narrow=False, fused=False, scale="dynamic", probe=False,
              val_both=False):
    """Zero parameters (and lowrank's V from a private generator): the global RNG stream is untouched."""
    assert mode in MODES and len(v_dims) == len(layers) and set(layers) <= set(LAYERS)
    assert (tuple(layers) == LAYERS and not narrow and not fused) or mode in ("proj", "fp8")
    assert scale in ("dynamic", "static") and (scale == "dynamic" or mode == "fp8")
    model.chorus_mode = mode
    model.chorus_v_dims = tuple(v_dims)
    model.chorus_layers = tuple(layers)
    model.chorus_narrow = narrow or fused
    model.chorus_fused = fused
    model.chorus_scale_mode = scale
    # Diagnostics (config.py RTX_CHORUS_PROBE / _VAL_BOTH): plain tensor attributes, not parameters, so no optimizer
    # sees them. probe: F8Linear's backward returns its gradient statistics as this leaf's gradient (PROBE_FIELDS).
    # exact: 0 or 1; at 1 the eval read is the bf16 F.linear (a tensor, so flipping it does not recompile).
    assert not probe or (mode == "fp8" and scale == "static")
    assert not val_both or (mode == "fp8" and narrow and not fused)
    model.chorus_probe = torch.zeros(len(PROBE_FIELDS), device=model.device, requires_grad=True) if probe else None
    model.chorus_val_both = val_both
    model.chorus_exact = torch.zeros((), dtype=torch.bfloat16, device=model.device) if val_both else None
    H, dim, dev = model.num_heads, model.ngram_dim, model.device
    bf16 = torch.bfloat16
    model.chorus_gate = nn.Parameter(torch.zeros(len(layers), H, 2 * GATE_CHANNELS, dtype=bf16, device=dev))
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
        model.chorus_proj = nn.Parameter(torch.zeros(len(layers), H * max(v_dims), dim, dtype=bf16, device=dev))


def read_layers():
    """The read layers the run's knob selects (RTX_CHORUS_LAYERS)."""
    from track_1_short.portable import config
    return config.CHORUS_LAYERS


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
    return {layer: (g, r) for layer, g, r in zip(model.chorus_layers, model.chorus_gate.unbind(0), reads)}


# ---- fp8 ------------------------------------------------------------------------------------------------

def quantize(x, fmt):
    """(fp8 copy of x / s, s) with s = amax(x) / fmt max (clamped away from 0, so an all-zero x stays zero)."""
    lim = _FP8_MAX[fmt]
    s = (x.abs().amax().float().clamp(min=1e-12) / lim).reshape(())
    return (x.float() / s).clamp(-lim, lim).to(fmt), s


STATIC_GRAD_SCALE = 2.0 / 448.0  # scale=static: e4m3, saturating beyond |2| (#422's 1/448 times the gate bound 2)
# The probe's gradient statistics, summed over backward calls: elements, saturated (|g| > 2), flushed to zero (g != 0,
# e4m3 0), subnormal (|g / s| < 2^-6), squared error of the static e4m3 copy, of an e5m2 copy at its amax (the dynamic
# mode), the squared gradient, the per-call amax, calls.
PROBE_FIELDS = ("n", "sat", "flush", "subnormal", "err_static", "err_e5m2", "sq", "amax", "calls")


def probe_stats(grad, g_s, g_f8):
    x = grad.float()
    q = (x / g_s).abs()
    deq = g_f8.float() * g_s
    e5, e5_s = quantize(grad, E5M2)
    return torch.stack([torch.ones((), device=x.device) * x.numel(), (q > 448.0).sum().float(),
                        ((x != 0) & (g_f8.float() == 0)).sum().float(), ((q > 0) & (q < 2.0 ** -6)).sum().float(),
                        (deq - x).square().sum(), (e5.float() * e5_s - x).square().sum(), x.square().sum(),
                        x.abs().amax(), torch.ones((), device=x.device)])


def probe_line(step, probe):
    """RTX_CHORUS_PROBE line from the probe's summed statistics; zeroes them."""
    s = dict(zip(PROBE_FIELDS, probe.grad.tolist()))
    probe.grad.zero_()
    n = max(s["n"], 1.0)
    return (f"RTX_CHORUS_PROBE step:{step} calls={s['calls']:.0f} amax_mean={s['amax'] / max(s['calls'], 1):.4g} "
            f"rms={(s['sq'] / n) ** 0.5:.4g} sat={100 * s['sat'] / n:.4f}% flush={100 * s['flush'] / n:.4f}% "
            f"subnormal={100 * s['subnormal'] / n:.3f}% rel_err_static={(s['err_static'] / max(s['sq'], 1e-30)) ** 0.5:.4f} "
            f"rel_err_e5m2={(s['err_e5m2'] / max(s['sq'], 1e-30)) ** 0.5:.4f}")


def fp8_t(x):
    """[N, M] row-major transpose of a row-major fp8 [M, N]: #422's coalesced op on the GPU, a copy on the CPU."""
    if x.is_cuda:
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
    """y = z P^T from fp8 operands; dz = g P and dP = g^T z from the e5m2 gradient. z's fp8 copies come
    from prepare() (once per forward, shared by both layers); z itself only carries the gradient."""

    @staticmethod
    def forward(ctx, z, weight, z_f8, z_f8_t, z_s, static=False, probe=None):
        w_f8, w_s = quantize(weight, E4M3)
        ctx.static = static
        ctx.probe = probe is not None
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
        stats = probe_stats(grad, g_s, g_f8) if ctx.probe else None    # diagnostics only (RTX_CHORUS_PROBE)
        return dz, dw, None, None, None, None, stats


def prepare(model, z):
    """Once per forward. fp8: z's e4m3 copy, its transpose and scale. stacked: both layers' reads, z P^T
    [B, T, 1152], in one GEMM. Else None."""
    if model.chorus_mode == "stacked":
        return F.linear(z, model.chorus_proj)
    if model.chorus_mode != "fp8":
        return None
    z_f8, z_s = quantize(z.detach().reshape(-1, z.size(-1)), E4M3)
    if model.chorus_scale_mode == "static":
        if model.chorus_probe is not None:
            return z_f8, fp8_t(z_f8), z_s, True, model.chorus_probe
        return z_f8, fp8_t(z_f8), z_s, True
    return z_f8, z_f8.t().contiguous(), z_s


# ---- the read ---------------------------------------------------------------------------------------------

def _gate(z, gate_head, gate_w):
    B, T = z.shape[:2]
    gate_in = torch.cat([gate_head, z[..., :GATE_CHANNELS]], dim=-1)
    return 2 * torch.sigmoid(F.linear(gate_in, gate_w)).view(B, T, gate_w.size(0), 1)


def _flat(z, weight, prep):
    """proj or fp8: P z as [B * T, H * v_dim] (fp8) or [B, T, H * v_dim] (proj)."""
    if isinstance(weight, tuple):
        return F8Linear.apply(z.reshape(-1, z.size(-1)), weight[1], *prep)
    return F.linear(z, weight)


def value_add(model, ve_gate, ve_view, z, gate_head, gate_w, weight, head_dim, prep=None):
    """aux_v of a read layer: g_ve * ve + g * r, [B, T, H, width]. Default: full head width, the read padded (the runs
    so far). narrow: width v_dim (attention reads only the leading v_dim channels per head). fused: the same in one
    kernel (gated_add)."""
    if not model.chorus_narrow:
        return ve_gate * ve_view + read(z, gate_head, gate_w, weight, head_dim, prep)
    B, T, H = ve_view.shape[:3]
    g = _gate(z, gate_head, gate_w)
    flat = _flat(z, weight, prep)
    if model.chorus_val_both and not model.training:  # exact = 1: the bf16 read; at 0 this is the fp8 read exactly
        exact = model.chorus_exact
        flat = flat * (1 - exact) + F.linear(z, weight[1]).reshape(flat.shape) * exact
    v_dim = flat.size(-1) // H
    if model.chorus_fused:
        assert B == 1
        out = torch.ops.nanogpt.chorus_gated_add(ve_gate.reshape(T, H), ve_view.reshape(T, H * head_dim),
                                                 g.reshape(T, H), flat.reshape(T, H * v_dim), v_dim)
        return out.view(B, T, H, v_dim)
    return ve_gate * ve_view[..., :v_dim] + g * flat.view(B, T, H, v_dim)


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


# ---- fused gated add (option 2): aux = g_ve * ve[:, :v] + g * r per head, and its backward -----------------------

def _acc(x):
    """The kernel's fp32 accumulation (fp64 inputs stay fp64, for the CPU tests)."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


def gated_add_reference(ve_gate, ve, g, r, v_dim):
    """fp32 math of the fused kernel. ve_gate, g [T, H]; ve [T, H * D]; r [T, H * v_dim] -> [T, H * v_dim] in r's dtype."""
    T, H = g.shape
    ve4 = _acc(ve.view(T, H, -1)[..., :v_dim])
    out = _acc(ve_gate)[..., None] * ve4 + _acc(g)[..., None] * _acc(r.view(T, H, v_dim))
    return out.reshape(T, H * v_dim).to(r.dtype)


def gated_add_backward_reference(grad, ve_gate, ve, g, r, v_dim):
    """(d ve_gate [T, H], d ve [T, H * D] (zero beyond v_dim), d g [T, H], d r [T, H * v_dim]) in the inputs' dtypes."""
    T, H = g.shape
    D = ve.size(1) // H
    gr = _acc(grad.view(T, H, v_dim))
    ve4 = _acc(ve.view(T, H, D)[..., :v_dim])
    d_ve = gr.new_zeros(T, H, D)
    d_ve[..., :v_dim] = _acc(ve_gate)[..., None] * gr
    return ((gr * ve4).sum(-1).to(ve_gate.dtype), d_ve.reshape(T, H * D).to(ve.dtype),
            (gr * _acc(r.view(T, H, v_dim))).sum(-1).to(g.dtype), (_acc(g)[..., None] * gr).reshape(T, -1).to(r.dtype))


@torch.library.custom_op("nanogpt::chorus_gated_add", mutates_args=())
def gated_add(ve_gate: torch.Tensor, ve: torch.Tensor, g: torch.Tensor, r: torch.Tensor, v_dim: int) -> torch.Tensor:
    if ve.is_cuda:
        from track_1_short.portable import chorus_kernels
        return chorus_kernels.gated_add_forward(ve_gate.contiguous(), ve.contiguous(), g.contiguous(), r.contiguous(), v_dim)
    return gated_add_reference(ve_gate, ve, g, r, v_dim)


@gated_add.register_fake
def _(ve_gate, ve, g, r, v_dim):
    return r.new_empty((r.shape[0], g.shape[1] * v_dim))


@torch.library.custom_op("nanogpt::chorus_gated_add_bwd", mutates_args=())
def gated_add_bwd(grad: torch.Tensor, ve_gate: torch.Tensor, ve: torch.Tensor, g: torch.Tensor, r: torch.Tensor,
                  v_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if ve.is_cuda:
        from track_1_short.portable import chorus_kernels
        return chorus_kernels.gated_add_backward(grad.contiguous(), ve_gate.contiguous(), ve.contiguous(),
                                                 g.contiguous(), r.contiguous(), v_dim)
    return gated_add_backward_reference(grad, ve_gate, ve, g, r, v_dim)


@gated_add_bwd.register_fake
def _(grad, ve_gate, ve, g, r, v_dim):
    return (ve_gate.new_empty(ve_gate.shape), ve.new_empty(ve.shape), g.new_empty(g.shape), r.new_empty(r.shape))


def _gated_add_setup(ctx, inputs, output):
    ve_gate, ve, g, r, v_dim = inputs
    ctx.save_for_backward(ve_gate, ve, g, r)
    ctx.v_dim = v_dim


def _gated_add_backward(ctx, grad):
    ve_gate, ve, g, r = ctx.saved_tensors
    d_gate, d_ve, d_g, d_r = torch.ops.nanogpt.chorus_gated_add_bwd(grad.contiguous(), ve_gate, ve, g, r, ctx.v_dim)
    return d_gate, d_ve, d_g, d_r, None


gated_add.register_autograd(_gated_add_backward, setup_context=_gated_add_setup)


def check_fused_kernel(device, tokens=1000, seed=7):
    """None if the Triton gated add matches the fp32 reference on this card, forward and backward, else what differs.
    At start-up (untimed), before anything trains on it."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    H, D = 6, 128
    for v_dim in (128, 64):
        ins = [torch.randn(tokens, H, generator=gen), torch.randn(tokens, H * D, generator=gen),
               torch.randn(tokens, H, generator=gen), torch.randn(tokens, H * v_dim, generator=gen)]
        ins = [x.bfloat16() for x in ins]
        grad = torch.randn(tokens, H * v_dim, generator=gen).bfloat16()
        want = [gated_add_reference(*ins, v_dim)] + list(gated_add_backward_reference(grad, *ins, v_dim))
        dev_ins = [x.to(device) for x in ins]
        got = [torch.ops.nanogpt.chorus_gated_add(*dev_ins, v_dim)]
        got += list(torch.ops.nanogpt.chorus_gated_add_bwd(grad.to(device), *dev_ins, v_dim))
        for name, a, b in zip(("aux", "d_ve_gate", "d_ve", "d_g", "d_r"), got, want):
            err = ((a.float().cpu() - b.float()).norm() / b.float().norm().clamp(min=1e-30)).item()
            if not err < 1e-2:
                return f"v_dim {v_dim} {name}: relative error {err:.3g}"
    return None


def startup_line(model):
    rank = f" rank={RANK}" if model.chorus_mode == "lowrank" else ""
    flags = "".join(f" {k}=1" for k, on in (("narrow", model.chorus_narrow and not model.chorus_fused),
                                              ("fused", model.chorus_fused)) if on)
    flags += " scale=static" if model.chorus_scale_mode == "static" else ""
    return (f"RTX_CHORUS mode={model.chorus_mode}{rank} layers={','.join(map(str, model.chorus_layers))} "
            f"heads={model.num_heads} params={used_params(model)}{flags}")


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
    parts = [f"L{l}_read_max={r:.4g} L{l}_gate_max={g:.4g}" for l, r, g in zip(model.chorus_layers, reads, gates)]
    print0("chorus " + " ".join(parts), console=True)
    print0(f"CHORUS_CHECK learned=1 mode={mode} layers={','.join(map(str, model.chorus_layers))}", console=True)
