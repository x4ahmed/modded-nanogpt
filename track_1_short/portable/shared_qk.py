"""Shared Q/K projection for the #466 port (analysis/shared-qk-466, docs/shared-qk-466.md).

Architecture under test (per attention layer; V and everything after the projection unchanged):

    Z = s P x            [T, r]         s = the layer's sa_lambdas[0], as on the #466 projection
    [Q; K] = [A; B] Z     [T, 2 H d_qk]  then the layer's own QK-norm, rotary, SSMax, pairing, key offset
    V = s Wv x            [T, H d_v]

stored as two matrices, W1 = [Wv; P] ([H d_v + r, dim]: V first, so a layer's V and Z come from one GEMM) and
W2 = [A; B] ([2 H d_qk, r]). Phase 1 only (hardware feasibility): the forward and backward of this projection on the
port's kernels, in three precision configurations, next to the #466 projection itself; tools/shared_qk_bench.py
times them and tests/check_shared_qk.py checks them. Nothing here is wired into the trainer.

Precision configurations (everything outside the projection stays as in #466):
- fp8:    X->[V|Z] fp8, Z quantized, Z->QK fp8; backward fp8 (QK gradient e4m3 in both layouts, dZ quantized into the
          V gradient's buffer so dX and dW1 are one GEMM each).
- hybrid: X->[V|Z] fp8; Z->QK and its backward in bf16 (no Z quantize; the QK gradient in bf16); dX, dW1 fp8.
- bf16:   every affected GEMM in bf16: no x quantize, no fp8 weight caches (the weights pre-scaled by s once per
          step instead), gradients in bf16.
The #466 baseline ("orig") is PackedFP8QKVFunction's own computation split into the same kind of steps (the GPU check
compares it with PackedFP8QKVFunction bit for bit).

Each path is a list of named steps over a state dict, run in order for a forward and backward, one at a time for the
per-kernel timing, or captured as a CUDA graph. The kernels come from a backend: RealKernels (the port's Triton kernels
and its fp8 GEMM, selected_mm) or EmulatedKernels (torch, CPU; for the fp64 tests).
"""
import math
from dataclasses import dataclass, field

import torch

E4M3 = torch.float8_e4m3fn
BF16 = torch.bfloat16
CONFIGS = ("fp8", "hybrid", "bf16")
EPS = 1.1920928955078125e-7   # the QK-norm's eps (F.rms_norm's fp32 eps)
FP8_MAX = 448.0


@dataclass(frozen=True)
class LayerSpec:
    """One attention layer's projection shape and attention semantics."""
    name: str
    layers: tuple          # the #466 layers with this shape
    heads: int
    qk_dim: int
    v_dim: int
    dim: int
    paired: bool
    key_offset: bool
    rotary_dim: int = 64

    @property
    def qk_rows(self):
        return 2 * self.heads * self.qk_dim

    @property
    def v_rows(self):
        return self.heads * self.v_dim


def specs_466(dim=512, heads=4, head_dim=128, narrow=64):
    """#466's three attention shapes (gpt.py): narrow paired 0/2/5, half-V 1/8, wide 3/10 with the key offset."""
    return (LayerSpec("narrow", (0, 2, 5), heads, narrow, head_dim, dim, True, False),
            LayerSpec("half_v", (1, 8), heads, narrow, narrow, dim, False, False),
            LayerSpec("wide", (3, 10), heads, head_dim, head_dim, dim, False, True))


# ---------------------------------------------------------------------------------------------------------------
# Torch references (any dtype; fp64 for the tests and checks). Layouts as the kernels': q, k [T, H, d] or, paired,
# [2T, H/2, d]; v [T, H, d_v].

def _flip_pairs(t):
    return t.reshape(*t.shape[:-1], t.shape[-1] // 2, 2).flip(-1).reshape(t.shape)


def reference_norm_rope(qk, factor1, factor2, heads, rotary_dim, paired, key_offset, log_n=None, ssmax_s=None):
    """The forward of _qk_norm_rope_forward_kernel: qk [T, 2H, d] raw -> (q, k) in the kernel's layout."""
    T, heads2, d = qk.shape
    x = qk
    rstd = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    n = x * rstd
    logical = torch.arange(heads2, device=qk.device) % heads
    if paired:
        offset = (logical % 2) * d
        idx = offset[:, None] + torch.arange(d, device=qk.device)[None, :]          # [2H, d]
        f1 = factor1[:, idx].to(x.dtype)                                             # [T, 2H, d]
        f2 = factor2[:, idx].to(x.dtype)
    else:
        f1 = factor1[:, None, :d].to(x.dtype)
        f2 = factor2[:, None, :d].to(x.dtype)
    y = f1 * n + f2 * _flip_pairs(n)
    if key_offset:
        stationary = torch.arange(d, device=qk.device) >= rotary_dim
        shift = torch.zeros(T, heads2, d, dtype=torch.bool, device=qk.device)
        shift[1:, heads:, :] = stationary
        previous = torch.cat((n[:1], n[:-1]), dim=0)
        y = torch.where(shift, previous, y)
    q, k = y[:, :heads], y[:, heads:]
    if log_n is not None:
        tau = torch.clamp(1.0 + ssmax_s.to(x.dtype)[None, :] * log_n.to(x.dtype)[:, None], min=0.25)
        q = q * tau[..., None]
    if paired:
        q = q.reshape(T, 2, heads // 2, d).reshape(2 * T, heads // 2, d)
        k = k.reshape(T, 2, heads // 2, d).reshape(2 * T, heads // 2, d)
    return q, k


def ssmax_grad_reference(qk, grad_q, factor1, factor2, spec: LayerSpec, log_n, ssmax_s):
    """fp64 gradient of the SSMax slopes s_h at these inputs, and per head the sum of the absolute values it is built
    from: grad_h = sum_t log_n[t] [1 + s_h log_n[t] > 0.25] sum_d g[t,h,d] y[t,h,d] (y the unscaled rotated query).
    The second is the scale of the rounding error of any fp32 evaluation of that double sum."""
    T, H, d = qk.shape[0], spec.heads, spec.qk_dim
    y, _ = reference_norm_rope(qk.detach().double(), factor1.double(), factor2.double(), H, spec.rotary_dim,
                               spec.paired, spec.key_offset)
    g = grad_q.detach().double()
    if spec.paired:   # the kernel layout [2T, H/2, d] back to [T, H, d]
        y, g = (t.reshape(T, 2, H // 2, d).reshape(T, H, d) for t in (y, g))
    ln, s = log_n.double(), ssmax_s.double()
    weight = ln[:, None] * ((1 + s[None, :] * ln[:, None]) > 0.25)
    grad = ((g * y).sum(-1) * weight).sum(0)
    magnitude = ((g * y).abs().sum(-1) * weight.abs()).sum(0)
    return grad, magnitude


U32 = 2.0 ** -24   # fp32 unit roundoff


def ssmax_grad_verdict(new, orig, exact, magnitude, tokens, qk_dim):
    """Accept the split kernel's SSMax slope gradient `new` against #466's `orig` (both fp32, per head) and the fp64
    `exact` (ssmax_grad_reference, with its per-head term magnitude). Bit-equality passes. Otherwise two independent
    conditions, both per head and relative to sum|terms| (the standard forward-error scale of a computed sum):
    - order: |new - orig| <= 2 (ceil(log2 T) + ceil(log2 d) + 2) u: two fp32 evaluations of the same double sum that
      differ only in summation order (pairwise over d, then over the T tokens in blocks and partials);
    - accuracy: |new - exact| <= (ceil(log2 T) + ceil(log2 d) + 16) u: the summation chain plus up to 16 roundings per
      term (rstd, normalize, the rotary products and sum, the dot product's multiply, the log N weight; the inputs are
      bf16 in both, so the reference sees the same values).
    Returns (ok, stats)."""
    new, orig, exact = new.double(), orig.double(), exact.double()
    if torch.equal(new, orig):
        return True, {"bitwise": True}
    depth = math.ceil(math.log2(tokens)) + math.ceil(math.log2(qk_dim))
    order_bound = 2 * (depth + 2) * U32 * magnitude
    accuracy_bound = (depth + 16) * U32 * magnitude
    gap, err_new, err_orig = (new - orig).abs(), (new - exact).abs(), (orig - exact).abs()
    stats = {"bitwise": False, "gap_over_order_bound": float((gap / order_bound).max()),
             "err_new_over_accuracy_bound": float((err_new / accuracy_bound).max()),
             "err_orig_over_accuracy_bound": float((err_orig / accuracy_bound).max())}
    ok = bool((gap <= order_bound).all() and (err_new <= accuracy_bound).all())
    return ok, stats


def reference_projection(x, wq, wk, wv, s, spec: LayerSpec, factor1, factor2, log_n=None, ssmax_s=None):
    """The #466 projection: (q, k, v) from x [T, dim], Wq/Wk [H d_qk, dim], Wv [H d_v, dim], scale s."""
    T = x.shape[0]
    qk = (x @ torch.cat((wq, wk)).T) * s
    v = (x @ wv.T) * s
    q, k = reference_norm_rope(qk.view(T, 2 * spec.heads, spec.qk_dim), factor1, factor2, spec.heads, spec.rotary_dim,
                               spec.paired, spec.key_offset, log_n, ssmax_s)
    return q, k, v.view(T, spec.heads, spec.v_dim)


def reference_shared(x, w1, w2, s, spec: LayerSpec, factor1, factor2, log_n=None, ssmax_s=None):
    """The shared projection: W1 = [Wv; P], W2 = [A; B]."""
    T = x.shape[0]
    vz = (x @ w1.T) * s
    v, z = vz[:, :spec.v_rows], vz[:, spec.v_rows:]
    qk = z @ w2.T
    q, k = reference_norm_rope(qk.view(T, 2 * spec.heads, spec.qk_dim), factor1, factor2, spec.heads, spec.rotary_dim,
                               spec.paired, spec.key_offset, log_n, ssmax_s)
    return q, k, v.reshape(T, spec.heads, spec.v_dim)


def reference_grads(variant, inp):
    """fp64 autograd of the architecture a variant implements, on its inputs: ((q, k, v), {name: gradient}) with the
    gradient names of weight_grads plus 'dx'."""
    sp = inp.spec
    x = inp.x.detach().double().requires_grad_(True)
    s = inp.qkv_scale.detach().double().requires_grad_(True)
    ss = None if inp.ssmax_s is None else inp.ssmax_s.detach().double().requires_grad_(True)
    f1, f2 = inp.factor1.double(), inp.factor2.double()
    log_n = None if inp.log_n is None else inp.log_n.double()
    if variant == "orig":
        w = {n: inp.weights[n].detach().double().requires_grad_(True) for n in ("qk_w", "v_w")}
        half = sp.qk_rows // 2
        q, k, v = reference_projection(x, w["qk_w"][:half], w["qk_w"][half:], w["v_w"], s, sp, f1, f2, log_n, ss)
    else:
        w = {n: inp.weights[n].detach().double().requires_grad_(True) for n in ("w1", "w2")}
        q, k, v = reference_shared(x, w["w1"], w["w2"], s, sp, f1, f2, log_n, ss)
    torch.autograd.backward((q, k, v), tuple(g.double() for g in inp.grads))
    grads = {n: t.grad for n, t in w.items()}
    grads.update(qkv_scale=s.grad.reshape(()), dx=x.grad)
    if ss is not None:
        grads["ssmax_s"] = ss.grad
    return (q.detach(), k.detach(), v.detach()), grads


def accuracy(variant, inp, st):
    """Relative L2 error of a finished run's outputs and gradients against reference_grads."""
    (rq, rk, rv), rg = reference_grads(variant, inp)
    q, k, v = outputs(st, inp.spec)

    def rel(a, b):
        a, b = a.double().reshape(-1), b.double().reshape(-1)
        return float((a - b).norm() / b.norm().clamp_min(1e-30))
    errs = {"q": rel(q, rq), "k": rel(k, rk), "v": rel(v, rv), "dx": rel(st["dx"], rg["dx"])}
    for name, t in weight_grads(variant, st).items():
        if name in rg and t is not None and name != "qkv_scale":
            errs["d_" + name] = rel(t, rg[name])
    # The scale gradient is one sum of weight-sized products that largely cancel: its error is measured against
    # the summed terms' magnitude, sum |dL/dW * W| / |s| over the weights s multiplies.
    scaled = ("qk_w", "v_w") if variant == "orig" else ("w1",)
    terms = sum(float((rg[n] * inp.weights[n].double()).abs().sum()) for n in scaled) / abs(float(inp.qkv_scale))
    errs["d_qkv_scale"] = abs(float(st["d_qkv_scale"]) - float(rg["qkv_scale"])) / max(terms, 1e-30)
    return errs


# ---------------------------------------------------------------------------------------------------------------
# Kernel backends

def _norm_rope_backward_torch(qk_bf16, grad_q, grad_k, factor1, factor2, spec, log_n, ssmax_s):
    """fp32 autograd through reference_norm_rope, as the fused kernels compute it: (dqk [T, 2H, d] fp32, dssmax)."""
    x = qk_bf16.detach().float().clone().requires_grad_(True)
    s = None if ssmax_s is None else ssmax_s.detach().float().clone().requires_grad_(True)
    q, k = reference_norm_rope(x, factor1.float(), factor2.float(), spec.heads, spec.rotary_dim, spec.paired,
                               spec.key_offset, None if log_n is None else log_n.float(), s)
    torch.autograd.backward((q, k), (grad_q.float(), grad_k.float()))
    return x.grad, (None if s is None else s.grad)


class EmulatedKernels:
    """Torch stand-ins with the real kernels' rounding points (fp8 casts, bf16 outputs), for CPU tests."""

    @staticmethod
    def gemm_f8(a, b, sa, sb, fast):
        return ((a.float() * sa) @ (b.float() * sb)).to(BF16)

    @staticmethod
    def gemm_bf16(a, b):
        return (a.float() @ b.float()).to(BF16)

    @staticmethod
    def x_quant(x, scale):
        row = torch.clamp(x.float() * (1.0 / scale), -FP8_MAX, FP8_MAX).to(E4M3)
        return row, row.T.contiguous()

    @staticmethod
    def quant_into(src, scale, row, transposed, n=None, src_col=0, dst_col=0):
        n = src.shape[1] - src_col if n is None else n
        q = torch.clamp(src[:, src_col:src_col + n].float() / scale, -FP8_MAX, FP8_MAX).to(E4M3)
        row[:, dst_col:dst_col + n].copy_(q)
        if transposed is not None:
            transposed[dst_col:dst_col + n].copy_(q.T)

    @staticmethod
    def rope_fwd(qk, factor1, factor2, spec, log_n, ssmax_s):
        q, k = reference_norm_rope(qk.float(), factor1.float(), factor2.float(), spec.heads, spec.rotary_dim,
                                   spec.paired, spec.key_offset, None if log_n is None else log_n.float(),
                                   None if ssmax_s is None else ssmax_s.float())
        return q.to(qk.dtype), k.to(qk.dtype)

    @staticmethod
    def fused_bwd(grad_q, grad_k, grad_v, qk, factor1, factor2, spec, log_n, ssmax_s, grad_scale, qk_out, v_out):
        """The #466 fused backward (qk_out = v_out = the packed [T, QK|V] pair) or the split one. qk_out / v_out:
        (row, transposed or None, fp8?)."""
        T = qk.shape[0]
        dqk, dss = _norm_rope_backward_torch(qk, grad_q, grad_k, factor1, factor2, spec, log_n, ssmax_s)
        dqk = dqk.to(BF16).reshape(T, -1)          # the kernels round the QK gradient to bf16 first
        gv = grad_v.reshape(T, -1)
        parts = ([(torch.cat((dqk, gv), dim=1), (*qk_out, 0))] if v_out is None
                 else [(dqk, (*qk_out, 0)), (gv, v_out)])
        for src, (row, transposed, fp8, offset) in parts:
            cols = slice(offset, offset + src.shape[1])
            if fp8:
                q = (src.float() / grad_scale).to(E4M3)
                row[:, cols].copy_(q)
                transposed[cols].copy_(q.T)
            else:
                row[:, cols].copy_(src.to(BF16))
        return dss


class RealKernels:
    """The port's kernels (GPU only; imported lazily)."""

    def __init__(self):
        from track_1_short.perf.kernels.mlp import quantize_dual_layout_fused
        from track_1_short.perf.kernels.qkv_rope import qk_norm_rope_forward
        from track_1_short.perf.kernels.selected_lt import selected_mm
        from track_1_short.portable import shared_qk_kernels
        self._x_quant, self._rope, self._mm = quantize_dual_layout_fused, qk_norm_rope_forward, selected_mm
        self._k = shared_qk_kernels

    def gemm_f8(self, a, b, sa, sb, fast):
        return self._mm(a, b, scale_a=sa, scale_b=sb, use_fast_accum=fast, out_dtype=BF16)

    @staticmethod
    def gemm_bf16(a, b):
        return a @ b

    def x_quant(self, x, scale):
        return self._x_quant(x, scale, fmt=E4M3)

    def quant_into(self, src, scale, row, transposed, n=None, src_col=0, dst_col=0):
        self._k.quant_into(src, scale, row, transposed, n, src_col, dst_col)

    def rope_fwd(self, qk, factor1, factor2, spec, log_n, ssmax_s):
        return self._rope(qk, factor1, factor2, spec.heads, spec.rotary_dim, spec.paired, spec.key_offset, log_n, ssmax_s)

    def fused_bwd(self, grad_q, grad_k, grad_v, qk, factor1, factor2, spec, log_n, ssmax_s, grad_scale, qk_out, v_out):
        return self._k.norm_rope_backward(grad_q, grad_k, grad_v, qk, factor1, factor2, spec, log_n, ssmax_s,
                                          grad_scale, qk_out, v_out)


# ---------------------------------------------------------------------------------------------------------------
# Paths: named steps over a state dict

@dataclass
class Inputs:
    """One microbatch's inputs and one layer's weights and caches (built by make_inputs)."""
    spec: LayerSpec
    rank: int | None
    x: torch.Tensor                 # [T, dim] bf16 (the normed attention input)
    grads: tuple                    # (grad_q, grad_k, grad_v) in the attention's layouts
    factor1: torch.Tensor
    factor2: torch.Tensor
    log_n: torch.Tensor | None
    ssmax_s: torch.Tensor | None
    qkv_scale: torch.Tensor         # 0-dim fp32, sa_lambdas[0] (0-dim as in the trainer: a [1] tensor would promote
                                    # the bf16 weight gradients to fp32)
    x_scale: torch.Tensor           # [1] fp32, the static attention input scale
    grad_scale: torch.Tensor        # [1] fp32, the static attention gradient scale
    weights: dict                   # orig: qk_w, v_w; shared: w1, w2 (bf16 parameters)
    caches: dict = field(default_factory=dict)   # fp8 row/col/scale per weight, or the bf16 pre-scaled W1
    z_scale: torch.Tensor | None = None


def orig_steps(inp: Inputs, K):
    """#466's PackedFP8QKVFunction, step by step (same kernels, same order, same rounding)."""
    sp = inp.spec
    qkf = sp.qk_rows
    c = inp.caches

    def x_quant(st):
        st["x_f8"], st["x_f8_t"] = K.x_quant(inp.x, inp.x_scale)

    def gemm_fwd(st):
        st["w_scale"] = c["w_scale"] * inp.qkv_scale
        if sp.paired:
            st["qk"] = K.gemm_f8(st["x_f8"], c["w_f8"][:qkf].T, inp.x_scale, st["w_scale"], True)
            st["v"] = K.gemm_f8(st["x_f8"], c["w_f8"][qkf:].T, inp.x_scale, st["w_scale"], True)
        else:
            qkv = K.gemm_f8(st["x_f8"], c["w_f8"].T, inp.x_scale, st["w_scale"], True)
            st["qk"], st["v"] = qkv[:, :qkf], qkv[:, qkf:]

    def rope_fwd(st):
        T = inp.x.shape[0]
        st["qk3"] = st["qk"].view(T, 2 * sp.heads, sp.qk_dim)
        st["q"], st["k"] = K.rope_fwd(st["qk3"], inp.factor1, inp.factor2, sp, inp.log_n, inp.ssmax_s)

    def fused_bwd(st):
        T = inp.x.shape[0]
        g_row = torch.empty(T, qkf + sp.v_rows, dtype=E4M3, device=inp.x.device)
        g_t = torch.empty(qkf + sp.v_rows, T, dtype=E4M3, device=inp.x.device)
        st["g_row"], st["g_t"] = g_row, g_t
        st["dss"] = K.fused_bwd(*inp.grads, st["qk3"], inp.factor1, inp.factor2, sp, inp.log_n, inp.ssmax_s,
                                inp.grad_scale, (g_row, g_t, True), None)

    def gemm_dw(st):
        st["dw"] = K.gemm_f8(st["g_t"], st["x_f8_t"].T, inp.grad_scale, inp.x_scale, False)

    def gemm_dx(st):
        st["dx"] = K.gemm_f8(st["g_row"], c["w_f8_t"].T, inp.grad_scale, st["w_scale"], False)

    def epilogue(st):
        w = inp.weights
        st["d_qkv_scale"] = (st["dw"] * torch.cat((w["qk_w"], w["v_w"]))).sum().to(inp.qkv_scale.dtype)
        d_qk, d_v = st["dw"].split((qkf, sp.v_rows))
        st["d_qk_w"], st["d_v_w"] = d_qk * inp.qkv_scale, d_v * inp.qkv_scale
        # Gradient accumulation across a step's microbatches (fp32), as the trainer's accumulators do.
        inp.caches["acc_qk_w"].add_(st["d_qk_w"])
        inp.caches["acc_v_w"].add_(st["d_v_w"])

    return [("x_quant", x_quant), ("gemm_fwd", gemm_fwd), ("rope_fwd", rope_fwd),
            ("fused_bwd", fused_bwd), ("gemm_dw", gemm_dw), ("gemm_dx", gemm_dx), ("grad_epilogue", epilogue)]


def shared_steps(inp: Inputs, K, config: str, packed_zv: bool = False):
    """The shared projection in one precision configuration. packed_zv (paired layers): V and Z from one GEMM, V then
    copied dense (paired attention reads V dense), instead of two GEMMs as #466 does for its Q/K and V."""
    assert config in CONFIGS
    assert not packed_zv or inp.spec.paired, "packed_zv is the paired layers' alternative"
    sp, r = inp.spec, inp.rank
    hv, qkf = sp.v_rows, sp.qk_rows
    c = inp.caches
    steps = []
    dev = inp.x.device

    if config != "bf16":
        def x_quant(st):
            st["x_f8"], st["x_f8_t"] = K.x_quant(inp.x, inp.x_scale)
        steps.append(("x_quant", x_quant))

    def gemm1(st):
        if config == "bf16":
            w1s = c["w1s"]       # s * W1, made once per step (like the fp8 caches)
            if sp.paired and not packed_zv:
                st["v"], st["z"] = K.gemm_bf16(inp.x, w1s[:hv].T), K.gemm_bf16(inp.x, w1s[hv:].T)
            else:
                vz = K.gemm_bf16(inp.x, w1s.T)
                st["v"], st["z"] = vz[:, :hv], vz[:, hv:]
        else:
            st["w1_scale"] = c["w1_scale"] * inp.qkv_scale
            if sp.paired and not packed_zv:
                st["v"] = K.gemm_f8(st["x_f8"], c["w1_f8"][:hv].T, inp.x_scale, st["w1_scale"], True)
                st["z"] = K.gemm_f8(st["x_f8"], c["w1_f8"][hv:].T, inp.x_scale, st["w1_scale"], True)
            else:
                vz = K.gemm_f8(st["x_f8"], c["w1_f8"].T, inp.x_scale, st["w1_scale"], True)
                st["vz"], st["v"], st["z"] = vz, vz[:, :hv], vz[:, hv:]
        if packed_zv:
            st["v"] = st["v"].contiguous()
    steps.append(("gemm1", gemm1))

    if config == "fp8":
        def z_quant(st):
            T = inp.x.shape[0]
            st["z_f8"] = torch.empty(T, r, dtype=E4M3, device=dev)
            st["z_f8_t"] = torch.empty(r, T, dtype=E4M3, device=dev)
            if "vz" in st:   # Z is the tail of the packed [V|Z] output: the whole buffer, from column H d_v
                K.quant_into(st["vz"], inp.z_scale, st["z_f8"], st["z_f8_t"], n=r, src_col=hv)
            else:
                K.quant_into(st["z"], inp.z_scale, st["z_f8"], st["z_f8_t"])
        steps.append(("z_quant", z_quant))

    def gemm2(st):
        if config == "fp8":
            st["qk"] = K.gemm_f8(st["z_f8"], c["w2_f8"].T, inp.z_scale, c["w2_scale"], True)
        else:
            st["qk"] = K.gemm_bf16(st["z"], inp.weights["w2"].T)
    steps.append(("gemm2", gemm2))

    def rope_fwd(st):
        T = inp.x.shape[0]
        st["qk3"] = st["qk"].view(T, 2 * sp.heads, sp.qk_dim)
        st["q"], st["k"] = K.rope_fwd(st["qk3"], inp.factor1, inp.factor2, sp, inp.log_n, inp.ssmax_s)
    steps.append(("rope_fwd", rope_fwd))

    def split_bwd(st):
        T = inp.x.shape[0]
        qk_fp8 = config == "fp8"
        v_fp8 = config != "bf16"
        g2 = torch.empty(T, qkf, dtype=E4M3 if qk_fp8 else BF16, device=dev)
        g2_t = torch.empty(qkf, T, dtype=E4M3, device=dev) if qk_fp8 else None
        g1 = torch.empty(T, hv + r, dtype=E4M3 if v_fp8 else BF16, device=dev)
        g1_t = torch.empty(hv + r, T, dtype=E4M3, device=dev) if v_fp8 else None
        st.update(g2=g2, g2_t=g2_t, g1=g1, g1_t=g1_t)
        st["dss"] = K.fused_bwd(*inp.grads, st["qk3"], inp.factor1, inp.factor2, sp, inp.log_n, inp.ssmax_s,
                                inp.grad_scale, (g2, g2_t, qk_fp8), (g1, g1_t, v_fp8, 0))
    steps.append(("split_bwd", split_bwd))

    def gemm_dz(st):
        if config == "fp8":
            st["dz"] = K.gemm_f8(st["g2"], c["w2_f8_t"].T, inp.grad_scale, c["w2_scale"], False)
        else:
            st["dz"] = K.gemm_bf16(st["g2"], inp.weights["w2"])
    steps.append(("gemm_dz", gemm_dz))

    def gemm_dw2(st):
        if config == "fp8":
            st["dw2"] = K.gemm_f8(st["g2_t"], st["z_f8_t"].T, inp.grad_scale, inp.z_scale, False)
        else:
            st["dw2"] = K.gemm_bf16(st["g2"].T, st["z"])
    steps.append(("gemm_dw2", gemm_dw2))

    def dz_into_g1(st):
        if config == "bf16":
            st["g1"][:, hv:].copy_(st["dz"])
        else:
            K.quant_into(st["dz"], inp.grad_scale, st["g1"], st["g1_t"], dst_col=hv)
    steps.append(("dz_into_g1", dz_into_g1))

    def gemm_dx(st):
        if config == "bf16":
            st["dx"] = K.gemm_bf16(st["g1"], c["w1s"])
        else:
            st["dx"] = K.gemm_f8(st["g1"], c["w1_f8_t"].T, inp.grad_scale, st["w1_scale"], False)
    steps.append(("gemm_dx", gemm_dx))

    def gemm_dw1(st):
        if config == "bf16":
            st["dw1"] = K.gemm_bf16(st["g1"].T, inp.x)
        else:
            st["dw1"] = K.gemm_f8(st["g1_t"], st["x_f8_t"].T, inp.grad_scale, inp.x_scale, False)
    steps.append(("gemm_dw1", gemm_dw1))

    def epilogue(st):
        w1 = inp.weights["w1"]
        st["d_qkv_scale"] = (st["dw1"] * w1).sum().to(inp.qkv_scale.dtype)
        st["d_w1"] = st["dw1"] * inp.qkv_scale
        st["d_w2"] = st["dw2"]
        inp.caches["acc_w1"].add_(st["d_w1"])
        inp.caches["acc_w2"].add_(st["d_w2"])
    steps.append(("grad_epilogue", epilogue))
    return steps


def split_variant(variant: str):
    """'fp8+packed' -> ('fp8', True)."""
    config, _, option = variant.partition("+")
    assert option in ("", "packed"), variant
    return config, option == "packed"


def steps_for(variant: str, inp: Inputs, K):
    if variant == "orig":
        return orig_steps(inp, K)
    config, packed = split_variant(variant)
    return shared_steps(inp, K, config, packed)


FORWARD_STEPS = {"x_quant", "gemm_fwd", "gemm1", "z_quant", "gemm2", "rope_fwd"}


def run_steps(steps, st=None, only=None):
    st = {} if st is None else st
    for name, fn in steps:
        if only is None or name in only:
            fn(st)
    return st


def outputs(st, spec: LayerSpec):
    """(q, k, v) of a finished forward, v as [T, H, d_v] (what the attention reads)."""
    T = st["qk"].shape[0]
    return st["q"], st["k"], st["v"].reshape(T, spec.heads, spec.v_dim)


def weight_grads(variant, st):
    """The weight-gradient tensors a finished backward produced, by name."""
    if variant == "orig":
        return {"qk_w": st["d_qk_w"], "v_w": st["d_v_w"], "qkv_scale": st["d_qkv_scale"], "ssmax_s": st["dss"]}
    return {"w1": st["d_w1"], "w2": st["d_w2"], "qkv_scale": st["d_qkv_scale"], "ssmax_s": st["dss"]}


# ---------------------------------------------------------------------------------------------------------------
# Inputs and per-step caches

def refresh_caches(variant, inp: Inputs, K=None):
    variant = variant if variant == "orig" else split_variant(variant)[0]
    """What the optimizer step refreshes for this path (timed separately: once per step, not per microbatch):
    fp8 row/col copies and scales of each weight, or for bf16 the weight pre-scaled by s."""
    w = inp.weights
    if variant == "orig":
        inp.caches.update(_fp8_cache("w", torch.cat((w["qk_w"], w["v_w"]))))
    elif variant == "bf16":
        inp.caches["w1s"] = (w["w1"].float() * inp.qkv_scale).to(BF16)
    else:
        inp.caches.update(_fp8_cache("w1", w["w1"]))
        inp.caches.update(_fp8_cache("w2", w["w2"]))
    return inp.caches


def _fp8_cache(name, w):
    """Exact per-tensor scale (amax / 448), both e4m3 layouts: what PackedQKVFP8Cache holds (torch spelling)."""
    scale = (w.float().abs().amax().clamp_min(1e-12) / FP8_MAX).reshape(1)
    row = torch.clamp(w.float() / scale, -FP8_MAX, FP8_MAX).to(E4M3)
    return {f"{name}_f8": row, f"{name}_f8_t": row.T.contiguous(), f"{name}_scale": scale}


def make_inputs(variant, spec: LayerSpec, tokens, rank=None, device="cpu", seed=0, factors=None, ssmax=True,
                weights=None, grad_magnitude=1e-2, scale=1.0):
    """Random but realistic inputs: RMS-normed x, weights at the model's init scale (0.5 / sqrt(dim)), incoming
    gradients of `grad_magnitude`, SSMax slopes ~0.05 and log N from random documents. `factors` = (factor1, factor2)
    [T, width] (random rotary-like tables if None). `weights` overrides the random weights."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    dim, H = spec.dim, spec.heads

    def randn(*shape, std=1.0):
        return (torch.randn(*shape, generator=g) * std).to(device)

    x = randn(tokens, dim)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(BF16)
    if factors is None:
        width = spec.qk_dim * (2 if spec.paired else 1)
        angle = torch.rand(tokens, width // 2, generator=g).repeat_interleave(2, dim=1) * 2 * math.pi
        sign = torch.tensor([-1.0, 1.0]).repeat(width // 2)
        factors = (torch.cos(angle).to(BF16).to(device), (torch.sin(angle) * sign).to(BF16).to(device))
    std = 0.5 * dim ** -0.5
    if weights is None:
        if variant == "orig":
            weights = {"qk_w": randn(spec.qk_rows, dim, std=std).to(BF16), "v_w": randn(spec.v_rows, dim, std=std).to(BF16)}
        else:
            weights = {"w1": randn(spec.v_rows + rank, dim, std=std).to(BF16),
                       "w2": randn(spec.qk_rows, rank, std=rank ** -0.5).to(BF16)}
    T2 = 2 * tokens if spec.paired else tokens
    Hq = H // 2 if spec.paired else H
    grads = (randn(T2, Hq, spec.qk_dim, std=grad_magnitude).to(BF16), randn(T2, Hq, spec.qk_dim, std=grad_magnitude).to(BF16),
             randn(tokens, H, spec.v_dim, std=grad_magnitude).to(BF16))
    log_n = ssmax_s = None
    if ssmax:
        pos = torch.arange(tokens) % 997 + 1
        log_n = (torch.log(pos.float()) - 5.5).to(device)
        ssmax_s = randn(H, std=0.05).float()
    inp = Inputs(spec, rank, x, grads, factors[0], factors[1], log_n, ssmax_s,
                 qkv_scale=torch.tensor(scale, device=device), x_scale=torch.tensor([8.0 / FP8_MAX], device=device),
                 grad_scale=torch.tensor([1.0 / FP8_MAX], device=device), weights=weights)
    refresh_caches(variant, inp)
    for name, w in weights.items():
        inp.caches["acc_" + name] = torch.zeros(w.shape, dtype=torch.float32, device=device)
    if variant != "orig" and split_variant(variant)[0] == "fp8":
        z = (x.float() @ weights["w1"][spec.v_rows:].float().T) * scale
        inp.z_scale = (z.abs().amax().clamp_min(1e-12) / FP8_MAX).reshape(1).to(device)
    return inp


# ---------------------------------------------------------------------------------------------------------------
# Cost model: bytes each step reads and writes, and its multiply-adds (for the bound classification)

def step_model(variant, spec: LayerSpec, tokens, rank=None):
    """{step: (bytes moved, FLOPs)} per microbatch, first-order: every operand read once, every result written once."""
    T, dim, qkf, hv = tokens, spec.dim, spec.qk_rows, spec.v_rows
    f8, bf = 1, 2
    out = {}
    packed = False
    if variant != "orig":
        variant, packed = split_variant(variant)
    fp8 = variant in ("orig", "fp8", "hybrid")
    if fp8:
        out["x_quant"] = (T * dim * bf + 2 * T * dim * f8, 0)
    rope = (T * qkf * bf * 2 + T * spec.qk_dim * 2 * bf * (2 if spec.paired else 1), 0)
    if variant == "orig":
        n = qkf + hv
        out["gemm_fwd"] = ((2 if spec.paired else 1) * T * dim * f8 + n * dim * f8 + T * n * bf, 2 * T * dim * n)
        out["rope_fwd"] = rope
        out["fused_bwd"] = (T * (2 * qkf + hv) * bf + T * qkf * bf + 2 * T * n * f8, 0)
        out["gemm_dw"] = (n * T * f8 + T * dim * f8 + n * dim * bf, 2 * T * dim * n)
        out["gemm_dx"] = (T * n * f8 + n * dim * f8 + T * dim * bf, 2 * T * dim * n)
        out["grad_epilogue"] = (4 * n * dim * bf + n * dim * (bf + 8), 3 * n * dim)   # + fp32 accumulation
        return out
    r = rank
    n1 = hv + r
    w1b = f8 if variant != "bf16" else bf
    xb = f8 if variant != "bf16" else bf
    gemms = 1 if (packed or not spec.paired) else 2   # a paired layer's two GEMMs read x twice
    out["gemm1"] = (gemms * T * dim * xb + n1 * dim * w1b + T * n1 * bf + (2 * T * hv * bf if packed else 0),
                    2 * T * dim * n1)
    if variant == "fp8":
        out["z_quant"] = (T * r * bf + 2 * T * r * f8, 0)
    zb = f8 if variant == "fp8" else bf
    out["gemm2"] = (T * r * zb + qkf * r * zb + T * qkf * bf, 2 * T * r * qkf)
    out["rope_fwd"] = rope
    g2b = f8 if variant == "fp8" else bf
    g1b = f8 if variant != "bf16" else bf
    layouts2 = 2 if variant == "fp8" else 1
    layouts1 = 2 if variant != "bf16" else 1
    out["split_bwd"] = (T * (2 * qkf + hv) * bf + T * qkf * bf + layouts2 * T * qkf * g2b + layouts1 * T * hv * g1b, 0)
    out["gemm_dz"] = (T * qkf * g2b + qkf * r * zb + T * r * bf, 2 * T * qkf * r)
    out["gemm_dw2"] = (qkf * T * g2b + T * r * zb + qkf * r * bf, 2 * T * qkf * r)
    out["dz_into_g1"] = (T * r * bf + layouts1 * T * r * g1b, 0)
    out["gemm_dx"] = (T * n1 * g1b + n1 * dim * w1b + T * dim * bf, 2 * T * dim * n1)
    out["gemm_dw1"] = (n1 * T * g1b + T * dim * xb + n1 * dim * bf, 2 * T * dim * n1)
    nw = n1 * dim + qkf * r
    out["grad_epilogue"] = (4 * n1 * dim * bf + nw * (bf + 8), 2 * n1 * dim + nw)   # + fp32 accumulation
    return out


def projection_macs(variant, spec: LayerSpec, rank=None):
    """Forward multiply-adds per token of the whole Q/K/V projection (precision and packing do not change it)."""
    if variant == "orig":
        return (spec.qk_rows + spec.v_rows) * spec.dim
    return (spec.v_rows + rank) * spec.dim + spec.qk_rows * rank
