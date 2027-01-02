"""RTX_QKV_IMPL: which implementation runs the attention Q/K/V projection in training (analysis/fp8-overhead-466,
docs/fp8-overhead-466.md). The architecture is #466's dense Q, K and V in every case; only the execution changes.

  orig    (default) #466 unchanged: PackedFP8QKVFunction, every GEMM through selected_lt.selected_mm (a custom op that
          re-plans cuBLASLt on each call for the shapes its H100 table tunes, else calls torch._scaled_mm).
  direct  the same function line for line (e4m3 operands, scales, layouts, use_fast_accum, the fused backward kernel),
          every GEMM a direct torch._scaled_mm: no custom op, no cuBLASLt planning.
  cached  the same function; a GEMM whose shape selected_lt tunes runs selected_lt's chosen cuBLASLt algorithm from a
          plan built once per shape and operand alignment (custom op fp8ovh::cached_lt, qkv_impl_gpu.py), every other
          GEMM a direct torch._scaled_mm.
  bf16    dense bf16: x @ (sa_lambda [Wq; Wk; Wv]).T with torch.mm (the weight scaled in bf16, as the validation forward
          does), the same QK-norm / rotary / SSMax forward kernel, and a bf16 backward: the same fused backward
          arithmetic writing the bf16 gradient instead of its e4m3 copies (qkv_impl_gpu.py), then torch.mm for dW and
          dX. No x quantize and no attention fp8 weight cache (model/gpt.py, train_gpt_rtx.py skip both).

orig, direct and cached compute the same bytes (selected_lt only uses an algorithm that matched torch._scaled_mm byte for
byte on this card; tests/check_fp8_overhead.py checks all three). Everything outside the projection (output projection,
attention, MLP, MoE, lm_head, optimizer) is unchanged. The kernels come from a backend: qkv_impl_gpu (imported by
model/attention.py, which installs it as KERNELS) or EmulatedKernels (torch, CPU tests).
"""
import math
import os

import torch

IMPLS = ("orig", "direct", "cached", "bf16")
FP8_IMPLS = ("orig", "direct", "cached")
E4M3 = torch.float8_e4m3fn
BF16 = torch.bfloat16
EPS = 1.1920928955078125e-7   # the QK-norm's eps (F.rms_norm's fp32 eps)


def parse_impl(value):
    value = (value or "orig").strip()
    if value not in IMPLS:
        raise ValueError(f"RTX_QKV_IMPL must be one of {IMPLS}, got {value!r}")
    return value


# Read at trace time by model/attention.py and model/gpt.py (torch.compile guards on it, so a change recompiles).
IMPL = parse_impl(os.environ.get("RTX_QKV_IMPL"))
KERNELS = None   # the kernel backend: qkv_impl_gpu on import (GPU), EmulatedKernels in the CPU tests


def set_impl(name):
    """Switch the implementation in process (the step benchmark); the next compiled forward recompiles once per value."""
    global IMPL
    IMPL = parse_impl(name)


def uses_fp8_input(impl=None):
    """Whether the projection reads the quantized x (and the attention fp8 weight cache)."""
    return (IMPL if impl is None else impl) in FP8_IMPLS


def lt_tuned(a, b, fast, choices, long_cfg, codes):
    """selected_lt.run's own test for its planned cuBLASLt path (shape in its table, a row-major, b column-major), the
    long-shape path excluded (never on the port's QKV shapes). Works on fake and meta tensors (trace time)."""
    shape = (a.size(0), b.size(1), a.size(1), codes[a.dtype], codes[b.dtype], 14, int(fast))
    return shape in choices and shape not in long_cfg and a.is_contiguous() and b.T.is_contiguous()


def project(impl, x, qk_weight, v_weight, qkv_scale, qkv_fp8, factor1, factor2, num_heads, paired, key_offset,
            rotary_dim, log_n=None, ssmax_s=None):
    """(q, k, v) of one attention layer's training projection, as model/attention.py's PackedFP8QKV call: x [1, T, dim]
    (the normed attention input), qk_weight / v_weight the layer's bf16 weights, qkv_scale its sa_lambdas[0], qkv_fp8
    the fp8 tuple gpt.py builds ((weight_f8, weight_f8_t, weight_scale, x_scale, grad_scale, x_f8, x_f8_t); unused by
    bf16). Layouts as PackedFP8QKV's: q, k [T, H, d] ([2T, H/2, d] paired), v [T, H, d_v]."""
    if impl == "bf16":
        return BF16QKVFunction.apply(x, qk_weight, v_weight, qkv_scale, factor1, factor2, num_heads, paired, key_offset,
                                     rotary_dim, log_n, ssmax_s)
    weight_f8, weight_f8_t, weight_scale, x_scale, grad_scale, x_f8, x_f8_t = qkv_fp8
    if impl == "orig":
        return KERNELS.PackedFP8QKV(x, qk_weight, v_weight, weight_f8, weight_f8_t, weight_scale, qkv_scale, x_scale,
                                    grad_scale, factor1, factor2, num_heads, paired, key_offset, rotary_dim, x_f8,
                                    x_f8_t, log_n, ssmax_s)
    assert impl in ("direct", "cached"), impl
    return VariantFP8QKVFunction.apply(x, qk_weight, v_weight, weight_f8, weight_f8_t, weight_scale, qkv_scale,
                                       x_scale, grad_scale, factor1, factor2, num_heads, paired, key_offset,
                                       rotary_dim, x_f8, x_f8_t, log_n, ssmax_s, impl)


class VariantFP8QKVFunction(torch.autograd.Function):
    """perf/kernels/qkv_rope.py PackedFP8QKVFunction, statement for statement, with its GEMM spelling replaced:
    KERNELS.fp8_mm(mm, ...) (direct: torch._scaled_mm; cached: the plan-cached cuBLASLt algorithm where selected_lt
    tunes the shape, else torch._scaled_mm)."""

    @staticmethod
    def forward(ctx, x, qk_weight, v_weight, weight_f8, weight_f8_t, weight_scale, qkv_scale,
                x_scale, grad_scale, factor1, factor2, num_heads, paired, key_offset, rotary_dim, x_f8, x_f8_t,
                log_n=None, ssmax_s=None, mm="direct"):
        assert (log_n is None) == (ssmax_s is None), "log_n and ssmax_s must be passed together"
        K = KERNELS
        qk_dim = qk_weight.shape[0] // (2 * num_heads)
        v_dim = v_weight.shape[0] // num_heads
        qk_features = 2 * num_heads * qk_dim
        scaled_weight_scale = weight_scale * qkv_scale
        if paired:
            qk_flat = K.fp8_mm(mm, x_f8, weight_f8[:qk_features].T, x_scale, scaled_weight_scale, True)
            v_flat = K.fp8_mm(mm, x_f8, weight_f8[qk_features:].T, x_scale, scaled_weight_scale, True)
        else:
            qkv = K.fp8_mm(mm, x_f8, weight_f8.T, x_scale, scaled_weight_scale, True)
            qk_flat, v_flat = qkv[:, :qk_features], qkv[:, qk_features:]
        qk = qk_flat.view(-1, 2 * num_heads, qk_dim)
        v = v_flat.view(-1, num_heads, v_dim)
        q, k = K.norm_rope_forward(qk, factor1, factor2, num_heads, rotary_dim, paired, key_offset, log_n, ssmax_s)
        ctx.save_for_backward(qk_weight, v_weight, x_f8_t, weight_f8_t, scaled_weight_scale,
                              qkv_scale, x_scale, grad_scale, qk, factor1, factor2, log_n, ssmax_s)
        ctx.input_shape = x.shape
        ctx.num_heads, ctx.v_dim = num_heads, v_dim
        ctx.paired, ctx.key_offset, ctx.rotary_dim, ctx.mm = paired, key_offset, rotary_dim, mm
        return q, k, v

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_v):
        (qk_weight, v_weight, x_f8_t, weight_f8_t, scaled_weight_scale, qkv_scale,
         x_scale, grad_scale, qk, factor1, factor2, log_n, ssmax_s) = ctx.saved_tensors
        K, mm = KERNELS, ctx.mm
        num_heads, v_dim = ctx.num_heads, ctx.v_dim
        tokens, heads2, qk_dim = qk.shape
        grad_f8, grad_f8_t, grad_ssmax_s = K.fused_backward_fp8(
            grad_q, grad_k, grad_v, qk, factor1, factor2, grad_scale, num_heads, v_dim, ctx.paired, ctx.key_offset,
            ctx.rotary_dim, log_n, ssmax_s)
        grad_weight = K.fp8_mm(mm, grad_f8_t, x_f8_t.T, grad_scale, x_scale, False)
        grad_input = K.fp8_mm(mm, grad_f8, weight_f8_t.T, grad_scale, scaled_weight_scale, False)
        grad_qkv_scale = (grad_weight * torch.cat((qk_weight, v_weight))).sum().to(qkv_scale.dtype)
        grad_qk_weight, grad_v_weight = grad_weight.split((2 * num_heads * qk_dim, num_heads * v_dim))
        return (grad_input.view(ctx.input_shape), grad_qk_weight * qkv_scale, grad_v_weight * qkv_scale,
                None, None, None, grad_qkv_scale, None, None, None, None, None, None, None, None, None, None,
                None, grad_ssmax_s, None)


class BF16QKVFunction(torch.autograd.Function):
    """Dense bf16 Q/K/V: q, k, v = norm + rotary + optional SSMax of x @ (qkv_scale [Wq; Wk; Wv]).T.

    Forward as the validation path (model/attention.py): the weight scaled in bf16, one bf16 GEMM (two on paired layers,
    as PackedFP8QKV, so V is dense at birth), the forward norm/rotary kernel. Backward: the fused norm/rotary/SSMax
    backward in bf16 (PackedFP8QKV's kernel arithmetic, the bf16 value it would have quantized), dW = dQKV.T x and
    dX = dQKV (qkv_scale W) in bf16, and the scale and weight gradients by PackedFP8QKV's own formulas."""

    @staticmethod
    def forward(ctx, x, qk_weight, v_weight, qkv_scale, factor1, factor2, num_heads, paired, key_offset, rotary_dim,
                log_n=None, ssmax_s=None):
        assert (log_n is None) == (ssmax_s is None), "log_n and ssmax_s must be passed together"
        K = KERNELS
        qk_dim = qk_weight.shape[0] // (2 * num_heads)
        v_dim = v_weight.shape[0] // num_heads
        qk_features = 2 * num_heads * qk_dim
        x2 = x.reshape(-1, x.shape[-1])
        weight = torch.cat((qk_weight, v_weight))
        scaled_weight = qkv_scale * weight                      # bf16 (the 0-dim fp32 scale does not promote)
        if paired:
            qk_flat = torch.mm(x2, scaled_weight[:qk_features].T)
            v_flat = torch.mm(x2, scaled_weight[qk_features:].T)
        else:
            qkv = torch.mm(x2, scaled_weight.T)
            qk_flat, v_flat = qkv[:, :qk_features], qkv[:, qk_features:]
        qk = qk_flat.view(-1, 2 * num_heads, qk_dim)
        v = v_flat.view(-1, num_heads, v_dim)
        q, k = K.norm_rope_forward(qk, factor1, factor2, num_heads, rotary_dim, paired, key_offset, log_n, ssmax_s)
        ctx.save_for_backward(x2, weight, scaled_weight, qkv_scale, qk, factor1, factor2, log_n, ssmax_s)
        ctx.input_shape = x.shape
        ctx.num_heads, ctx.v_dim = num_heads, v_dim
        ctx.paired, ctx.key_offset, ctx.rotary_dim = paired, key_offset, rotary_dim
        return q, k, v

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_v):
        x2, weight, scaled_weight, qkv_scale, qk, factor1, factor2, log_n, ssmax_s = ctx.saved_tensors
        num_heads, v_dim = ctx.num_heads, ctx.v_dim
        qk_dim = qk.shape[2]
        grad_qkv, grad_ssmax_s = KERNELS.fused_backward_bf16(
            grad_q, grad_k, grad_v, qk, factor1, factor2, num_heads, v_dim, ctx.paired, ctx.key_offset,
            ctx.rotary_dim, log_n, ssmax_s)
        grad_weight = torch.mm(grad_qkv.T, x2)
        grad_input = torch.mm(grad_qkv, scaled_weight)
        grad_qkv_scale = (grad_weight * weight).sum().to(qkv_scale.dtype)
        grad_qk_weight, grad_v_weight = grad_weight.split((2 * num_heads * qk_dim, num_heads * v_dim))
        return (grad_input.view(ctx.input_shape), grad_qk_weight * qkv_scale, grad_v_weight * qkv_scale,
                grad_qkv_scale, None, None, None, None, None, None, None, grad_ssmax_s)


# ---------------------------------------------------------------------------------------------------------------
# fp64 / torch references (any device and dtype). Layouts as the kernels'.

def flip_pairs(t):
    return t.reshape(*t.shape[:-1], t.shape[-1] // 2, 2).flip(-1).reshape(t.shape)


def reference_norm_rope(qk, factor1, factor2, heads, rotary_dim, paired, key_offset, log_n=None, ssmax_s=None):
    """The forward of qkv_rope._qk_norm_rope_forward_kernel: qk [T, 2H, d] raw -> (q, k) in the kernel's layout."""
    T, heads2, d = qk.shape
    x = qk
    n = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    logical = torch.arange(heads2, device=qk.device) % heads
    if paired:
        idx = ((logical % 2) * d)[:, None] + torch.arange(d, device=qk.device)[None, :]     # [2H, d]
        f1, f2 = factor1[:, idx].to(x.dtype), factor2[:, idx].to(x.dtype)                   # [T, 2H, d]
    else:
        f1, f2 = factor1[:, None, :d].to(x.dtype), factor2[:, None, :d].to(x.dtype)
    y = f1 * n + f2 * flip_pairs(n)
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


def reference_projection(x, qk_weight, v_weight, qkv_scale, factor1, factor2, heads, paired, key_offset, rotary_dim,
                         log_n=None, ssmax_s=None):
    """#466's projection in plain torch: (q, k, v) from x [..., dim]."""
    x2 = x.reshape(-1, x.shape[-1])
    T, qk_dim, v_dim = x2.shape[0], qk_weight.shape[0] // (2 * heads), v_weight.shape[0] // heads
    qk = (x2 @ qk_weight.T) * qkv_scale
    v = (x2 @ v_weight.T) * qkv_scale
    q, k = reference_norm_rope(qk.view(T, 2 * heads, qk_dim), factor1, factor2, heads, rotary_dim, paired, key_offset,
                               log_n, ssmax_s)
    return q, k, v.view(T, heads, v_dim)


def reference_grads(inp):
    """fp64 autograd of reference_projection on a layer's inputs (see make_inputs): ((q, k, v), {name: gradient})."""
    leaf = {n: inp[n].detach().double().requires_grad_(True) for n in ("x", "qk_weight", "v_weight", "qkv_scale")}
    ss = None if inp["ssmax_s"] is None else inp["ssmax_s"].detach().double().requires_grad_(True)
    log_n = None if inp["log_n"] is None else inp["log_n"].double()
    q, k, v = reference_projection(leaf["x"], leaf["qk_weight"], leaf["v_weight"], leaf["qkv_scale"],
                                   inp["factor1"].double(), inp["factor2"].double(), inp["heads"], inp["paired"],
                                   inp["key_offset"], inp["rotary_dim"], log_n, ss)
    torch.autograd.backward((q, k, v), tuple(g.double() for g in inp["grads"]))
    grads = {n: t.grad for n, t in leaf.items()}
    grads["ssmax_s"] = None if ss is None else ss.grad
    return (q.detach(), k.detach(), v.detach()), grads


def ssmax_grad_reference(qk, grad_q, factor1, factor2, heads, rotary_dim, paired, key_offset, log_n, ssmax_s):
    """fp64 gradient of the SSMax slopes s_h at the fused backward's inputs (qk [T, 2H, d] raw, grad_q in the kernel
    layout), and per head the sum of the absolute values of its terms: grad_h = sum_t log_n[t] [1 + s_h log_n[t] > 0.25]
    sum_d g[t,h,d] y[t,h,d] (y the unscaled rotated query). The second is the scale of the rounding error of any fp32
    evaluation of that double sum. Copied from analysis/shared-qk-466 (portable/shared_qk.py, 6aa4ecc)."""
    T, d = qk.shape[0], qk.shape[-1]
    y, _ = reference_norm_rope(qk.detach().double(), factor1.double(), factor2.double(), heads, rotary_dim, paired,
                               key_offset)
    g = grad_q.detach().double()
    if paired:   # the kernel layout [2T, H/2, d] back to [T, H, d]
        y, g = (t.reshape(T, 2, heads // 2, d).reshape(T, heads, d) for t in (y, g))
    ln, s = log_n.double(), ssmax_s.detach().double()
    weight = ln[:, None] * ((1 + s[None, :] * ln[:, None]) > 0.25)
    grad = ((g * y).sum(-1) * weight).sum(0)
    magnitude = ((g * y).abs().sum(-1) * weight.abs()).sum(0)
    return grad, magnitude


U32 = 2.0 ** -24   # fp32 unit roundoff


def ssmax_grad_verdict(new, orig, exact, magnitude, tokens, qk_dim):
    """Accept a kernel's SSMax slope gradient `new` against #466's kernel's `orig` (both fp32, per head, same inputs) and
    the fp64 `exact` (ssmax_grad_reference, with its per-head term magnitude). Bit equality passes. Otherwise two
    independent conditions, per head and relative to sum|terms| (the forward-error scale of a computed sum):
    - order: |new - orig| <= 2 (ceil(log2 T) + ceil(log2 d) + 2) u: two fp32 evaluations of the same double sum that
      differ only in summation order (a recompiled kernel may lay its reductions out differently);
    - accuracy: |new - exact| <= (ceil(log2 T) + ceil(log2 d) + 16) u: the summation chain plus up to 16 roundings per
      term (rstd, normalize, the rotary products and sum, the dot product's multiply, the log N weight; the inputs are
      bf16 in both, so the reference sees the same values).
    The bounds are analysis/shared-qk-466's (portable/shared_qk.ssmax_grad_verdict, 6aa4ecc), unchanged. orig's own
    error against fp64 is reported. Returns (ok, stats)."""
    new, orig, exact, magnitude = new.double(), orig.double(), exact.double(), magnitude.double()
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


GRAD_NAMES = ("x", "qk_weight", "v_weight", "qkv_scale", "ssmax_s")


def run_projection(impl, inp, compiled_fn=None):
    """One forward and backward of `impl` on make_inputs' dict: ((q, k, v), {name: gradient}) (torch.autograd.grad, so
    nothing accumulates across calls). compiled_fn: a torch.compile of forward_fn to use instead of the eager one."""
    fn = compiled_fn or forward_fn
    leaves = [inp[n] for n in GRAD_NAMES if inp[n] is not None]
    outs = fn(impl, inp)
    grads = torch.autograd.grad(outs, leaves, inp["grads"])
    named = dict(zip([n for n in GRAD_NAMES if inp[n] is not None], grads))
    named.setdefault("ssmax_s", None)
    return outs, named


def forward_fn(impl, inp):
    """The projection as the trained model runs it (gpt.py quantizes x for the fp8 paths, then attention.py projects)."""
    x = inp["x"]
    qkv_fp8 = None
    if uses_fp8_input(impl):
        x_f8, x_f8_t = KERNELS.x_quant(x.detach().view(-1, x.size(-1)), inp["x_scale"])
        qkv_fp8 = (inp["weight_f8"], inp["weight_f8_t"], inp["weight_scale"], inp["x_scale"], inp["grad_scale"],
                   x_f8, x_f8_t)
    return project(impl, x, inp["qk_weight"], inp["v_weight"], inp["qkv_scale"], qkv_fp8, inp["factor1"],
                   inp["factor2"], inp["heads"], inp["paired"], inp["key_offset"], inp["rotary_dim"], inp["log_n"],
                   inp["ssmax_s"])


def rel(a, b):
    a, b = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def accuracy(inp, outs, grads):
    """Relative L2 error of one run against reference_grads; the scale gradient against its terms' magnitude
    (sum |dL/dW * W| / |s|: one sum of weight-sized products that largely cancel)."""
    (rq, rk, rv), rg = reference_grads(inp)
    q, k, v = outs
    errs = {"q": rel(q, rq), "k": rel(k, rk), "v": rel(v, rv), "dx": rel(grads["x"], rg["x"]),
            "d_qk_weight": rel(grads["qk_weight"], rg["qk_weight"]), "d_v_weight": rel(grads["v_weight"], rg["v_weight"])}
    if grads.get("ssmax_s") is not None:
        errs["d_ssmax_s"] = rel(grads["ssmax_s"], rg["ssmax_s"])
    terms = sum(float((rg[n] * inp[n].detach().double()).abs().sum()) for n in ("qk_weight", "v_weight"))
    terms /= abs(float(inp["qkv_scale"].detach()))
    errs["d_qkv_scale"] = abs(float(grads["qkv_scale"]) - float(rg["qkv_scale"])) / max(terms, 1e-30)
    return errs


# ---------------------------------------------------------------------------------------------------------------
# CPU backend: torch stand-ins with the kernels' rounding points (the unit tests)

FP8_MAX = 448.0


def _norm_rope_backward_torch(qk, grad_q, grad_k, factor1, factor2, heads, paired, key_offset, rotary_dim, log_n,
                              ssmax_s):
    """fp32 autograd through reference_norm_rope at the bf16 qk (what the fused kernels compute in fp32)."""
    with torch.enable_grad():   # called from a custom Function's backward, where grad mode is off
        x = qk.detach().float().clone().requires_grad_(True)
        s = None if ssmax_s is None else ssmax_s.detach().float().clone().requires_grad_(True)
        q, k = reference_norm_rope(x, factor1.float(), factor2.float(), heads, rotary_dim, paired, key_offset,
                                   None if log_n is None else log_n.float(), s)
        torch.autograd.backward((q, k), (grad_q.float(), grad_k.float()))
    return x.grad, (None if s is None else s.grad)


class EmulatedKernels:
    """What qkv_impl_gpu provides, in torch (CPU): fp8 casts and bf16 outputs where the kernels round. `calls` records
    which GEMM path fp8_mm took (the wiring tests)."""
    calls = []
    choices, long_cfg = {}, {}
    codes = {E4M3: 28, torch.float8_e5m2: 29, BF16: 14, torch.float32: 0}

    @staticmethod
    def x_quant(x2, scale):
        row = torch.clamp(x2.float() / scale, -FP8_MAX, FP8_MAX).to(E4M3)
        return row, row.T.contiguous()

    @classmethod
    def fp8_mm(cls, mm, a, b, scale_a, scale_b, fast):
        path = "cached_lt" if mm == "cached" and lt_tuned(a, b, fast, cls.choices, cls.long_cfg, cls.codes) else "scaled_mm"
        cls.calls.append((mm, path, tuple(a.shape), tuple(b.shape), fast))
        return ((a.float() * scale_a) @ (b.float() * scale_b)).to(BF16)

    @staticmethod
    def norm_rope_forward(qk, factor1, factor2, heads, rotary_dim, paired, key_offset, log_n, ssmax_s):
        q, k = reference_norm_rope(qk.float(), factor1.float(), factor2.float(), heads, rotary_dim, paired, key_offset,
                                   None if log_n is None else log_n.float(), None if ssmax_s is None else ssmax_s.float())
        return q.to(qk.dtype), k.to(qk.dtype)

    @staticmethod
    def fused_backward_bf16(grad_q, grad_k, grad_v, qk, factor1, factor2, heads, v_dim, paired, key_offset, rotary_dim,
                            log_n, ssmax_s):
        T = qk.shape[0]
        dqk, dss = _norm_rope_backward_torch(qk, grad_q, grad_k, factor1, factor2, heads, paired, key_offset,
                                             rotary_dim, log_n, ssmax_s)
        grad = torch.cat((dqk.to(BF16).reshape(T, -1), grad_v.reshape(T, -1).to(BF16)), dim=1)
        return grad, (None if dss is None else dss.to(ssmax_s.dtype))

    @classmethod
    def fused_backward_fp8(cls, grad_q, grad_k, grad_v, qk, factor1, factor2, grad_scale, heads, v_dim, paired,
                           key_offset, rotary_dim, log_n, ssmax_s):
        grad, dss = cls.fused_backward_bf16(grad_q, grad_k, grad_v, qk, factor1, factor2, heads, v_dim, paired,
                                            key_offset, rotary_dim, log_n, ssmax_s)
        row = (grad.float() / grad_scale).to(E4M3)
        return row, row.T.contiguous(), dss


def make_inputs(heads, qk_dim, v_dim, dim, tokens, paired, key_offset, rotary_dim=64, device="cpu", seed=0,
                grad_magnitude=1e-2, scale=0.75, weights=None, factors=None, log_n=None, ssmax_s=None):
    """A layer's projection inputs: RMS-normed x [1, T, dim] bf16, weights at the init scale (0.5 / sqrt(dim)) or the
    given ones, fp8 weight caches with exact per-tensor scales (what PackedQKVFP8Cache holds), the trainer's static x /
    grad scales (model/gpt.py FP8_ATTN_X_SCALE / FP8_ATTN_GRAD_SCALE, passed by the caller through `inp` if they differ),
    random rotary-like tables, SSMax slopes ~0.05 and log N over ~1000-token documents, incoming gradients of
    `grad_magnitude`. Leaves x, weights, qkv_scale (0-dim fp32, as sa_lambdas[0]) and ssmax_s require grad."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def randn(*shape, std=1.0):
        return torch.randn(*shape, generator=g) * std

    x = randn(1, tokens, dim)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(BF16)
    std = 0.5 * dim ** -0.5
    if weights is None:
        weights = (randn(2 * heads * qk_dim, dim, std=std).to(BF16), randn(heads * v_dim, dim, std=std).to(BF16))
    if factors is None:
        width = qk_dim * (2 if paired else 1)
        angle = torch.rand(tokens, width // 2, generator=g).repeat_interleave(2, dim=1) * 6.283185307179586
        sign = torch.tensor([-1.0, 1.0]).repeat(width // 2)
        factors = (torch.cos(angle).to(BF16), (torch.sin(angle) * sign).to(BF16))
    if log_n is None:
        log_n = torch.log((torch.arange(tokens) % 997 + 1).float()) - 5.5
    if ssmax_s is None:
        ssmax_s = randn(heads, std=0.05).float()
    T2, Hq = (2 * tokens, heads // 2) if paired else (tokens, heads)
    grads = tuple(t.to(BF16).to(device) for t in (randn(T2, Hq, qk_dim, std=grad_magnitude),
                                                  randn(T2, Hq, qk_dim, std=grad_magnitude),
                                                  randn(tokens, heads, v_dim, std=grad_magnitude)))
    qk_w, v_w = (w.detach().to(device=device, dtype=BF16) for w in weights)
    w = torch.cat((qk_w, v_w)).float()
    w_scale = (w.abs().amax().clamp_min(1e-12) / FP8_MAX).reshape(1)
    row = torch.clamp(w / w_scale, -FP8_MAX, FP8_MAX).to(E4M3)
    inp = dict(heads=heads, paired=paired, key_offset=key_offset, rotary_dim=rotary_dim, tokens=tokens,
               x=x.to(device).requires_grad_(True),
               qk_weight=qk_w.clone().requires_grad_(True), v_weight=v_w.clone().requires_grad_(True),
               qkv_scale=torch.tensor(float(scale), device=device).requires_grad_(True),
               ssmax_s=ssmax_s.detach().to(device).float().clone().requires_grad_(True),
               log_n=log_n.to(device).float(), factor1=factors[0].to(device), factor2=factors[1].to(device),
               weight_f8=row.to(device), weight_f8_t=row.T.contiguous().to(device), weight_scale=w_scale.to(device),
               x_scale=torch.tensor([8.0 / FP8_MAX], device=device), grad_scale=torch.tensor([1.0 / FP8_MAX], device=device),
               grads=grads)
    return inp
