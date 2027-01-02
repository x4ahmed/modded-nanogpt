"""GPU backend of portable/qkv_impl.py (RTX_QKV_IMPL): kernels, the GEMM spellings and the plan-cached cuBLASLt op.
Importing it installs it as qkv_impl.KERNELS (model/attention.py imports it).

- fused_backward_fp8: PackedFP8QKVFunction.backward's kernel launch, unchanged (perf/kernels/qkv_rope.py).
- fused_backward_bf16: the same kernels' arithmetic (narrow and wide heads, copied expression for expression) storing
  the bf16 gradient the original would quantize, into one row-major [T, QK | V] buffer; no transposed copy (torch.mm
  reads either layout). tests/check_fp8_overhead.py checks that quantizing it reproduces the original's e4m3 bytes.
- fp8_mm(mm, ...): direct = torch._scaled_mm; cached = fp8ovh::cached_lt where selected_lt would plan the shape, else
  torch._scaled_mm.
- fp8ovh::cached_lt: selected_lt.run's planned path with the plan kept. The first call per (shape, operand alignment)
  builds the cuBLASLt descriptors and queries the heuristic once, takes selected_lt's own choice (choices[shape]) and
  checks its output against torch._scaled_mm byte for byte (never while a CUDA graph is being captured, as
  selected_lt); later calls set the two scale pointers and launch. A missing or mismatching choice falls back to
  torch._scaled_mm for that key, as selected_lt does.
- fp8ovh::scaled_mm_passthrough: torch._scaled_mm behind a custom op and nothing else (the isolated dispatch cost).
"""
import ctypes as C
import sys

import torch
import triton
import triton.language as tl

from track_1_short.perf.kernels import selected_lt
from track_1_short.perf.kernels.mlp import quantize_dual_layout_fused
from track_1_short.perf.kernels.qkv_rope import (
    PackedFP8QKV,
    _check_bwd_factors,
    _flip_adjacent_pairs,
    _qkv_norm_rope_pack_fp8_backward_kernel,
    _qkv_norm_rope_pack_fp8_backward_wide_kernel,
    qk_norm_rope_forward,
)
from track_1_short.portable import qkv_impl

E4M3 = torch.float8_e4m3fn
BF16 = torch.bfloat16
TYPES = selected_lt.types
CODES = selected_lt.codes

__all__ = ["PackedFP8QKV"]


def x_quant(x2, scale):
    """gpt.py's activation quantize (row-major and transposed e4m3)."""
    return quantize_dual_layout_fused(x2, scale, fmt=E4M3)


def norm_rope_forward(qk, factor1, factor2, num_heads, rotary_dim, paired, key_offset, log_n, ssmax_s):
    return qk_norm_rope_forward(qk, factor1, factor2, num_heads, rotary_dim, paired, key_offset, log_n, ssmax_s)


def _ssmax_buffer(use_ssmax, num_heads, num_blocks, device):
    return (torch.empty((num_heads, num_blocks), device=device, dtype=torch.float32) if use_ssmax
            else torch.empty((1,), device=device, dtype=torch.float32))


def _common(grad_q, grad_k, grad_v, qk, factor1, num_heads, v_dim, paired, key_offset, rotary_dim, use_ssmax, block_t,
            num_blocks):
    tokens, heads2, qk_dim = qk.shape
    return dict(tokens=tokens, num_blocks=num_blocks, num_heads=num_heads, qk_dim=qk_dim, rotary_dim=rotary_dim,
                v_dim=v_dim, stride_qkt=qk.stride(0), stride_qkh=qk.stride(1), factor_stride_t=factor1.stride(0),
                stride_grad_q_t=grad_q.stride(0), stride_grad_q_h=grad_q.stride(1),
                stride_grad_k_t=grad_k.stride(0), stride_grad_k_h=grad_k.stride(1),
                stride_grad_v_t=grad_v.stride(0), stride_grad_v_h=grad_v.stride(1),
                PAIRED=paired, KEY_OFFSET=key_offset, USE_SSMAX=use_ssmax, BLOCK_T=block_t,
                BLOCK_QK=triton.next_power_of_2(qk_dim), BLOCK_V=triton.next_power_of_2(v_dim), num_warps=4)


def fused_backward_fp8(grad_q, grad_k, grad_v, qk, factor1, factor2, grad_scale, num_heads, v_dim, paired, key_offset,
                       rotary_dim, log_n, ssmax_s):
    """PackedFP8QKVFunction.backward up to its GEMMs: (grad_f8 [T, qkv], grad_f8_t [qkv, T], grad(ssmax_s) or None)."""
    grad_v = grad_v.reshape(-1, num_heads, v_dim)
    tokens, heads2, qk_dim = qk.shape
    qkv_dim = 2 * num_heads * qk_dim + num_heads * v_dim
    assert heads2 == 2 * num_heads and grad_v.shape == (tokens, num_heads, v_dim)
    assert not (paired and key_offset)
    grad_f8 = torch.empty((tokens, qkv_dim), device=qk.device, dtype=E4M3)
    grad_f8_t = torch.empty((qkv_dim, tokens), device=qk.device, dtype=E4M3)
    block_t = 32
    use_ssmax = log_n is not None and ssmax_s is not None
    num_blocks = triton.cdiv(tokens, block_t)
    gss = _ssmax_buffer(use_ssmax, num_heads, num_blocks, qk.device)
    _check_bwd_factors(factor1, factor2)
    kernel = _qkv_norm_rope_pack_fp8_backward_wide_kernel if qk_dim > 64 else _qkv_norm_rope_pack_fp8_backward_kernel
    kernel[(num_heads, num_blocks)](
        grad_q, grad_k, grad_v, qk, factor1, factor2, grad_f8, grad_f8_t, grad_scale,
        log_n if use_ssmax else qk, ssmax_s if use_ssmax else qk, gss, qkv_dim=qkv_dim,
        **_common(grad_q, grad_k, grad_v, qk, factor1, num_heads, v_dim, paired, key_offset, rotary_dim, use_ssmax,
                  block_t, num_blocks))
    return grad_f8, grad_f8_t, (gss.sum(dim=1).to(ssmax_s.dtype) if use_ssmax else None)


def fused_backward_bf16(grad_q, grad_k, grad_v, qk, factor1, factor2, num_heads, v_dim, paired, key_offset, rotary_dim,
                        log_n, ssmax_s):
    """(grad [T, QK | V] bf16 row-major, grad(ssmax_s) or None): the fused backward without the e4m3 cast."""
    grad_v = grad_v.reshape(-1, num_heads, v_dim)
    tokens, heads2, qk_dim = qk.shape
    qkv_dim = 2 * num_heads * qk_dim + num_heads * v_dim
    assert heads2 == 2 * num_heads and grad_v.shape == (tokens, num_heads, v_dim)
    assert not (paired and key_offset)
    grad = torch.empty((tokens, qkv_dim), device=qk.device, dtype=BF16)
    block_t = 32
    use_ssmax = log_n is not None and ssmax_s is not None
    num_blocks = triton.cdiv(tokens, block_t)
    gss = _ssmax_buffer(use_ssmax, num_heads, num_blocks, qk.device)
    _check_bwd_factors(factor1, factor2)
    kernel = _bf16_backward_wide_kernel if qk_dim > 64 else _bf16_backward_kernel
    kernel[(num_heads, num_blocks)](
        grad_q, grad_k, grad_v, qk, factor1, factor2, grad,
        log_n if use_ssmax else qk, ssmax_s if use_ssmax else qk, gss, qkv_dim=qkv_dim,
        **_common(grad_q, grad_k, grad_v, qk, factor1, num_heads, v_dim, paired, key_offset, rotary_dim, use_ssmax,
                  block_t, num_blocks))
    return grad, (gss.sum(dim=1).to(ssmax_s.dtype) if use_ssmax else None)


# ---------------------------------------------------------------------------------------------------------------
# The bf16 fused backward: qkv_rope's _qkv_norm_rope_pack_fp8_backward_kernel and its wide twin with the e4m3 stores
# (q = (dx.to(bf16).to(fp32) / scale).to(e4m3), row and transposed) replaced by the bf16 store of dx.to(bf16), and
# the V gradient stored as read. Every load and every arithmetic expression is the original's.

@triton.jit
def _bf16_backward_kernel(
    grad_q, grad_k, grad_v, qk, factor1, factor2, grad_row,
    log_n_ptr, ssmax_s_ptr, grad_ssmax_s_ptr,
    tokens: tl.constexpr, num_blocks: tl.constexpr, num_heads: tl.constexpr, qk_dim: tl.constexpr,
    rotary_dim: tl.constexpr, v_dim: tl.constexpr, qkv_dim: tl.constexpr,
    stride_qkt: tl.constexpr, stride_qkh: tl.constexpr, factor_stride_t: tl.constexpr,
    stride_grad_q_t: tl.constexpr, stride_grad_q_h: tl.constexpr,
    stride_grad_k_t: tl.constexpr, stride_grad_k_h: tl.constexpr,
    stride_grad_v_t: tl.constexpr, stride_grad_v_h: tl.constexpr,
    PAIRED: tl.constexpr, KEY_OFFSET: tl.constexpr, USE_SSMAX: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_QK: tl.constexpr, BLOCK_V: tl.constexpr,
):
    logical_head = tl.program_id(0)
    pid_t = tl.program_id(1)
    token = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, BLOCK_QK)
    token_mask = token < tokens
    qk_mask = token_mask[:, None] & (offs_d[None, :] < qk_dim)

    if PAIRED:
        output_token = 2 * token + logical_head // (num_heads // 2)
        output_head = logical_head % (num_heads // 2)
        factor_offset = (logical_head % 2) * qk_dim
    else:
        output_token = token
        output_head = logical_head
        factor_offset = 0

    factor_ptrs = token[:, None] * factor_stride_t + factor_offset + offs_d[None, :]

    f1 = tl.load(factor1 + factor_ptrs, mask=qk_mask, other=0.0).to(tl.float32)
    f2 = tl.load(factor2 + factor_ptrs, mask=qk_mask, other=0.0)
    if USE_SSMAX:
        log_n = tl.load(log_n_ptr + token, mask=token_mask, other=0.0).to(tl.float32)
        s_h = tl.load(ssmax_s_ptr + logical_head).to(tl.float32)
    x0 = tl.load(qk + token[:, None] * stride_qkt + logical_head * stride_qkh + offs_d[None, :],
                 mask=qk_mask, other=0.0)
    grad0 = tl.load(grad_q + output_token[:, None] * stride_grad_q_t + output_head * stride_grad_q_h + offs_d[None, :],
                    mask=qk_mask, other=0.0)
    x1 = tl.load(qk + token[:, None] * stride_qkt + (logical_head + num_heads) * stride_qkh + offs_d[None, :],
                 mask=qk_mask, other=0.0)
    grad1 = tl.load(grad_k + output_token[:, None] * stride_grad_k_t + output_head * stride_grad_k_h + offs_d[None, :],
                    mask=qk_mask, other=0.0)
    if KEY_OFFSET:
        next_token = tl.minimum(token + 1, tokens - 1)
        grad_next_raw = tl.load(
            grad_k + next_token[:, None] * stride_grad_k_t + output_head * stride_grad_k_h + offs_d[None, :],
            mask=qk_mask & (token[:, None] < tokens - 1), other=0.0,
        )
    offs_v = tl.arange(0, BLOCK_V)
    v_mask = token_mask[:, None] & (offs_v[None, :] < v_dim)
    grad_v_raw = tl.load(grad_v + token[:, None] * stride_grad_v_t + logical_head * stride_grad_v_h + offs_v[None, :],
                         mask=v_mask, other=0.0)

    f2_flip = _flip_adjacent_pairs(f2, BLOCK_T, BLOCK_QK).to(tl.float32)

    for qk_kind in tl.static_range(2):
        input_head = logical_head + qk_kind * num_heads
        if qk_kind == 0:
            x = x0.to(tl.float32)
            grad = grad0
        else:
            x = x1.to(tl.float32)
            grad = grad1
        grad_flip = _flip_adjacent_pairs(grad, BLOCK_T, BLOCK_QK)
        grad = grad.to(tl.float32)
        grad_flip = grad_flip.to(tl.float32)

        rstd = tl.rsqrt(tl.sum(x * x, axis=1) / qk_dim + 1.1920928955078125e-7)
        normalized = x * rstd[:, None]
        grad_normalized = f1 * grad + f2_flip * grad_flip
        if KEY_OFFSET and qk_kind == 1:
            grad_next = grad_next_raw.to(tl.float32)
            stationary_grad = tl.where(token[:, None] == 0, grad + grad_next, grad_next)
            grad_normalized = tl.where(offs_d[None, :] >= rotary_dim, stationary_grad, grad_normalized)
        if USE_SSMAX and qk_kind == 0:
            dot_unscaled = tl.sum(grad_normalized * normalized, axis=1)
            correction = dot_unscaled / qk_dim
            raw_tau = 1.0 + s_h * log_n
            tau = tl.maximum(0.25, raw_tau)
            d_tau = tl.where(token_mask & (raw_tau > 0.25), dot_unscaled, 0.0)
            tl.store(grad_ssmax_s_ptr + logical_head * num_blocks + pid_t, tl.sum(d_tau * log_n, axis=0))
            dx = (rstd * tau)[:, None] * (grad_normalized - normalized * correction[:, None])
        else:
            correction = tl.sum(grad_normalized * normalized, axis=1) / qk_dim
            dx = rstd[:, None] * (grad_normalized - normalized * correction[:, None])
        feature = input_head * qk_dim + offs_d
        tl.store(grad_row + token[:, None] * qkv_dim + feature[None, :], dx.to(tl.bfloat16), mask=qk_mask)

    v_feature = 2 * num_heads * qk_dim + logical_head * v_dim + offs_v
    tl.store(grad_row + token[:, None] * qkv_dim + v_feature[None, :], grad_v_raw, mask=v_mask)


@triton.jit
def _bf16_backward_wide_kernel(
    grad_q, grad_k, grad_v, qk, factor1, factor2, grad_row,
    log_n_ptr, ssmax_s_ptr, grad_ssmax_s_ptr,
    tokens: tl.constexpr, num_blocks: tl.constexpr, num_heads: tl.constexpr, qk_dim: tl.constexpr,
    rotary_dim: tl.constexpr, v_dim: tl.constexpr, qkv_dim: tl.constexpr,
    stride_qkt: tl.constexpr, stride_qkh: tl.constexpr, factor_stride_t: tl.constexpr,
    stride_grad_q_t: tl.constexpr, stride_grad_q_h: tl.constexpr,
    stride_grad_k_t: tl.constexpr, stride_grad_k_h: tl.constexpr,
    stride_grad_v_t: tl.constexpr, stride_grad_v_h: tl.constexpr,
    PAIRED: tl.constexpr, KEY_OFFSET: tl.constexpr, USE_SSMAX: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_QK: tl.constexpr, BLOCK_V: tl.constexpr,
):
    logical_head = tl.program_id(0)
    pid_t = tl.program_id(1)
    token = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, BLOCK_QK)
    token_mask = token < tokens
    qk_mask = token_mask[:, None] & (offs_d[None, :] < qk_dim)

    if PAIRED:
        output_token = 2 * token + logical_head // (num_heads // 2)
        output_head = logical_head % (num_heads // 2)
        factor_offset = (logical_head % 2) * qk_dim
    else:
        output_token = token
        output_head = logical_head
        factor_offset = 0

    factor_ptrs = token[:, None] * factor_stride_t + factor_offset + offs_d[None, :]
    f1 = tl.load(factor1 + factor_ptrs, mask=qk_mask, other=0.0).to(tl.float32)
    f2_flip = _flip_adjacent_pairs(
        tl.load(factor2 + factor_ptrs, mask=qk_mask, other=0.0), BLOCK_T, BLOCK_QK
    ).to(tl.float32)

    # --- Q ---
    x0 = tl.load(qk + token[:, None] * stride_qkt + logical_head * stride_qkh + offs_d[None, :],
                 mask=qk_mask, other=0.0).to(tl.float32)
    g0 = tl.load(grad_q + output_token[:, None] * stride_grad_q_t + output_head * stride_grad_q_h + offs_d[None, :],
                 mask=qk_mask, other=0.0)
    g0_flip = _flip_adjacent_pairs(g0, BLOCK_T, BLOCK_QK).to(tl.float32)
    g0_f = g0.to(tl.float32)
    rstd0 = tl.rsqrt(tl.sum(x0 * x0, axis=1) / qk_dim + 1.1920928955078125e-7)
    norm0 = x0 * rstd0[:, None]
    gn0 = f1 * g0_f + f2_flip * g0_flip
    if USE_SSMAX:
        log_n = tl.load(log_n_ptr + token, mask=token_mask, other=0.0).to(tl.float32)
        s_h = tl.load(ssmax_s_ptr + logical_head).to(tl.float32)
        dot_unscaled = tl.sum(gn0 * norm0, axis=1)
        corr0 = dot_unscaled / qk_dim
        raw_tau = 1.0 + s_h * log_n
        tau = tl.maximum(0.25, raw_tau)
        d_tau = tl.where(token_mask & (raw_tau > 0.25), dot_unscaled, 0.0)
        tl.store(grad_ssmax_s_ptr + logical_head * num_blocks + pid_t, tl.sum(d_tau * log_n, axis=0))
        dx0 = (rstd0 * tau)[:, None] * (gn0 - norm0 * corr0[:, None])
    else:
        corr0 = tl.sum(gn0 * norm0, axis=1) / qk_dim
        dx0 = rstd0[:, None] * (gn0 - norm0 * corr0[:, None])
    feat0 = logical_head * qk_dim + offs_d
    tl.store(grad_row + token[:, None] * qkv_dim + feat0[None, :], dx0.to(tl.bfloat16), mask=qk_mask)

    # --- K ---
    x1 = tl.load(qk + token[:, None] * stride_qkt + (logical_head + num_heads) * stride_qkh + offs_d[None, :],
                 mask=qk_mask, other=0.0).to(tl.float32)
    g1 = tl.load(grad_k + output_token[:, None] * stride_grad_k_t + output_head * stride_grad_k_h + offs_d[None, :],
                 mask=qk_mask, other=0.0)
    g1_flip = _flip_adjacent_pairs(g1, BLOCK_T, BLOCK_QK).to(tl.float32)
    g1_f = g1.to(tl.float32)
    rstd1 = tl.rsqrt(tl.sum(x1 * x1, axis=1) / qk_dim + 1.1920928955078125e-7)
    norm1 = x1 * rstd1[:, None]
    gn1 = f1 * g1_f + f2_flip * g1_flip
    if KEY_OFFSET:
        next_tok = tl.minimum(token + 1, tokens - 1)
        g_next = tl.load(
            grad_k + next_tok[:, None] * stride_grad_k_t + output_head * stride_grad_k_h + offs_d[None, :],
            mask=qk_mask & (token[:, None] < tokens - 1), other=0.0,
        ).to(tl.float32)
        stat_g = tl.where(token[:, None] == 0, g1_f + g_next, g_next)
        gn1 = tl.where(offs_d[None, :] >= rotary_dim, stat_g, gn1)
    corr1 = tl.sum(gn1 * norm1, axis=1) / qk_dim
    dx1 = rstd1[:, None] * (gn1 - norm1 * corr1[:, None])
    feat1 = (logical_head + num_heads) * qk_dim + offs_d
    tl.store(grad_row + token[:, None] * qkv_dim + feat1[None, :], dx1.to(tl.bfloat16), mask=qk_mask)

    # --- V ---
    offs_v = tl.arange(0, BLOCK_V)
    v_mask = token_mask[:, None] & (offs_v[None, :] < v_dim)
    gv = tl.load(grad_v + token[:, None] * stride_grad_v_t + logical_head * stride_grad_v_h + offs_v[None, :],
                 mask=v_mask, other=0.0)
    v_feat = 2 * num_heads * qk_dim + logical_head * v_dim + offs_v
    tl.store(grad_row + token[:, None] * qkv_dim + v_feat[None, :], gv, mask=v_mask)


@triton.jit
def _quantize_kernel(src, dst, scale_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    scale = tl.load(scale_ptr)
    g = tl.load(src + offs, mask=mask, other=0.0)
    tl.store(dst + offs, (g.to(tl.float32) / scale).to(tl.float8e4nv), mask=mask)


def quantize_like_backward(g, scale):
    """e4m3 of a bf16 gradient by the original backward kernel's own expression, (g.to(fp32) / scale).to(e4m3)
    (tests/check_fp8_overhead.py: the bf16 kernel's output, quantized so, must be the original's bytes)."""
    g = g.contiguous()
    out = torch.empty(g.shape, device=g.device, dtype=E4M3)
    n = g.numel()
    _quantize_kernel[(triton.cdiv(n, 1024),)](g, out, scale, n, BLOCK=1024)
    return out


# ---------------------------------------------------------------------------------------------------------------
# GEMM spellings

def lt_tuned(a, b, fast):
    return qkv_impl.lt_tuned(a, b, fast, selected_lt.choices, selected_lt.long_cfg, CODES)


def fp8_mm(mm, a, b, scale_a, scale_b, fast):
    """a @ b (e4m3, per-tensor scales, bf16 out): direct, or the plan-cached cuBLASLt op where selected_lt plans."""
    if mm == "cached" and lt_tuned(a, b, fast):
        return torch.ops.fp8ovh.cached_lt(a, b, scale_a, scale_b, fast, 14)
    return torch._scaled_mm(a, b, scale_a=scale_a, scale_b=scale_b, use_fast_accum=fast, out_dtype=BF16)


@torch.library.custom_op("fp8ovh::scaled_mm_passthrough", mutates_args=())
def scaled_mm_passthrough(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, fast: bool,
                          dt: int) -> torch.Tensor:
    return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, use_fast_accum=fast, out_dtype=TYPES[dt])


@scaled_mm_passthrough.register_fake
def _(a, b, sa, sb, fast, dt):
    return a.new_empty((a.size(0), b.size(1)), dtype=TYPES[dt])


class _Plan:
    """One kept cuBLASLt plan: selected_lt.plan's objects and its chosen algorithm, for one shape and alignment."""

    def __init__(self, handle, work, a, b_t, sa, sb, out, fast, index):
        m, k = a.shape
        n = b_t.size(0)
        init, attr, call = selected_lt.init, selected_lt.attr, selected_lt.call
        desc = init("MatmulDesc", 68, 0)
        attr("MatmulDesc", desc, 3, C.c_int(int(b_t.is_contiguous())))
        attr("MatmulDesc", desc, 4, C.c_int(int(not a.is_contiguous())))
        attr("MatmulDesc", desc, 25, C.c_int8(fast))
        attr("MatmulDesc", desc, 17, C.c_void_p(sb.data_ptr()))
        attr("MatmulDesc", desc, 18, C.c_void_p(sa.data_ptr()))

        def layout(dt, x, y):
            return init("MatrixLayout", dt, C.c_uint64(x), C.c_uint64(y), C.c_int64(x))

        self.A = layout(CODES[b_t.dtype], k, n) if b_t.is_contiguous() else layout(CODES[b_t.dtype], n, k)
        self.B = layout(CODES[a.dtype], k, m) if a.is_contiguous() else layout(CODES[a.dtype], m, k)
        self.D = layout(CODES[out.dtype], n, m)
        self.CC = layout(14, n, m) if out.element_size() == 1 else self.D
        pref = init("MatmulPreference")
        attr("MatmulPreference", pref, 1, C.c_uint64(work.numel()))
        limit = 96
        results = (selected_lt.Result * limit)()
        count = C.c_int()
        call("MatmulAlgoGetHeuristic", handle, desc, self.A, self.B, self.CC, self.D, pref, limit, results,
             C.byref(count))
        call("MatmulPreferenceDestroy", pref)
        valid = [j for j in range(count.value) if not results[j].state]
        self.ok = index in valid
        self.algo = selected_lt.Result()
        if self.ok:
            C.memmove(C.byref(self.algo), C.byref(results[index]), C.sizeof(selected_lt.Result))
        self.desc, self.handle, self.work = desc, handle, work
        self.alpha, self.beta = C.c_float(1), C.c_float(0)

    def launch(self, a, b_t, sa, sb, out):
        attr, call = selected_lt.attr, selected_lt.call
        attr("MatmulDesc", self.desc, 17, C.c_void_p(sb.data_ptr()))
        attr("MatmulDesc", self.desc, 18, C.c_void_p(sa.data_ptr()))
        out_ptr = C.c_void_p(out.data_ptr())
        call("Matmul", self.handle, self.desc, C.byref(self.alpha), C.c_void_p(b_t.data_ptr()), self.A,
             C.c_void_p(a.data_ptr()), self.B, C.byref(self.beta), None if self.CC != self.D else out_ptr, self.CC,
             out_ptr, self.D, C.byref(self.algo.algo), C.c_void_p(self.work.data_ptr()), C.c_size_t(self.work.numel()),
             C.c_void_p(torch.cuda.current_stream().cuda_stream))


PLANS = {}          # key -> _Plan (ok or not)
VERIFIED = {}       # key -> bool (the byte check against torch._scaled_mm)
_state = {"handle": None, "work": None}


def cached_run(a, b, sa, sb, fast, dt):
    def original():
        return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, use_fast_accum=fast, out_dtype=TYPES[dt])

    shape = (a.size(0), b.size(1), a.size(1), CODES[a.dtype], CODES[b.dtype], dt, int(fast))
    if shape not in selected_lt.choices or not a.is_contiguous() or not b.T.is_contiguous():
        return original()
    key = (shape, a.data_ptr() % 256, b.data_ptr() % 256, sa.data_ptr() % 16, sb.data_ptr() % 16)
    plan = PLANS.get(key)
    if plan is None:
        if torch.cuda.is_current_stream_capturing():
            return original()
        if _state["handle"] is None:
            _state["handle"] = selected_lt.init("")
            _state["work"] = torch.empty(64 << 20, device=a.device, dtype=torch.uint8)
        out = torch.empty((a.size(0), b.size(1)), device=a.device, dtype=TYPES[dt])
        plan = _Plan(_state["handle"], _state["work"], a, b.T, sa, sb, out, fast, selected_lt.choices[shape])
        PLANS[key] = plan
        if plan.ok:
            plan.launch(a, b.T, sa, sb, out)
            VERIFIED[key] = torch.equal(out.view(torch.uint8), original().view(torch.uint8))
        else:
            VERIFIED[key] = False
    if not (plan.ok and VERIFIED[key]):
        return original()
    out = torch.empty((a.size(0), b.size(1)), device=a.device, dtype=TYPES[dt])
    plan.launch(a, b.T, sa, sb, out)
    return out


@torch.library.custom_op("fp8ovh::cached_lt", mutates_args=())
def cached_lt(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, fast: bool, dt: int) -> torch.Tensor:
    return cached_run(a, b, sa, sb, fast, dt)


@cached_lt.register_fake
def _(a, b, sa, sb, fast, dt):
    return a.new_empty((a.size(0), b.size(1)), dtype=TYPES[dt])


def plan_report():
    """Every kept plan: shape, alignment, whether selected_lt's choice was offered and matched torch._scaled_mm."""
    return [{"shape": list(key[0]), "align": list(key[1:]), "choice_offered": plan.ok, "verified": VERIFIED.get(key)}
            for key, plan in PLANS.items()]


qkv_impl.KERNELS = sys.modules[__name__]
