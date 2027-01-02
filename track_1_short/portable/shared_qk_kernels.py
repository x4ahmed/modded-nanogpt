"""Triton kernels of the shared-QK projection (portable/shared_qk.py). GPU only.

- The QK-norm / rotary / SSMax backward with split outputs: perf/kernels/qkv_rope.py's two fused backward kernels
  (narrow and wide heads), the same loads and arithmetic expression for expression, but the QK gradient and the V
  gradient go to separate buffers, each either e4m3 in both layouts (row and transposed, as the original writes them)
  or bf16 row-major. tests/check_shared_qk.py checks their fp8 bytes against the original kernel's.
- quant_into: e4m3 copies of a [T, n] bf16 tensor (any row stride) into a row-major and a transposed destination (any
  row strides): Z before the Z->QK GEMM, and dZ into its slot of the V gradient's buffer.
- norm_rope_backward also launches the original kernel when asked for the #466 packed layout (v_out None).
"""
import torch
import triton
import triton.language as tl

from track_1_short.perf.kernels.qkv_rope import (
    _check_bwd_factors,
    _flip_adjacent_pairs,
    _qkv_norm_rope_pack_fp8_backward_kernel,
    _qkv_norm_rope_pack_fp8_backward_wide_kernel,
)


@triton.jit
def _split_backward_kernel(
    grad_q, grad_k, grad_v, qk, factor1, factor2,
    qk_row, qk_t, v_row, v_t, grad_scale_ptr,
    log_n_ptr, ssmax_s_ptr, grad_ssmax_s_ptr,
    tokens: tl.constexpr,
    num_blocks: tl.constexpr,
    num_heads: tl.constexpr,
    qk_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    v_dim: tl.constexpr,
    qk_row_stride: tl.constexpr,
    v_row_stride: tl.constexpr,
    v_offset: tl.constexpr,
    stride_qkt: tl.constexpr,
    stride_qkh: tl.constexpr,
    factor_stride_t: tl.constexpr,
    stride_grad_q_t: tl.constexpr,
    stride_grad_q_h: tl.constexpr,
    stride_grad_k_t: tl.constexpr,
    stride_grad_k_h: tl.constexpr,
    stride_grad_v_t: tl.constexpr,
    stride_grad_v_h: tl.constexpr,
    PAIRED: tl.constexpr,
    KEY_OFFSET: tl.constexpr,
    USE_SSMAX: tl.constexpr,
    QK_FP8: tl.constexpr,
    V_FP8: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_QK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """_qkv_norm_rope_pack_fp8_backward_kernel with split, precision-selectable outputs."""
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
    scale = tl.load(grad_scale_ptr)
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
        dx_b = dx.to(tl.bfloat16)
        feature = input_head * qk_dim + offs_d
        if QK_FP8:
            q = (dx_b.to(tl.float32) / scale).to(tl.float8e4nv)
            tl.store(qk_row + token[:, None] * qk_row_stride + feature[None, :], q, mask=qk_mask)
            tl.store(qk_t + feature[:, None] * tokens + token[None, :], tl.trans(q),
                     mask=(offs_d[:, None] < qk_dim) & token_mask[None, :])
        else:
            tl.store(qk_row + token[:, None] * qk_row_stride + feature[None, :], dx_b, mask=qk_mask)

    v_feature = v_offset + logical_head * v_dim + offs_v
    if V_FP8:
        qv = (grad_v_raw.to(tl.float32) / scale).to(tl.float8e4nv)
        tl.store(v_row + token[:, None] * v_row_stride + v_feature[None, :], qv, mask=v_mask)
        tl.store(v_t + v_feature[:, None] * tokens + token[None, :], tl.trans(qv),
                 mask=(offs_v[:, None] < v_dim) & token_mask[None, :])
    else:
        tl.store(v_row + token[:, None] * v_row_stride + v_feature[None, :], grad_v_raw, mask=v_mask)


@triton.jit
def _split_backward_wide_kernel(
    grad_q, grad_k, grad_v, qk, factor1, factor2,
    qk_row, qk_t, v_row, v_t, grad_scale_ptr,
    log_n_ptr, ssmax_s_ptr, grad_ssmax_s_ptr,
    tokens: tl.constexpr,
    num_blocks: tl.constexpr,
    num_heads: tl.constexpr,
    qk_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    v_dim: tl.constexpr,
    qk_row_stride: tl.constexpr,
    v_row_stride: tl.constexpr,
    v_offset: tl.constexpr,
    stride_qkt: tl.constexpr,
    stride_qkh: tl.constexpr,
    factor_stride_t: tl.constexpr,
    stride_grad_q_t: tl.constexpr,
    stride_grad_q_h: tl.constexpr,
    stride_grad_k_t: tl.constexpr,
    stride_grad_k_h: tl.constexpr,
    stride_grad_v_t: tl.constexpr,
    stride_grad_v_h: tl.constexpr,
    PAIRED: tl.constexpr,
    KEY_OFFSET: tl.constexpr,
    USE_SSMAX: tl.constexpr,
    QK_FP8: tl.constexpr,
    V_FP8: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_QK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """_qkv_norm_rope_pack_fp8_backward_wide_kernel with split, precision-selectable outputs."""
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
    scale = tl.load(grad_scale_ptr)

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
    dx0_b = dx0.to(tl.bfloat16)
    feat0 = logical_head * qk_dim + offs_d
    if QK_FP8:
        q0 = (dx0_b.to(tl.float32) / scale).to(tl.float8e4nv)
        tl.store(qk_row + token[:, None] * qk_row_stride + feat0[None, :], q0, mask=qk_mask)
        tl.store(qk_t + feat0[:, None] * tokens + token[None, :], tl.trans(q0),
                 mask=(offs_d[:, None] < qk_dim) & token_mask[None, :])
    else:
        tl.store(qk_row + token[:, None] * qk_row_stride + feat0[None, :], dx0_b, mask=qk_mask)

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
    dx1_b = dx1.to(tl.bfloat16)
    feat1 = (logical_head + num_heads) * qk_dim + offs_d
    if QK_FP8:
        q1 = (dx1_b.to(tl.float32) / scale).to(tl.float8e4nv)
        tl.store(qk_row + token[:, None] * qk_row_stride + feat1[None, :], q1, mask=qk_mask)
        tl.store(qk_t + feat1[:, None] * tokens + token[None, :], tl.trans(q1),
                 mask=(offs_d[:, None] < qk_dim) & token_mask[None, :])
    else:
        tl.store(qk_row + token[:, None] * qk_row_stride + feat1[None, :], dx1_b, mask=qk_mask)

    # --- V ---
    offs_v = tl.arange(0, BLOCK_V)
    v_mask = token_mask[:, None] & (offs_v[None, :] < v_dim)
    gv_raw = tl.load(grad_v + token[:, None] * stride_grad_v_t + logical_head * stride_grad_v_h + offs_v[None, :],
                     mask=v_mask, other=0.0)
    v_feat = v_offset + logical_head * v_dim + offs_v
    if V_FP8:
        qv = (gv_raw.to(tl.float32) / scale).to(tl.float8e4nv)
        tl.store(v_row + token[:, None] * v_row_stride + v_feat[None, :], qv, mask=v_mask)
        tl.store(v_t + v_feat[:, None] * tokens + token[None, :], tl.trans(qv),
                 mask=(offs_v[:, None] < v_dim) & token_mask[None, :])
    else:
        tl.store(v_row + token[:, None] * v_row_stride + v_feat[None, :], gv_raw, mask=v_mask)


def norm_rope_backward(grad_q, grad_k, grad_v, qk, factor1, factor2, spec, log_n, ssmax_s, grad_scale, qk_out, v_out):
    """The QK-norm/rotary/SSMax backward and the V gradient. v_out None: #466's own fused kernel into qk_out's packed
    [T, QK|V] buffers (e4m3, both layouts). Else the split kernel: QK into qk_out = (row, transposed or None, fp8?),
    V into v_out = (row, transposed or None, fp8?, offset): whole buffers, V written at columns [offset, offset + H d_v)
    of row and rows [offset, offset + H d_v) of transposed (no views: under torch.compile a kernel writing into a view
    of an fp8 buffer makes inductor emit fp8 copy kernels this Triton cannot build). Returns grad(ssmax_s) or None."""
    num_heads, v_dim = spec.heads, spec.v_dim
    grad_v = grad_v.reshape(-1, num_heads, v_dim)
    tokens, heads2, qk_dim = qk.shape
    assert heads2 == 2 * num_heads and grad_v.shape == (tokens, num_heads, v_dim)
    assert not (spec.paired and spec.key_offset)
    block_t = 32
    use_ssmax = log_n is not None and ssmax_s is not None
    num_blocks = triton.cdiv(tokens, block_t)
    gss = (torch.empty((num_heads, num_blocks), device=qk.device, dtype=torch.float32)
           if use_ssmax else torch.empty((1,), device=qk.device, dtype=torch.float32))
    _check_bwd_factors(factor1, factor2)
    common = dict(
        tokens=tokens, num_blocks=num_blocks, num_heads=num_heads, qk_dim=qk_dim, rotary_dim=spec.rotary_dim,
        v_dim=v_dim, stride_qkt=qk.stride(0), stride_qkh=qk.stride(1), factor_stride_t=factor1.stride(0),
        stride_grad_q_t=grad_q.stride(0), stride_grad_q_h=grad_q.stride(1),
        stride_grad_k_t=grad_k.stride(0), stride_grad_k_h=grad_k.stride(1),
        stride_grad_v_t=grad_v.stride(0), stride_grad_v_h=grad_v.stride(1),
        PAIRED=spec.paired, KEY_OFFSET=spec.key_offset, USE_SSMAX=use_ssmax, BLOCK_T=block_t,
        BLOCK_QK=triton.next_power_of_2(qk_dim), BLOCK_V=triton.next_power_of_2(v_dim), num_warps=4,
    )
    ss_args = (log_n if use_ssmax else qk, ssmax_s if use_ssmax else qk, gss)
    grid = (num_heads, num_blocks)
    if v_out is None:
        row, transposed, fp8 = qk_out
        assert fp8 and row.is_contiguous() and transposed.is_contiguous()
        kernel = _qkv_norm_rope_pack_fp8_backward_wide_kernel if qk_dim > 64 else _qkv_norm_rope_pack_fp8_backward_kernel
        kernel[grid](grad_q, grad_k, grad_v, qk, factor1, factor2, row, transposed, grad_scale, *ss_args,
                     qkv_dim=2 * num_heads * qk_dim + num_heads * v_dim, **common)
    else:
        (qk_row, qk_t, qk_fp8), (v_row, v_t, v_fp8, v_offset) = qk_out, v_out
        for row, transposed, fp8, width, offset in ((qk_row, qk_t, qk_fp8, heads2 * qk_dim, 0),
                                                   (v_row, v_t, v_fp8, num_heads * v_dim, v_offset)):
            assert row.is_contiguous() and row.dtype == (torch.float8_e4m3fn if fp8 else torch.bfloat16)
            assert row.shape[0] == tokens and row.shape[1] >= offset + width
            assert (transposed is not None) == fp8
            assert transposed is None or (transposed.is_contiguous() and transposed.shape[1] == tokens
                                          and transposed.shape[0] >= offset + width)
        kernel = _split_backward_wide_kernel if qk_dim > 64 else _split_backward_kernel
        kernel[grid](grad_q, grad_k, grad_v, qk, factor1, factor2,
                     qk_row, qk_row if qk_t is None else qk_t, v_row, v_row if v_t is None else v_t, grad_scale,
                     *ss_args, qk_row_stride=qk_row.stride(0), v_row_stride=v_row.stride(0), v_offset=v_offset,
                     QK_FP8=qk_fp8, V_FP8=v_fp8, **common)
    return gss.sum(dim=1).to(ssmax_s.dtype) if use_ssmax else None


@triton.jit
def _quant_into_kernel(src, scale_ptr, row, transposed, tokens, n,
                       src_stride: tl.constexpr, src_col: tl.constexpr, row_stride: tl.constexpr,
                       dst_col: tl.constexpr, t_stride: tl.constexpr,
                       WRITE_T: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_N: tl.constexpr):
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_t[:, None] < tokens) & (offs_n[None, :] < n)
    values = tl.load(src + src_col + offs_t[:, None] * src_stride + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr)
    q = tl.maximum(tl.minimum(values / scale, 448.0), -448.0).to(tl.float8e4nv)
    tl.store(row + dst_col + offs_t[:, None] * row_stride + offs_n[None, :], q, mask=mask)
    if WRITE_T:
        tl.store(transposed + (dst_col + offs_n[:, None]) * t_stride + offs_t[None, :], tl.trans(q),
                 mask=(offs_n[:, None] < n) & (offs_t[None, :] < tokens))


def quant_into(src, scale, row, transposed, n=None, src_col=0, dst_col=0):
    """row[t, dst_col + j] = e4m3(clamp(src[t, src_col + j] / scale, +-448)) for j < n (default: all of src past
    src_col); transposed[dst_col + j, t] the same (if given). Whole, contiguous buffers with column offsets, never views
    (see norm_rope_backward)."""
    tokens = src.shape[0]
    n = src.shape[1] - src_col if n is None else n
    assert src.is_contiguous() and row.is_contiguous() and row.dtype == torch.float8_e4m3fn
    assert src.shape[1] >= src_col + n and row.shape == (tokens, row.shape[1]) and row.shape[1] >= dst_col + n
    assert transposed is None or (transposed.is_contiguous() and transposed.shape[1] == tokens
                                  and transposed.shape[0] >= dst_col + n)
    block_t, block_n = 64, 64
    grid = (triton.cdiv(tokens, block_t), triton.cdiv(n, block_n))
    _quant_into_kernel[grid](src, scale, row, row if transposed is None else transposed, tokens, n,
                             src_stride=src.stride(0), src_col=src_col, row_stride=row.stride(0), dst_col=dst_col,
                             t_stride=0 if transposed is None else transposed.stride(0),
                             WRITE_T=transposed is not None, BLOCK_T=block_t, BLOCK_N=block_n, num_warps=4)
