"""Many-to-many routing around #422's grouped FP8 expert forward and backward."""
import torch
import triton
import triton.language as tl

from track_1_short.perf.kernels import moe_mlp as mm


@triton.jit
def _combine(Y, DEST, G, OUT, T, D: tl.constexpr, E: tl.constexpr, WEIGHTED: tl.constexpr,
             B: tl.constexpr, C: tl.constexpr):
    t = tl.program_id(0) * B + tl.arange(0, B)
    d = tl.program_id(1) * C + tl.arange(0, C)
    acc = tl.zeros((B, C), tl.float32)
    for e in tl.static_range(E):
        slot = tl.load(DEST + e * T + t, t < T, -1)
        active = slot >= 0
        y = tl.load(Y + slot[:, None] * D + d[None, :], active[:, None], 0.).to(tl.float32)
        if WEIGHTED:
            g = tl.load(G + slot, active, 0.)
            y *= g[:, None]
        acc += y
    tl.store(OUT + t[:, None] * D + d[None, :], acc, t[:, None] < T)


def combine(y, dest, gate=None):
    """Zero for no routes, otherwise sum each selected expert exactly once in FP32."""
    e, n = dest.shape
    d = y.size(1)
    assert y.is_contiguous() and dest.is_contiguous() and d % 128 == 0
    assert gate is None or (gate.is_contiguous() and gate.numel() == y.size(0))
    out = y.new_empty((n, d))
    _combine[(triton.cdiv(n, 16), d // 128)](y, dest, gate, out, n, d, e, gate is not None, 16, 128)
    return out


class ThresholdExperts(torch.autograd.Function):
    """Keep #422's delayed scales, cached weights and in-place expert bank gradients."""
    @staticmethod
    def forward(ctx, rows, gate, src, dest, w_fc, w_proj, up_row, up_col, down_row, down_col,
                w1_scales, w2_scales, x_scale, g_scale, post_scale, post_amax, dpre_scale, dpre_amax,
                bank_grad, layer, acc_flag):
        e = w_fc.size(0)
        cap = src.numel() // e
        assert cap % mm.BLOCK_M == 0 and gate.shape == src.shape and gate.dtype == torch.float32
        offs = torch.arange(1, e + 1, device=rows.device, dtype=torch.int32) * cap
        tile = torch.arange(src.numel() // mm.BLOCK_M, device=rows.device, dtype=torch.int32) // (cap // mm.BLOCK_M)
        xf, xt = mm.gather_quant_dual(rows, src, x_scale)
        y, post_f8, post_t, xt = mm._experts_forward(
            xf, xt, rows, src, tile, up_row, down_col, w1_scales, w2_scales, x_scale, post_scale, post_amax)
        ctx.save_for_backward(y, post_f8, post_t, xt, gate, src, dest, offs, tile, bank_grad)
        mm._keep_for_backward(ctx, w_fc, up_col, down_row, w1_scales, w2_scales, x_scale, g_scale,
                              post_scale, dpre_scale, dpre_amax, layer)
        ctx.acc_flag = acc_flag
        return combine(y, dest, gate)

    @staticmethod
    def backward(ctx, grad):
        y, post_f8, post_t, xt, gate, src, dest, offs, tile, bank_grad = ctx.saved_tensors
        # A token may have several distinct gates. Read the one for this packed slot.
        g, gt, dgate = mm._grad_gather_quant_impl(grad.contiguous(), y, src, gate, ctx.g_scale, by_slot=True)
        dpre = mm._experts_backward(ctx, post_f8, post_t, xt, offs, tile, bank_grad, g, gt)
        d = grad.size(1)
        dx = mm.grouped_mm(dpre, ctx.up_col.transpose(1, 2).reshape(ctx.E * d, ctx.H),
                           tile, ctx.w1_scales, ctx.dpre_scale, d)
        # dx already contains the gate. Autograd adds the independent router gradient.
        return (combine(dx, dest), dgate) + (None,) * 19
