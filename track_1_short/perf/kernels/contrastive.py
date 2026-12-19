"""Fused normalized contrastive scores for eight experts and a 64-wide bottleneck.

One program reads [B, 9, 64]. Recompute norms in backward instead of materializing
per-token FP32 copies of normalized queries. Reduce the shared key and the null
gradient in the same pass. Null normalization itself stays in torch autograd.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _gap(P, R, Y, DY, DP, DR, T, B: tl.constexpr, BACKWARD: tl.constexpr):
    block = tl.program_id(0)
    t = block * B + tl.arange(0, B)
    e = tl.arange(0, 8)
    d = tl.arange(0, 64)
    key_idx = t[:, None] * 576 + d[None, :]
    idx = t[:, None, None] * 576 + (1 + e[None, :, None]) * 64 + d[None, None, :]
    ed = e[:, None] * 64 + d[None, :]
    te = t[:, None] * 8 + e[None, :]
    k = tl.load(P + key_idx, t[:, None] < T, 0.).to(tl.float32)
    q = tl.load(P + idx, t[:, None, None] < T, 0.).to(tl.float32)
    ref = tl.load(R + ed)
    k2 = tl.sum(k * k, 1)
    q2 = tl.sum(q * q, 2)
    kinv = tl.rsqrt(tl.maximum(k2, 1.e-24))
    qinv = tl.rsqrt(tl.maximum(q2, 1.e-24))
    k = k * kinv[:, None]
    q = q * qinv[:, :, None]
    delta = q - ref[None, :, :]
    if BACKWARD:
        g = tl.load(DY + te, t[:, None] < T, 0.).to(tl.float32) * 0.125
        dunit = g[:, :, None] * k[:, None, :]
        tl.store(DR + block * 512 + ed, -tl.sum(dunit, 0))
        dq = tl.where(q2 >= 1.e-24, tl.sum(dunit * q, 2), 0.)
        dq = (dunit - dq[:, :, None] * q) * qinv[:, :, None]
        dk = tl.sum(g[:, :, None] * delta, 1)
        proj = tl.where(k2 >= 1.e-24, tl.sum(dk * k, 1), 0.)
        dk = (dk - k * proj[:, None]) * kinv[:, None]
        tl.store(DP + idx, dq, t[:, None, None] < T)
        tl.store(DP + key_idx, dk, t[:, None] < T)
    else:
        tl.store(Y + te, tl.sum(delta * k[:, None, :], 2) * 0.125, t[:, None] < T)


class ContrastiveGap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, null):
        n = packed.size(0)
        assert packed.shape == (n, 9, 64) and packed.is_contiguous()
        assert null.shape == (8, 64) and null.is_contiguous() and null.dtype == torch.float32
        logits = null.new_empty((n, 8))
        _gap[(triton.cdiv(n, 8),)](packed, null, logits, None, None, None, n, 8, False)
        ctx.save_for_backward(packed, null)
        return logits

    @staticmethod
    def backward(ctx, dy):
        packed, null = ctx.saved_tensors
        n = packed.size(0)
        blocks = triton.cdiv(n, 8)
        dp = torch.empty_like(packed)
        partial = null.new_empty((blocks, 8, 64))
        _gap[(blocks,)](packed, null, None, dy.contiguous(), dp, partial, n, 8, True)
        return dp, partial.sum(0)
