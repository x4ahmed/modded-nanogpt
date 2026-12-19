"""Training-only Canon-B kernels for the unpaired 64/128-wide heads at 8 and 10."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rolling(X, W, Ids, Out, T, D: tl.constexpr, BD: tl.constexpr, RUN: tl.constexpr):
    # A lane keeps the previous three samples for one channel. Independent
    # runs in the CTA hide latency. Each run reads RUN + 3 rows for RUN outputs.
    t = tl.program_id(0) * (4 * RUN) + tl.arange(0, 4) * RUN
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    w0 = tl.load(W + d)
    w1 = tl.load(W + D + d)
    w2 = tl.load(W + 2 * D + d)
    w3 = tl.load(W + 3 * D + d)
    prev = tl.load(Ids + t - 1, (t > 0) & (t <= T), -1)
    two = tl.load(Ids + t - 2, (t >= 2) & (t < T + 2), -1)
    three = tl.load(Ids + t - 3, (t >= 3) & (t < T + 3), -1)
    ptr = X + t[:, None] * D + d[None, :]
    a = tl.load(ptr - D, (prev >= 0)[:, None], 0.)
    b = tl.load(ptr - 2 * D, (two >= 0)[:, None], 0.)
    c = tl.load(ptr - 3 * D, (three >= 0)[:, None], 0.)
    for j in tl.static_range(RUN):
        live = t + j < T
        doc = tl.load(Ids + t + j, live, -2)
        x = tl.load(ptr + j * D, live[:, None], 0.)
        xf = x.to(tl.float32)
        y = xf + xf * w0[None, :]
        y += tl.where((doc == prev)[:, None], a.to(tl.float32), 0.) * w1[None, :]
        y += tl.where((doc == two)[:, None], b.to(tl.float32), 0.) * w2[None, :]
        y += tl.where((doc == three)[:, None], c.to(tl.float32), 0.) * w3[None, :]
        tl.store(Out + (t + j)[:, None] * D + d[None, :], y, live[:, None])
        c, b, a = b, a, x
        three, two, prev = two, prev, doc


def rolling(x, taps, ids):
    t, d = x.shape
    assert x.is_contiguous() and d % 128 == 0 and taps.shape == (4, d)
    assert taps.is_contiguous() and ids.is_contiguous() and ids.shape == (t,)
    out = torch.empty_like(x)
    _rolling[(triton.cdiv(t, 32), d // 128)](x, taps, ids, out, t, d, 128, 8, num_warps=4)
    return out


@triton.jit
def _flip(x, B: tl.constexpr, D: tl.constexpr):
    return tl.reshape(tl.flip(tl.reshape(x, (B, D // 2, 2)), dim=2), (B, D))


@triton.jit
def _post_grad(GQ, GK, GV, QK, F1, F2, Log, S, DS, head, block, t,
               T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, ROT: tl.constexpr,
               QT: tl.constexpr, QH: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
               VT: tl.constexpr, VH: tl.constexpr, FS: tl.constexpr, FT: tl.constexpr,
               OFFSET: tl.constexpr, SS: tl.constexpr, B: tl.constexpr, CORE: tl.constexpr):
    # One CTA per packed head. Reproduce the original BF16 staging round in registers.
    d = tl.arange(0, D)
    valid = t < T
    if head >= 2 * H:
        v = tl.load(GV + t[:, None] * VT + (head - 2 * H) * VH + d[None, :], valid[:, None], 0.)
        result = v.to(tl.bfloat16)
    else:
        f1 = tl.load(F1 + t[:, None] * FS + d[None, :], valid[:, None], 0.).to(tl.float32)
        f2 = tl.load(F2 + t[:, None] * FS + d[None, :], valid[:, None], 0.)
        x = tl.load(QK + t[:, None] * FT + head * D + d[None, :], valid[:, None], 0.).to(tl.float32)
        if head < H:
            g = tl.load(GQ + t[:, None] * QT + head * QH + d[None, :], valid[:, None], 0.)
        else:
            g = tl.load(GK + t[:, None] * KT + (head - H) * KH + d[None, :], valid[:, None], 0.)
        inv = tl.rsqrt(tl.sum(x * x, axis=1) / D + 1.1920928955078125e-7)
        norm = x * inv[:, None]
        grad = f1 * g.to(tl.float32) + _flip(f2, B, D).to(tl.float32) * _flip(g, B, D).to(tl.float32)
        if OFFSET:
            if head >= H:
                nxt = tl.load(GK + (t + 1)[:, None] * KT + (head - H) * KH + d[None, :],
                              (t + 1 < T)[:, None], 0.).to(tl.float32)
                shifted = tl.where((t == 0)[:, None], g.to(tl.float32) + nxt, nxt)
                grad = tl.where(d[None, :] >= ROT, shifted, grad)
        dot = tl.sum(grad * norm, axis=1)
        scale = inv
        if SS:
            if head < H:
                log_n = tl.load(Log + t, valid, 0.).to(tl.float32)
                tau = 1. + tl.load(S + head).to(tl.float32) * log_n
                if CORE:
                    ds = tl.where(valid & (tau > .25), dot * log_n, 0.)
                    tl.store(DS + head * tl.cdiv(T, 32) + block, tl.sum(ds, 0))
                scale = inv * tl.maximum(.25, tau)
        result = (scale[:, None] * (grad - norm * (dot / D)[:, None])).to(tl.bfloat16)
    return result


@triton.jit
def _fused(GQ, GK, GV, QK, F1, F2, Log, S, DS, X, W, Ids, Scale, Row, Col, DW,
           T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, ROT: tl.constexpr,
           QT: tl.constexpr, QH: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
           VT: tl.constexpr, VH: tl.constexpr, FS: tl.constexpr, FT: tl.constexpr,
           OFFSET: tl.constexpr, SS: tl.constexpr):
    head = tl.program_id(0)
    block = tl.program_id(1)
    i = tl.arange(0, 32)
    t = block * 32 + i
    d = head * D + tl.arange(0, D)
    width: tl.constexpr = 3 * H * D
    idx = t[:, None] * width + d[None, :]
    x = tl.load(X + idx, (t < T)[:, None], 0.).to(tl.float32)
    doc = tl.load(Ids + t, t < T, -1)
    main = _post_grad(GQ, GK, GV, QK, F1, F2, Log, S, DS, head, block, t, T, H, D, ROT,
                      QT, QH, KT, KH, VT, VH, FS, FT, OFFSET, SS, 32, True)
    # Three successors can contribute to the last three owned positions.
    # Pad the small tile to four. It contributes no extra SSMax or tap partials.
    tail = _post_grad(GQ, GK, GV, QK, F1, F2, Log, S, DS, head, block,
                      block * 32 + 32 + tl.arange(0, 4), T, H, D, ROT,
                      QT, QH, KT, KH, VT, VH, FS, FT, OFFSET, SS, 4, False)
    g = main.to(tl.float32)
    y = g + g * tl.load(W + d)[None, :]
    tl.store(DW + block * 4 * width + d, tl.sum(x * g, 0))
    for lag in tl.static_range(1, 4):
        same = tl.load(Ids + t + lag, t + lag < T, -2) == doc
        inner = tl.gather(main, tl.broadcast_to(((i + lag) % 32)[:, None], 32, D), axis=0)
        edge = tl.gather(tail, tl.broadcast_to(((i + lag) % 4)[:, None], 32, D), axis=0)
        other = tl.where(same[:, None], tl.where((i + lag < 32)[:, None], inner, edge).to(tl.float32), 0.)
        y += other * tl.load(W + lag * width + d)[None, :]
        tl.store(DW + (block * 4 + lag) * width + d, tl.sum(x * other, 0))
    q = (y.to(tl.bfloat16).to(tl.float32) / tl.load(Scale)).to(tl.float8e4nv)
    tl.store(Row + idx, q, (t < T)[:, None])
    tl.store(Col + d[:, None] * T + t[None, :], tl.trans(q), (t < T)[None, :])


def fused(gq, gk, gv, qk, f1, f2, log, s, raw, taps, ids, scale, offset, rotary_dim):
    t, heads2, d = qk.shape
    h = heads2 // 2
    assert d in (64, 128) and raw.shape == (t, 3 * h * d)
    assert raw.is_contiguous() and taps.is_contiguous() and ids.is_contiguous()
    assert qk.stride(1) == d and qk.stride(2) == 1 and f1.stride() == f2.stride()
    assert heads2 == 2 * h and taps.shape == (4, 3 * h * d) and ids.shape == (t,)
    assert (s is None and log is None) or (s.is_contiguous() and log.is_contiguous())
    assert gq.stride(2) == gk.stride(2) == gv.stride(2) == 1
    assert gq.dtype == gk.dtype == gv.dtype == torch.bfloat16
    assert gq.shape == gk.shape == gv.shape == (t, h, d)
    blocks = triton.cdiv(t, 32)
    row = torch.empty_like(raw, dtype=torch.float8_e4m3fn)
    col = row.new_empty((3 * h * d, t))
    partial = taps.new_empty((blocks, 4, 3 * h * d))
    ds = taps.new_empty((h, blocks) if s is not None else (1,))
    _fused[(3 * h, blocks)](
        gq, gk, gv, qk, f1, f2, log if s is not None else qk, s if s is not None else qk, ds,
        raw, taps, ids, scale, row, col, partial, t, h, d, rotary_dim,
        gq.stride(0), gq.stride(1), gk.stride(0), gk.stride(1), gv.stride(0), gv.stride(1),
        f1.stride(0), qk.stride(0), offset, s is not None, num_warps=4 if d == 64 else 8)
    return row, col, partial.sum(0), ds.sum(1).to(s.dtype) if s is not None else None
