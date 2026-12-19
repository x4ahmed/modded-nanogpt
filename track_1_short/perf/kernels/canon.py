"""One pass over token/channel tiles per direction. No unfolded window tensor or atomics."""
import torch
import triton
import triton.language as tl


@triton.jit
def _canon(X, W, Ids, DY, Y, Partial, T, D: tl.constexpr, BWD: tl.constexpr,
           BT: tl.constexpr, BD: tl.constexpr):
    tile = tl.program_id(0)
    t = tile * BT + tl.arange(0, BT)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    idx = t[:, None] * D + d[None, :]
    doc = tl.load(Ids + t, t < T, -1)
    x = tl.load(X + idx, t[:, None] < T, 0.).to(tl.float32)
    if BWD:
        g = tl.load(DY + idx, t[:, None] < T, 0.).to(tl.float32)
    else:
        g = x
    y = g + g * tl.load(W + d)[None, :]
    if BWD:
        tl.store(Partial + tile * 4 * D + d, tl.sum(x * g, 0))
    for lag in tl.static_range(1, 4):
        # The transpose uses successors and contracts them with today's x for dW.
        s = t + lag if BWD else t - lag
        valid = (t < T) & (s >= 0) & (s < T)
        same = tl.load(Ids + s, valid, -2) == doc
        src = s[:, None] * D + d[None, :]
        if BWD:
            other = tl.load(DY + src, same[:, None], 0.).to(tl.float32)
            tl.store(Partial + (tile * 4 + lag) * D + d, tl.sum(x * other, 0))
        else:
            other = tl.load(X + src, same[:, None], 0.).to(tl.float32)
        y += other * tl.load(W + lag * D + d)[None, :]
    tl.store(Y + idx, y, t[:, None] < T)


def launch(x, taps, ids, dy):
    t, d = x.shape
    assert x.is_contiguous() and ids.is_contiguous() and ids.shape == (t,)
    assert taps.is_contiguous() and taps.shape == (4, d) and d % 128 == 0
    blocks = triton.cdiv(t, 32)
    out = torch.empty_like(x)
    backward = dy is not None
    dw = taps.new_empty((blocks, 4, d)) if backward else None
    _canon[(blocks, d // 128)](x, taps, ids, dy, out, dw, t, d, backward, 32, 128)
    if backward:
        return out, dw.sum(0)
    return out
