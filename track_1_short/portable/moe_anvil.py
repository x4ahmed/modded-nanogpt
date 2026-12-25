"""Symmetric Gram and polynomial products for 1024 x 768 expert matrices."""
import torch
import triton
import triton.language as tl

from track_1_short.perf.kernels.anvil_opt import gram_norm_dup, gram_tall

# (tile edge, reduction tile, warps, stages). The benchmark tests full updates.
TILES = {"t64": (64, 64, 4, 3), "t128": (128, 64, 8, 3), "t64k128": (64, 128, 4, 2)}


@triton.jit
def _symmetric(X, Y, C, alpha, beta, B: tl.constexpr, BK: tl.constexpr,
               POLY: tl.constexpr, COPY: tl.constexpr):
    # Fold an (N/2) x (N+1) rectangle onto the lower triangle, diagonal included.
    # N is even (6 or 12). No partial or discarded tiles.
    N: tl.constexpr = 768 // B
    per: tl.constexpr = N * (N + 1) // 2
    pid = tl.program_id(0)
    batch = pid // per
    base = batch * 768 * 768
    depth: tl.constexpr = 768 if POLY else 1024
    src = batch * depth * 768
    i = (pid % per) // (N + 1)
    j = (pid % per) % (N + 1)
    row = tl.where(j <= i, i, N - 1 - i)
    col = tl.where(j <= i, j, N - j)
    m = row * B + tl.arange(0, B)
    n = col * B + tl.arange(0, B)
    acc = tl.zeros((B, B), tl.float32)
    for k in tl.range(0, depth, BK):
        off = k + tl.arange(0, BK)
        if POLY:
            # The input Gram matrix is symmetric, so A @ A.T equals A @ A.
            a = tl.load(X + src + m[:, None] * 768 + off[None, :])
            b = tl.load(X + src + n[:, None] * 768 + off[None, :])
            acc = tl.dot(a, tl.trans(b), acc)
        else:
            # The input is tall. Reduce all 1024 rows to form X.T @ X.
            ia = src + off[:, None] * 768 + m[None, :]
            ib = src + off[:, None] * 768 + n[None, :]
            a = tl.load(X + ia)
            b = tl.load(X + ib)
            acc = tl.dot(tl.trans(a), b, acc)
            if COPY:
                # The first block in each triangular row owns one column strip of X.
                if col == 0:
                    tl.store(C + ia, a)
    out = base + m[:, None] * 768 + n[None, :]
    if POLY:
        acc *= alpha
        acc += tl.load(X + out).to(tl.float32) * beta
    val = acc.to(tl.bfloat16)
    tl.store(Y + out, val)
    if row != col:
        tl.store(Y + base + n[:, None] * 768 + m[None, :], tl.trans(val))


def product(x, out, mode, copy=None, coeffs=None):
    assert x.ndim == 3 and x.shape[1:] == ((768, 768) if coeffs is not None else (1024, 768))
    assert out.shape == (x.shape[0], 768, 768)
    assert copy is None or coeffs is None
    assert x.dtype == out.dtype == torch.bfloat16 and x.is_contiguous() and out.is_contiguous()
    if copy is not None:
        assert copy.shape == x.shape and copy.is_contiguous() and copy.dtype == x.dtype
    b, bk, warps, stages = TILES[mode]
    n = 768 // b
    grid = (x.shape[0] * (n * (n + 1) // 2),)
    alpha, beta = coeffs if coeffs is not None else (0., 0.)
    _symmetric[grid](x, out, copy, alpha, beta, b, bk, coeffs is not None, copy is not None,
                     num_warps=warps, num_stages=stages)


def polar(x, maps, margin, mode):
    """Same normalization, coefficient order, BF16 boundaries and baddbmm as anvil_opt.polar."""
    gram = x.new_empty((x.shape[0], 768, 768))
    # p128 keeps the stock tall Gram kernel, specializing just the square polynomial.
    if mode == "p128":
        gram_tall(x, gram)
    else:
        product(x, gram, mode)
    x, gram, scratch = gram_norm_dup(x, gram, margin)
    poly = torch.empty_like(gram)
    for step, (a, b, c) in enumerate(maps):
        if step:
            if mode == "p128":
                gram_tall(x, gram, copy=scratch)
            else:
                product(x, gram, mode, copy=scratch)
        product(gram, poly, "t128" if mode == "p128" else mode, coeffs=(c, b))
        torch.baddbmm(scratch, x, poly, beta=a, out=scratch)
        x, scratch = scratch, x
    return x
