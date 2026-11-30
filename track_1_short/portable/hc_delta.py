"""n residual streams in their lean form (RTX_HC_DELTA, experiment/hc-delta, docs/hc-delta.md).

n = 2, 3 or 4 streams without mixing (mHC 2512.24880 with H_res = r * I, static H_pre / H_post), written
in a fixed basis: the record's stream C = mean_j X_j, which is the model's x and keeps its code, plus n - 1
deviation streams D_k, bf16 tensors shaped like x, with X_j = C + sum_k B[j, k] D_k. B (basis(n), [n, n-1])
has zero-sum orthogonal columns with B^T B = 2 I; n = 2: B = (1, -1)^T, so D = (X1 - X2) / 2.
  read   normalized weights q (sum 1):        u = C + sum_k a_k D_k with a = B^T q, the sublayer's norm input
  write  per-stream gains w_j = 1 + (B d)_j:   C <- r C + y (the record's write), D_k <- r D_k + d_k y
  merge  the mean readout of the streams is C: every D_k is dropped after the last read (layer
         RTX_HC_DELTA_LAST_LAYER's last sublayer).
r is the record's resid lambda (layer 10: the per-token MUDD factor) and y the record's added term (post-
lambda included; 8m: the MLP plus the parallel MLP). mean(w) = 1 loses nothing: a site's mean write gain
multiplies y, so the record's post-lambda (10a: MUDD's mu[9] row) already learns it. Every site that uses
the residual as a value (caches, the layer-6 skip, the MUDD gates and coefficients) reads C, as the mean
readout would; the x0 / n-gram / MUDD source injections add to all streams alike, so to C only. With d = 0
every D_k stays 0 and the forward is the record's.

Each D_k is carried as (tensor, scale) with D_k = scale * tensor (scale None = 1), so that
  - the first write (D_k = 0 before it) aliases the sublayer output: no pass, no zeros tensor;
  - a scale-only row (4a, 7a, 7m, 9a) multiplies the 0-D scale, not D_k: no pass;
  - a read is x + sum_k (a_k * scale_k) * tensor_k inside the norm's input (one extra tensor read per D_k
    when fused);
  - a write is one scale_add pass per D_k (perf/residual_fusion.py), whose backward forms the scalars'
    gradients as row sums from the same reads; layer 10's write has per-token factors, so it is one plain
    elementwise pass per D_k.
a and d enter as fp32 0-D tensors and a rescaled scale is fp32, so no product of 0-D scalars is rounded to
bf16. (Until the n-stream version, rescale kept the bf16 lambda, so e.g. 4m's write used bf16(r4m * r4a), off by
up to 2^-9 against the C stream's r4m * r4a.)
n = 2 keeps the shapes and ops of the two-stream version (hc_delta_a / hc_delta_d are 1-D, a site's gains a
1-tuple), except that fp32 scale; n > 2 stores them as [sites, n - 1].
"""
import math

import torch
from torch import Tensor

from track_1_short.perf.residual_fusion import scale_add

# Layers 0..10 carry compute sublayers (layer 7 none). The attention sublayers after layer 7 read norm(cache[7]),
# not the residual: they only write.
MAX_LAST_LAYER = 10
STREAMS = (2, 3, 4)


def sublayer_name(sublayer: tuple[int, int]) -> str:
    """(layer, 0 = attention | 1 = MLP) -> '3a' / '3m'."""
    return f"{sublayer[0]}{'am'[sublayer[1]]}"


def effective_last_layer(last_layer: int) -> int:
    """Layer 7 has no compute sublayer, so D spanning layers 0..7 is D spanning 0..6."""
    return 6 if last_layer == 7 else last_layer


def sites(sublayers: tuple, last_layer: int, write_only: tuple = ()) -> tuple[dict, dict]:
    """(reads, writes), each {sublayer: parameter index}, for the compute sublayers in forward order.

    D lives in layers 0..last_layer: every live sublayer but the first and the write-only ones reads it (D = 0
    before the first write), every one but the last writes it (nothing reads D after the last).
    """
    assert 0 <= last_layer <= MAX_LAST_LAYER
    live = [s for s in sublayers if s[0] <= last_layer]
    reads = [s for s in live[1:] if s not in write_only]
    return {s: k for k, s in enumerate(reads)}, {s: k for k, s in enumerate(live[:-1])}


def basis(n: int) -> Tensor:
    """[n, n - 1] fp64: zero-sum orthogonal columns, B^T B = 2 I. n = 2: (1, -1)^T (the two-stream form);
    n = 4: the Sylvester-Hadamard columns without the all-ones one, so every entry is +-1/sqrt(2) and every
    stream enters every D_k; n = 3: the Helmert columns."""
    assert n in STREAMS
    if n == 2:
        return torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    if n == 4:
        h = torch.tensor([[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]], dtype=torch.float64)
        return h / math.sqrt(2)
    helmert = torch.zeros(n, n - 1, dtype=torch.float64)
    for k in range(1, n):
        helmert[:k, k - 1] = 1 / math.sqrt(k * (k + 1))
        helmert[k, k - 1] = -k / math.sqrt(k * (k + 1))
    return math.sqrt(2) * helmert


def read_weights(n: int, favourite: int, a_init: float) -> Tensor:
    """[n] fp64, sum 1: (1 + a_init) on the favourite stream, (1 - a_init) on the others, normalized; a
    favourite / other ratio of (1 + a_init) / (1 - a_init) = 7 at 0.75, hc-streams' 0.7 / 0.1 at any n."""
    q = torch.full((n,), 1 - a_init, dtype=torch.float64)
    q[favourite] = 1 + a_init
    return q / (n - (n - 2) * a_init)


def initial_a(read_sublayers: list[int], a_init: float, n: int = 2) -> Tensor:
    """Read gains from each read's index s in the full sublayer table (0a = 0): its favourite stream is
    (s - 1) mod n, hc-streams' s mod n rotation with the streams relabelled. n = 2: [reads] fp32, +a_init,
    -a_init, ... (B^T q = +-a_init exactly). n > 2: [reads, n - 1] fp32, a = B^T q."""
    if n == 2:
        return torch.tensor([a_init if (s - 1) % 2 == 0 else -a_init for s in read_sublayers], dtype=torch.float32)
    assert -1 < a_init < 1, "n > 2 read init: |a_init| < 1 (positive stream weights)"
    B = basis(n)
    return torch.stack([B.T @ read_weights(n, (s - 1) % n, a_init) for s in read_sublayers]).float()


def site_gains(param: Tensor) -> list[tuple]:
    """One tuple of 0-D gains per site: n = 2 (1-D param) its unbind, as the two-stream version; n > 2
    ([sites, n - 1]) one flat unbind, regrouped."""
    if param.ndim == 1:
        return [(g,) for g in param.unbind(0)]
    flat, width = param.flatten().unbind(0), param.size(1)
    return [flat[k:k + width] for k in range(0, len(flat), width)]


def initial_state(n: int) -> list:
    """All D_k = 0: (None, None) each."""
    return [(None, None)] * (n - 1)


def read(x: Tensor, D: Tensor, s: Tensor | None, a: Tensor) -> Tensor:
    """u = C + a D with D = s * tensor: x + (a s) D, for 0-D a (and s)."""
    return x + (a if s is None else a * s) * D


def write(D: Tensor | None, s: Tensor | None, r: Tensor, d: Tensor, y: Tensor) -> tuple[Tensor, Tensor | None]:
    """D <- r D + d y, as the new (tensor, scale). D None (D = 0): the output itself, scaled by d."""
    if D is None:
        return y, d
    return scale_add(r if s is None else r * s, D, d, y), None


def rescale(s: Tensor | None, r: Tensor) -> Tensor:
    """D <- r D on a scale-only row: only the 0-D scale changes. The scale is kept in fp32 (at least), so its
    product with the next bf16 lambda (the next write's r, or the next row's) is not rounded to bf16."""
    r = r.to(torch.promote_types(r.dtype, torch.float32))
    return r if s is None else s * r


def read_n(x: Tensor, state: list, a: tuple) -> Tensor:
    """u = C + sum_k a_k D_k (state: the D_k as (tensor, scale); a: their 0-D gains). n = 2: read()."""
    for (D, s), ak in zip(state, a):
        x = read(x, D, s, ak)
    return x


def write_n(state: list, r: Tensor, d: tuple, y: Tensor, p: Tensor | None = None) -> list:
    """D_k <- r D_k + d_k p y for every k (p None = 1: y already carries the post-lambda)."""
    return [write(D, s, r, dk if p is None else dk * p, y) for (D, s), dk in zip(state, d)]


def rescale_n(state: list, r: Tensor) -> list:
    """D_k <- r D_k for every k, on the scales."""
    return [(D, rescale(s, r)) for D, s in state]


def write_per_token_n(state: list, f: Tensor, g: Tensor, d: tuple, y: Tensor) -> list:
    """D_k <- f D_k + (d_k g) y with per-token f and g ((B, T, 1): layer 10's MUDD factors), one plain
    elementwise pass per D_k (scale_add takes 0-D scalars only)."""
    out = []
    for (D, s), dk in zip(state, d):
        if D is None:
            out.append((y, dk * g))
        else:
            out.append(((f if s is None else s * f) * D + (dk * g) * y, None))
    return out


def proof_line(n: int, last_layer: int, num_reads: int, num_writes: int, num_params: int, a_init: float,
               d_init: float) -> str:
    return (f"RTX_HC_DELTA=1 streams={n} last_layer={last_layer} reads={num_reads} writes={num_writes} "
            f"params={num_params} init=a+-{a_init:g},d{d_init:g} static")


def report_lines(sublayers: tuple, reads: dict, writes: dict, a: Tensor, d: Tensor) -> list[str]:
    """One line per live sublayer: its read gains a and write gains d ('-' where it has none). n > 2 adds the
    implied per-stream read weights pre = 1/n + B a / 2 (sum 1) and write gains post = 1 + B d (mean 1)."""
    a, d = a.detach().double().cpu(), d.detach().double().cpu()
    live = [s for s in sublayers if s in reads or s in writes]
    if a.ndim == 1:
        a, d = a.tolist(), d.tolist()
        fmt = lambda values, table, s: f"{values[table[s]]:+.4f}" if s in table else "-"
        return [f"HC_DELTA sublayer={sublayer_name(s)} a={fmt(a, reads, s)} d={fmt(d, writes, s)}" for s in live]
    n = a.size(1) + 1
    B = basis(n)
    vec = lambda v, signed: ",".join(f"{x:+.4f}" if signed else f"{x:.4f}" for x in v.tolist())
    lines = []
    for s in live:
        ra = f"a={vec(a[reads[s]], True)} " if s in reads else "a=- "
        wd = f"d={vec(d[writes[s]], True)}" if s in writes else "d=-"
        pre = f" pre={vec(1 / n + B @ a[reads[s]] / 2, False)}" if s in reads else " pre=-"
        post = f" post={vec(1 + B @ d[writes[s]], False)}" if s in writes else " post=-"
        lines.append(f"HC_DELTA sublayer={sublayer_name(s)} {ra}{wd}{pre}{post}")
    return lines
