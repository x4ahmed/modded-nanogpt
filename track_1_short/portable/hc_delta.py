"""Two residual streams in their lean form (RTX_HC_DELTA, experiment/hc-delta, docs/hc-delta.md).

n = 2 streams without mixing (mHC 2512.24880 with H_res = r * I, static H_pre / H_post) written as the
record's stream C = (X1 + X2) / 2, which is the model's x and keeps its code, plus one deviation stream
D = (X1 - X2) / 2, a bf16 tensor shaped like x:
  read   H_pre = ((1 + a) / 2, (1 - a) / 2):  u = C + a D, the sublayer's norm input
  write  H_post = (1 + d, 1 - d):             C <- r C + y (the record's write), D <- r D + d y
  merge  the mean readout of the two streams is C: D is dropped before layer RTX_HC_DELTA_LAST_LAYER + 1.
r is the record's resid lambda and y the record's added term (post-lambda included). Every site that uses
the residual as a value (caches, the layer-6 skip, the MUDD gates) reads C, as the mean readout would; the
x0 / n-gram injections add to both streams alike, so to C only. With d = 0, D stays 0 and the forward is
the record's.

D is carried as (tensor, scale) with D = scale * tensor (scale None = 1), so that
  - the first write (D = 0 before it) aliases the sublayer output: no pass, no zeros tensor;
  - a scale-only row (4a) multiplies the 0-D scale, not D: no pass;
  - a read is x + (a * scale) * tensor inside the norm's input (one extra tensor read when fused);
  - a write is one scale_add pass (perf/residual_fusion.py), whose backward forms the scalars' gradients
    as row sums from the same reads.
a and d enter as fp32 0-D tensors, so their products with the bf16 resid lambdas are not rounded to bf16.
"""
import torch
from torch import Tensor

from track_1_short.perf.residual_fusion import scale_add

# Layer 7 has no compute sublayer; from layer 8 on the attention reads norm(cache[7]), and layers 8 (the
# parallel MLP) and 10 (per-token MUDD lambdas) have writes this form does not define.
MAX_LAST_LAYER = 6


def sublayer_name(sublayer: tuple[int, int]) -> str:
    """(layer, 0 = attention | 1 = MLP) -> '3a' / '3m'."""
    return f"{sublayer[0]}{'am'[sublayer[1]]}"


def sites(sublayers: tuple, last_layer: int) -> tuple[dict, dict]:
    """(reads, writes), each {sublayer: parameter index}, for the compute sublayers in forward order.

    D lives in layers 0..last_layer: every live sublayer but the first reads it (D = 0 before the first
    write), every one but the last writes it (nothing reads D after the last).
    """
    assert 0 <= last_layer <= MAX_LAST_LAYER
    live = [s for s in sublayers if s[0] <= last_layer]
    return {s: k for k, s in enumerate(live[1:])}, {s: k for k, s in enumerate(live[:-1])}


def initial_a(count: int, a_init: float) -> Tensor:
    """[count] fp32: +a_init, -a_init, +a_init, ... (adjacent reads see opposite stream mixes)."""
    return torch.tensor([a_init if k % 2 == 0 else -a_init for k in range(count)], dtype=torch.float32)


def read(x: Tensor, D: Tensor, s: Tensor | None, a: Tensor) -> Tensor:
    """u = C + a D with D = s * tensor: x + (a s) D, for 0-D a (and s)."""
    return x + (a if s is None else a * s) * D


def write(D: Tensor | None, s: Tensor | None, r: Tensor, d: Tensor, y: Tensor) -> tuple[Tensor, Tensor | None]:
    """D <- r D + d y, as the new (tensor, scale). D None (D = 0): the output itself, scaled by d."""
    if D is None:
        return y, d
    return scale_add(r if s is None else r * s, D, d, y), None


def rescale(s: Tensor | None, r: Tensor) -> Tensor:
    """D <- r D on a scale-only row: only the 0-D scale changes."""
    return r if s is None else s * r


def proof_line(last_layer: int, num_reads: int, num_writes: int, num_params: int, a_init: float, d_init: float) -> str:
    return (f"RTX_HC_DELTA=1 last_layer={last_layer} reads={num_reads} writes={num_writes} params={num_params} "
            f"init=a+-{a_init:g},d{d_init:g} static")


def report_lines(sublayers: tuple, reads: dict, writes: dict, a: Tensor, d: Tensor) -> list[str]:
    """One line per live sublayer: its read gain a and write gain d ('-' where it has none)."""
    a, d = a.detach().float().cpu().tolist(), d.detach().float().cpu().tolist()
    live = [s for s in sublayers if s in reads or s in writes]
    fmt = lambda values, table, s: f"{values[table[s]]:+.4f}" if s in table else "-"
    return [f"HC_DELTA sublayer={sublayer_name(s)} a={fmt(a, reads, s)} d={fmt(d, writes, s)}" for s in live]
