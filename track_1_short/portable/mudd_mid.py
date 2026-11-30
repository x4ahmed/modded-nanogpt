"""Per-token reads from existing snapshots at middle-layer inputs (RTX_MUDD_MID, experiment/mudd-mid).

At each listed sublayer input in layers 4-9 the norm reads the residual stream x plus per-token amounts of
earlier snapshots: in = norm(x + sum_s c_{s,t} * cache[s]). Read-only: nothing is written into the stream.
norm is F.rms_norm without a weight (model/layers.py), so a common scale cancels: x keeps the fixed weight 1
and c = 0 is exactly the record.

The c's are extra lanes of the post MUDD gate the record already computes at the start of layer 4. The two
gates share mudd_gate_w2 [2, 23, 64] / mudd_gate_b2 [2, 23]; the post gate (index 1) reads only its first
13 rows, so rows 13..22 exist, start at 0 and never get a gradient in the record. With the knob on the post
gate reads 13 + lanes rows; lane k is row 13 + k, linear (no activation, like the record's x0 lanes), in
site-string order (site-major, then the site's sources in listed order). No new parameter.

Sites: comma-separated <layer><a|m>:<src>[+<src>], a = the attention input, m = the MLP input; src 0 =
cache[0] (the layer-0 input), 3 = cache[3], 7 = cache[7]. Legal sites: 4m 5a 5m 6m 8m 9m (8a / 10a read the
shared norm(cache[7]) and its fp8 copy; layer 10 is the MUDD layer); 7 only at 8m and 9m.
"""
import contextlib
import re

import torch
from torch import Tensor

DEFAULT_SITES = "4m:0,5a:0+3,5m:0+3,6m:0,8m:0+3,9m:0+3"
LEGAL_SITES = ("4m", "5a", "5m", "6m", "8m", "9m")
SOURCES = (0, 3, 7)
LATE_SOURCE, LATE_SOURCE_SITES = 7, ("8m", "9m")  # cache[7] exists from layer 8 on
MAX_LANES = 10  # the post gate's unused rows: the pre gate's 23 minus the post gate's 13
_SITE = re.compile(r"(\d+)([am]):(\d+(?:\+\d+)*)")


def site_name(site: tuple[int, int]) -> str:
    """(layer, 0 = attention | 1 = MLP) -> "5a" / "5m"."""
    return f"{site[0]}{'am'[site[1]]}"


def parse_sites(text: str) -> tuple[tuple[tuple[int, int], tuple[int, ...]], ...]:
    """((layer, kind), sources) per site, in string order; AssertionError on anything outside the grammar."""
    sites, seen = [], set()
    for item in text.split(","):
        match = _SITE.fullmatch(item)
        assert match, f"RTX_MUDD_MID_SITES: {item!r} is not <layer><a|m>:<src>[+<src>]"
        name = match.group(1) + match.group(2)
        assert name in LEGAL_SITES, f"RTX_MUDD_MID_SITES: site {name} is not one of {' '.join(LEGAL_SITES)}"
        assert name not in seen, f"RTX_MUDD_MID_SITES: site {name} listed twice"
        seen.add(name)
        sources = tuple(int(s) for s in match.group(3).split("+"))
        assert all(s in SOURCES for s in sources), f"RTX_MUDD_MID_SITES: {name} sources must be in {SOURCES}"
        assert len(set(sources)) == len(sources), f"RTX_MUDD_MID_SITES: {name} lists a source twice"
        assert LATE_SOURCE not in sources or name in LATE_SOURCE_SITES, \
            f"RTX_MUDD_MID_SITES: source {LATE_SOURCE} only at {' '.join(LATE_SOURCE_SITES)}"
        sites.append(((int(match.group(1)), "am".index(match.group(2))), sources))
    assert num_lanes(sites) <= MAX_LANES, f"RTX_MUDD_MID_SITES: {num_lanes(sites)} lanes, at most {MAX_LANES}"
    return tuple(sites)


def num_lanes(sites) -> int:
    return sum(len(sources) for _, sources in sites)


def format_sites(sites) -> str:
    return ",".join(f"{site_name(site)}:{'+'.join(map(str, sources))}" for site, sources in sites)


def proof_line(sites, first_row: int) -> str:
    """The startup line of a RTX_MUDD_MID=1 run."""
    lanes = num_lanes(sites)
    return (f"RTX_MUDD_MID=1 sites={format_sites(sites)} lanes={lanes} gate=post "
            f"rows={first_row}..{first_row + lanes - 1} init=0")


def read(x: Tensor, terms) -> Tensor:
    """x + sum c * src over terms = [(c [.., T, 1], src [.., T, D])], left to right in x's dtype (the record's
    x + x0 * x0_gates[i] form). x itself is not modified."""
    for c, src in terms:
        x = x + c * src
    return x


def lane_stats(c: Tensor, src: Tensor, x: Tensor) -> tuple[Tensor, ...]:
    """(mean, sd, absmax of c over the tokens, rms(c * src) / rms(x)) as 0-D fp32 tensors (diagnostics)."""
    rms = lambda t: t.float().square().mean().sqrt()
    c32 = c.float()
    return c32.mean(), c32.std(correction=0), c32.abs().max(), rms(c * src) / rms(x)


def report_line(site: tuple[int, int], source: int, stats) -> str:
    mean, sd, absmax, mix = (s.item() for s in stats)
    return (f"MUDD_MID site={site_name(site)} src=cache{source} c_mean={mean:+.4g} c_sd={sd:.4g} "
            f"c_absmax={absmax:.4g} mix_ratio={mix:.4g}")


@contextlib.contextmanager
def fused_flex_attention():
    """The port's attention (model/attention.py) through torch.compile'd FlexAttention for an eager forward:
    uncompiled, FlexAttention falls back to a reference path that materialises every [T, T] score."""
    from track_1_short.model import attention
    eager = attention.flex_attention
    attention.flex_attention = torch.compile(eager, dynamic=False)
    try:
        yield
    finally:
        attention.flex_attention = eager
