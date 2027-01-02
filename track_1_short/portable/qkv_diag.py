"""How far Q, K and V of each attention layer can be computed from one another: RTX_QKV_DIAG=1 (default off;
docs/qkv-share-466.md). Diagnostic only: it trains nothing and changes no training computation.

The idea under test: a layer keeps some projections (the source) and gets another stream (the target) from them
through a cheap map plus a small learned correction read from x, so the target's own projection goes away; or
several streams share one low-rank code z = P x. All streams are linear in the same normed attention input x
(q = Wq x, k = Wk x, v = Wv x, before QK-norm, rotary and the value embeddings), so every linear question has an
exact answer from the layer's weights and the second moment of its input, S = E[x x^T]:

- Capture. The validation forward (the compiled bf16 eval branch of attention.py; the training graph never sees it)
  adds x^T x of every attention layer's input into an fp64 buffer, counts the tokens, and keeps a strided sample of
  the input rows (the last forward's). Knob off: the buffers stay None and the eval branch is the base one.
- Points. Step 0 and every stage end (RTX_QKV_DIAG_STEPS), off the clock, on the first RTX_QKV_DIAG_BATCHES
  validation chunks; then the final model on the same chunks and, held out, fitted on the rest of the validation
  set. Every point saves its second moments, weights and input sample (.pt) for offline analysis.
- Pairs source>target: the six single ones (k>v ...), and each target from both other streams (qk>v, qv>k, kv>q).
  Per pair, the share of the target's energy tr(B S B^T) left unexplained (0 = computable from the source): the tie
  B = A, one scale per head, one per channel (the "weighted" merge), a map per head (cheap), a full map over the
  layer (as costly as the projection: it is near 0 whenever the source has full rank, so it is a ceiling, not a
  finding), the best head-to-head assignment, and the map per head plus a rank-r correction read from x.
- Controls. (1) The target's own rank-r factorization at the same multiply-adds as map + correction: a merge pays
  only if it beats that. (2) A random source with the real source's output covariance but random input directions:
  independent streams of the same input already explain a share by chance (a head of width d reads d of the dim
  input directions); learned redundancy is what exceeds it.
- Shared code: each stack of streams (qk, kv, qv, qkv) as one rank-r factorization.
- Shared input: layers whose inputs are identical (on this model every attention layer after layer 7: 8 and 10 read
  the same norm(cache[7])) get the cross-layer pairs (source in one layer, target in the other).
- Sensitivity proxies: for V targets the error as seen through the output projection (heads summed independently);
  for Q and K targets the per-token, per-head cosine on the input sample (QK-norm removes the scale, rotary rotates
  both alike, so this is the angle attention sees; the long layers' key offset is ignored).
- Merge test, after the final validation and the recorded result: the fitted weights of a merged layer (folded into
  one matrix: what the merged layer computes, without retraining) are written into the banks, the validation loss on
  the diagnostic chunks is compared with the unchanged model's on the same chunks, and the banks are restored. Every
  merged variant has an equal-cost own-factorization variant. Checks: a full-rank fit through the same factorization
  must change nothing, and the restored model must reproduce the base losses, both within the eval's own
  run-to-run difference. This measures the trained model's redundancy; a merged model trained from scratch could land
  lower or higher.
"""
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch

STREAMS = ("q", "k", "v")
SINGLE = (("k", "v"), ("v", "k"), ("q", "k"), ("k", "q"), ("q", "v"), ("v", "q"))   # (source, target)
COMBINED = (("qk", "v"), ("qv", "k"), ("kv", "q"))   # the target from both other streams
PAIRS = SINGLE + COMBINED
STACKS = ("qk", "kv", "qv", "qkv")   # streams sharing one low-rank code z = P x
MAPS = ("tie", "scalar", "diag", "head", "layer")
RANKS = (0, 8, 16, 32, 64, 128, 256)
TOLERANCES = (0.01, 0.001)   # unexplained energy shares the rank tables report
CAPTURE_CHUNK_ROWS = 16384   # rows per fp32 x^T x product in the capture, summed in fp64 (16 per 262,144-token chunk)
SAMPLE_ROWS = 8192           # input rows kept per layer (strided over the forward's chunk)
CONTROL_DRAWS = 2
CONTROL_SEED = 20270102
PINV_RTOL = 1e-12
ALT_ITERS = 100              # at most this many alternating least-squares rounds of the joint map + correction fit
ALT_MIN_ITERS = 5
ALT_TOL = 1e-7               # ... stopping once a round removes less than this share of the target's energy
POWER_STEPS = 2              # block power steps per round for the correction's directions
SURGERY_ALL_RANKS = (0, 32, 128)    # merged pairs, every attention layer at once
SURGERY_LAYER_RANKS = (0, 64)       # single pairs, one layer at a time
SURGERY_STACK_RANKS = (128, 256)    # shared codes kv and qkv, every layer
SURGERY_STACKS = ("kv", "qkv")
SURGERY_CROSS = (("k", "k"), ("v", "v"), ("q", "q"))   # shared-input layers: the same stream from the other layer
SURGERY_CROSS_RANKS = (0, 64)
SURGERY_MODES = ("full", "quick", "off")
KEEP_RANKS = tuple(sorted(set(SURGERY_ALL_RANKS) | set(SURGERY_LAYER_RANKS)))
assert set(KEEP_RANKS) <= set(RANKS)


# ---------------------------------------------------------------------------------------------------------------
# Capture (runs inside the compiled validation forward)

def attach(attn_modules, dim, device):
    """Fill each attention module's capture buffers (CausalSelfAttention registers them as None, non-persistent:
    never in state_dict), which its eval branch then writes. Before torch.compile."""
    for module in attn_modules:
        for name in ("qkv_sigma", "qkv_count", "qkv_sample"):
            if name not in module._buffers or getattr(module, name) is not None:
                raise AssertionError("[qkv-diag] the attention module has no empty capture buffers")
        module.qkv_sigma = torch.zeros(dim, dim, dtype=torch.float64, device=device)
        module.qkv_count = torch.zeros((), dtype=torch.float64, device=device)
        module.qkv_sample = torch.zeros(SAMPLE_ROWS, dim, dtype=torch.bfloat16, device=device)


def accumulate(x2d, sigma, count, sample):
    """sigma += x^T x over the rows of x2d ([T, dim], bf16 in the model): fp32 products of at most
    CAPTURE_CHUNK_ROWS rows (bf16 values multiply exactly in fp32 and TF32), summed in fp64; count += T; sample =
    every (T // SAMPLE_ROWS)-th row (this forward's)."""
    rows = x2d.shape[0]
    for lo in range(0, rows, CAPTURE_CHUNK_ROWS):
        part = x2d[lo:lo + CAPTURE_CHUNK_ROWS].float()
        sigma.add_((part.mT @ part).double())
    count.add_(rows)
    stride = max(1, rows // sample.shape[0])
    take = min(sample.shape[0], (rows + stride - 1) // stride)
    sample[:take].copy_(x2d[::stride][:take])


# ---------------------------------------------------------------------------------------------------------------
# Bank layout

@dataclass(frozen=True)
class LayerShape:
    layer: int
    slot: int      # position in ATTN_BANK_ORDER
    heads: int
    qk_dim: int
    v_dim: int
    dim: int

    def width(self, streams: str) -> int:
        """Per-head width of one stream or of a stack of streams ('qk', 'qkv', ...)."""
        return sum(self.v_dim if c == "v" else self.qk_dim for c in streams)

    def rows(self, streams: str) -> int:
        return self.heads * self.width(streams)

    def qkv_macs(self) -> int:
        """Forward multiply-adds per token of the layer's whole packed Q/K/V projection."""
        return self.rows("qkv") * self.dim


def stream_views(qk_bank, vo_bank, shape: LayerShape, head_dim: int):
    """Views of one layer's rows in the banks: q, k, v writable, each [heads, width, dim], and o [heads, dim, v_dim]
    (the output projection's columns per head). Mirrors GPT._attn_weights: slot j of qk_bank holds its Q heads, then
    its K heads, head_dim rows each, of which a narrow layer reads the leading qk_dim; vo_bank matrix 2j is its V,
    head_dim rows per head (the leading v_dim read), 2j + 1 its O, head_dim columns per head."""
    H, dim = shape.heads, qk_bank.shape[-1]
    heads = qk_bank.view(-1, head_dim, dim)
    first = 2 * H * shape.slot
    return {
        "q": heads[first:first + H, :shape.qk_dim],
        "k": heads[first + H:first + 2 * H, :shape.qk_dim],
        "v": vo_bank[2 * shape.slot].view(H, head_dim, dim)[:, :shape.v_dim],
        "o": vo_bank[2 * shape.slot + 1].view(dim, H, head_dim)[:, :, :shape.v_dim].permute(1, 0, 2),
    }


def layer_weights(views):
    """(qk_w, v_w) as GPT._attn_weights returns them, from stream_views (the layout check compares them)."""
    dim = views["q"].shape[-1]
    qk_w = torch.cat((views["q"].reshape(-1, dim), views["k"].reshape(-1, dim)))
    return qk_w, views["v"].reshape(-1, dim)


def stack(weights, streams: str):
    """The streams' rows side by side per head: [heads, sum of widths, dim]."""
    return torch.cat([weights[c] for c in streams], dim=1)


# ---------------------------------------------------------------------------------------------------------------
# Linear algebra (fp64; stream weights [heads, width, dim], S [dim, dim])

def quad(a, s, b):
    """a S b^T (batched over leading dims)."""
    return a @ s @ b.mT


def head_energy(w, s):
    """tr(w_h S w_h^T) per head: the stream's mean squared norm per token, by head."""
    return ((w @ s) * w).sum(dim=(-2, -1))


def energy(w, s) -> float:
    return float(head_energy(w, s).sum())


def _pinv(m):
    return torch.linalg.pinv(m, rtol=PINV_RTOL, hermitian=True)


def fit(a, b, s, kind):
    """The residual b - f(a) of the least-squares map of the given kind in the metric S, [heads, d_t, dim]; None if
    the kind needs equal widths and they differ."""
    heads, ds, dim = a.shape
    dt = b.shape[1]
    tiny = torch.finfo(torch.float64).tiny
    if kind in ("tie", "scalar", "diag") and ds != dt:
        return None
    if kind == "tie":
        return b - a
    if kind == "scalar":
        alpha = ((b @ s) * a).sum(dim=(1, 2)) / head_energy(a, s).clamp_min(tiny)
        return b - alpha[:, None, None] * a
    if kind == "diag":
        alpha = ((b @ s) * a).sum(-1) / ((a @ s) * a).sum(-1).clamp_min(tiny)
        return b - alpha[..., None] * a
    if kind == "head":
        m = quad(b, s, a) @ _pinv(quad(a, s, a))
        return b - m @ a
    if kind == "layer":
        af, bf = a.reshape(-1, dim), b.reshape(-1, dim)
        m = quad(bf, s, af) @ _pinv(quad(af, s, af))
        return (bf - m @ af).view(heads, dt, dim)
    raise ValueError(f"unknown map {kind!r}")


def spectrum(d, s):
    """Eigenvalues (descending, >= 0) and eigenvectors of the output covariance D S D^T over the flattened rows: the
    energy a rank-r correction read from x can remove is the sum of the leading r eigenvalues."""
    df = d.reshape(-1, d.shape[-1])
    vals, vecs = torch.linalg.eigh(quad(df, s, df))
    return vals.flip(0).clamp_min(0), vecs.flip(1)


def correct(d, vecs, rank):
    """What is left of D after its best rank-r part read from x: D - U_r U_r^T D (rank None: all of it)."""
    df = d.reshape(-1, d.shape[-1])
    u = vecs if rank is None else vecs[:, :rank]
    return (df - u @ (u.mT @ df)).view_as(d)


def tail_share(vals, total, rank) -> float:
    return float(vals[rank:].sum()) / total if total > 0 else 0.0


def rank_for(vals, total, tol) -> int:
    """The smallest rank r whose correction leaves at most tol of the target's energy."""
    tails = vals.flip(0).cumsum(0).flip(0)  # tails[r] = sum of vals[r:]
    ok = torch.nonzero(tails <= tol * total)
    return int(ok[0]) if len(ok) else len(vals)


def _top_vectors(d, s, rank, start=None):
    """An orthonormal basis of the leading rank-r output directions of D S D^T: exact (eigh) without a start, else
    POWER_STEPS block power steps from it."""
    df = d.reshape(-1, d.shape[-1])
    c = quad(df, s, df)
    if start is None:
        return torch.linalg.eigh(c)[1].flip(1)[:, :rank]
    u = start
    for _ in range(POWER_STEPS):
        u = torch.linalg.qr(c @ u).Q
    return u


@dataclass
class Corrected:
    """A merged layer's fit: residual b - M a - L [heads, d_t, dim], its unexplained share on the fit tokens, the
    correction's output directions u ([rows, rank] or None) and the map's residual d = b - M a it corrects."""
    resid: torch.Tensor
    share: float
    u: torch.Tensor | None
    d: torch.Tensor


def fit_corrected(a, b, s, rank, iters=ALT_ITERS, warm: Corrected | None = None) -> Corrected:
    """Map per head and rank-r correction read from x, fitted jointly. The best of each given the other cannot be
    written down at once (each head's map sees only its own source head; the correction is shared by the layer), so:
    alternating least squares, the map on what the correction leaves, then the correction on what the map leaves
    (block power steps, exact in the last round; at most ALT_ITERS rounds, fewer once converged). Start: a lower-rank
    fit `warm`, its directions kept and the best new ones of its residual added (so rank r never does worse than it),
    else the sequential fit (the map first, then the exact rank-r correction of what it leaves). Every iterate is a
    feasible merged layer; the best one seen is kept. Rank None or >= the target's rows: the full correction, through
    the same factorization (its residual is rounding only)."""
    heads, _, dim = a.shape
    n = heads * b.shape[1]
    total = energy(b, s)
    g = s @ a.mT @ _pinv(quad(a, s, a))  # [heads, dim, ds]: the map M_h = T_h g_h fits target rows T to the source

    def resid_after_map(l):
        return b - ((b - l) @ g) @ a     # b - M a, with M fitted to b - l

    if rank is None or rank >= n:
        d = resid_after_map(torch.zeros_like(b))
        u = _top_vectors(d, s, n)
        r = (d.reshape(n, dim) - u @ (u.mT @ d.reshape(n, dim))).view_as(b)
        return Corrected(r, energy(r, s) / total, u, d)
    if warm is None or warm.u is None:
        d = resid_after_map(torch.zeros_like(b)) if warm is None else warm.d
        if rank == 0:
            return Corrected(d, energy(d, s) / total, None, d)
        u = _top_vectors(d, s, rank)
    else:
        d = warm.d
        extra = _top_vectors(warm.resid, s, rank - warm.u.shape[1])
        u = torch.linalg.qr(torch.cat((warm.u, extra), dim=1)).Q
    best, prev, last = None, math.inf, False
    for it in range(iters + 1):
        l = (u @ (u.mT @ d.reshape(n, dim))).view_as(b)
        r = d - l
        share = energy(r, s) / total
        if best is None or share < best.share:
            best = Corrected(r, share, u, d)
        if last or it == iters:
            break
        # Converged (a round gained less than ALT_TOL of the target's energy): one exact round, then stop.
        last = it >= ALT_MIN_ITERS and prev - share < ALT_TOL
        prev = share
        d = resid_after_map(l)
        u = _top_vectors(d, s, rank, None if last or it == iters - 1 else u)
    return best


def fit_ladder(a, b, s, ranks, iters=ALT_ITERS) -> dict:
    """fit_corrected at each rank, in increasing order, each started from the previous one (never worse)."""
    out, prev = {}, None
    for r in sorted(ranks):
        out[r] = prev = fit_corrected(a, b, s, r, iters, warm=prev)
    return out


def merged_weights(a, b, s, rank):
    """The target rows a merged layer computes: the jointly fitted map per head from the source plus the rank-r
    correction, folded into one [heads, d_t, dim] matrix (rank None: full rank)."""
    if rank is None:
        return b - fit_corrected(a, b, s, None).resid
    ladder = fit_ladder(a, b, s, sorted({r for r in RANKS if r < rank} | {rank}))
    return b - ladder[rank].resid


def self_weights(b, s, rank, spec=None):
    """The target as its own best rank-r factorization in the metric S."""
    _, vecs = spectrum(b, s) if spec is None else spec
    return b - correct(b, vecs, rank)


def cross_head(a, b, s):
    """Unexplained share of each target head from each single source head alone, [H_t, H_s] (fitted and scored on S):
    1 - tr(C G^+ C^T) / tr(B_t S B_t^T) with C = B_t S A_s^T, G = A_s S A_s^T."""
    c = b[:, None] @ s @ a[None].mT
    g = _pinv(quad(a, s, a))
    explained = ((c @ g[None]) * c).sum(dim=(-2, -1))
    return 1 - explained / head_energy(b, s)[:, None]


def best_assignment(unexplained, weights):
    """The source head for each target head (a permutation) that leaves the least target energy unexplained:
    (permutation, its unexplained share). Exhaustive up to 8 heads, greedy above."""
    u = unexplained.tolist()
    w = weights.tolist()
    heads = len(u)
    if heads <= 8:
        perm = min(itertools.permutations(range(heads)), key=lambda p: sum(u[t][p[t]] * w[t] for t in range(heads)))
    else:
        free, perm = set(range(heads)), []
        for t in range(heads):
            j = min(free, key=lambda j: u[t][j])
            perm.append(j)
            free.discard(j)
    return list(perm), sum(u[t][perm[t]] * w[t] for t in range(heads)) / sum(w)


def random_like(a, s, gen):
    """A control source: per head the same output covariance as a (A_h S A_h^T) but random input directions. With
    A_h S^(1/2) = U diag(sv) V^T, the control is U diag(sv) R^T S^(-1/2), R a random orthonormal [dim, d_s]."""
    vals, vecs = torch.linalg.eigh(s)
    vals = vals.clamp_min(float(vals.max()) * 1e-12)
    half = (vecs * vals.sqrt()) @ vecs.mT
    inv_half = (vecs * vals.rsqrt()) @ vecs.mT
    heads, ds, dim = a.shape
    out = []
    for h in range(heads):
        u, sv, _ = torch.linalg.svd(a[h] @ half, full_matrices=False)
        r = torch.linalg.qr(torch.randn(dim, ds, generator=gen, dtype=a.dtype, device=a.device)).Q
        out.append((u * sv) @ r.mT @ inv_half)
    return torch.stack(out)


# ---------------------------------------------------------------------------------------------------------------
# Costs (forward multiply-adds per token; the backward scales alike)

def map_macs(heads, ds, dt, kind="head"):
    return {"tie": 0, "scalar": heads * dt, "diag": heads * dt, "head": heads * ds * dt,
            "layer": heads * ds * heads * dt}[kind]


def lowrank_macs(dim, rows, rank):
    """x -> rank -> rows."""
    r = rows if rank is None else min(rank, rows)
    return r * dim + r * rows


def macs(shape: LayerShape, target: str, rank=None, source=None, kind="head") -> int:
    """The target stream of one layer: its own projection (rank and source None), its own rank-r factorization
    (source None), or the source through `kind` plus a rank-r correction. The source's projection is not counted: the
    layer computes it anyway."""
    rows = shape.rows(target)
    if rank is None and source is None:
        return rows * shape.dim
    if source is None:
        return lowrank_macs(shape.dim, rows, rank)
    return map_macs(shape.heads, shape.width(source), shape.width(target), kind) + lowrank_macs(shape.dim, rows, rank)


def equal_cost_rank(dim, heads, ds, dt, rank) -> int:
    """The target's own factorization rank that costs what a map per head (d_s -> d_t) plus a rank-r correction does."""
    rows = heads * dt
    return min(rows, rank + math.ceil(map_macs(heads, ds, dt) / (dim + rows)))


# ---------------------------------------------------------------------------------------------------------------
# Reports

def _own_at(b, spec, total_fit, s_eval, total_eval, rank):
    vals, vecs = spec
    return tail_share(vals, total_fit, rank), energy(correct(b, vecs, rank), s_eval) / total_eval


def pair_report(a, b, s_fit, s_eval, keep=None, joint=True, o=None, own=None, seed=None, single=True):
    """Source a -> target b: unexplained shares per map (fit on s_fit, scored on s_fit and s_eval), per head, the
    energy-weighted cosine per head (equal widths), the head-to-head table and best assignment, and the map
    per head plus a rank-r correction: jointly fitted (joint) or sequential (exact and fast; an upper bound on the
    joint share). Controls: the target's own factorization at the same cost (own: its spectrum on s_fit), and a random
    source with a's output covariance (seed: CONTROL_DRAWS draws, sequential, fit tokens; compare corrected_seq_fit).
    o ([heads, dim, d_t]): the V target's errors through the output projection. keep: rank -> None, filled with the
    merged target rows b - resid (fp64). single=False (a source of two streams side by side): no tie, scales, cosine
    or head-to-head table, which compare rows one to one."""
    heads, ds, dim = a.shape
    dt = b.shape[1]
    b_fit, b_eval = energy(b, s_fit), energy(b, s_eval)
    out = {"maps": {}}
    for kind in MAPS:
        d = fit(a, b, s_fit, kind) if single or kind in ("head", "layer") else None
        out["maps"][kind] = None if d is None else {"fit": energy(d, s_fit) / b_fit, "eval": energy(d, s_eval) / b_eval}
    if single and ds == dt:
        cross = ((b @ s_eval) * a).sum(dim=(1, 2))
        out["cos"] = (cross / (head_energy(a, s_eval) * head_energy(b, s_eval)).sqrt()).tolist()
    d = fit(a, b, s_fit, "head")
    out["head_by_head"] = (head_energy(d, s_eval) / head_energy(b, s_eval)).tolist()
    if single:
        table = cross_head(a, b, s_fit)
        perm, share = best_assignment(table, head_energy(b, s_fit))
        out["cross_head"] = {"unexplained": table.tolist(), "best_perm": perm, "best": share,
                             "identity": out["maps"]["head"]["fit"]}
    vals, vecs = spectrum(d, s_fit)
    out["ranks"] = list(RANKS)
    out["corrected_seq_fit"] = [tail_share(vals, b_fit, r) for r in RANKS]
    out["rank_for_seq"] = {str(t): rank_for(vals, b_fit, t) for t in TOLERANCES}
    out["corrected_method"] = "joint" if joint else "sequential"
    if joint:
        ladder = fit_ladder(a, b, s_fit, RANKS)
        resid = {r: ladder[r].resid for r in RANKS}
        out["corrected_fit"] = [ladder[r].share for r in RANKS]
    else:
        resid = {r: correct(d, vecs, r) for r in RANKS}
        out["corrected_fit"] = list(out["corrected_seq_fit"])
    out["corrected_eval"] = [energy(resid[r], s_eval) / b_eval for r in RANKS]
    if own is not None:
        eq = [equal_cost_rank(dim, heads, ds, dt, r) for r in RANKS]
        pairs = [_own_at(b, own, b_fit, s_eval, b_eval, r) for r in eq]
        out["own_equal_cost"] = {"ranks": eq, "fit": [p[0] for p in pairs], "eval": [p[1] for p in pairs]}
    if seed is not None:
        gen = torch.Generator(device=a.device).manual_seed(seed)
        maps = {k: [] for k in ("scalar", "diag", "head", "layer")}
        corr = []
        for _ in range(CONTROL_DRAWS):
            ctrl = random_like(a, s_fit, gen)
            for kind in maps:
                dc = fit(ctrl, b, s_fit, kind) if single or kind in ("head", "layer") else None
                maps[kind].append(None if dc is None else energy(dc, s_fit) / b_fit)
            cvals, _ = spectrum(fit(ctrl, b, s_fit, "head"), s_fit)
            corr.append([tail_share(cvals, b_fit, r) for r in RANKS])
        out["control"] = {"draws": CONTROL_DRAWS,
                          "maps": {k: (None if v[0] is None else sum(v) / len(v)) for k, v in maps.items()},
                          "corrected_seq_fit": [sum(c[i] for c in corr) / len(corr) for i in range(len(RANKS))]}
    if o is not None:
        o_eval = energy(o @ b, s_eval)
        out["o_weighted"] = {"head": energy(o @ d, s_eval) / o_eval,
                             "corrected_eval": [energy(o @ resid[r], s_eval) / o_eval for r in RANKS]}
    if keep is not None:
        for r in keep:
            keep[r] = b - resid[r]
    return out


def self_report(b, s_fit, s_eval, spec=None):
    """The target alone: the share left by its own best rank-r factorization (exact: an eigen decomposition)."""
    b_fit, b_eval = energy(b, s_fit), energy(b, s_eval)
    vals, vecs = spectrum(b, s_fit) if spec is None else spec
    return {"ranks": list(RANKS), "lowrank_fit": [tail_share(vals, b_fit, r) for r in RANKS],
            "lowrank_eval": [energy(correct(b, vecs, r), s_eval) / b_eval for r in RANKS],
            "rank_for": {str(t): rank_for(vals, b_fit, t) for t in TOLERANCES},
            "participation": float(vals.sum() ** 2 / (vals ** 2).sum()) if float(vals.sum()) > 0 else 0.0}


def layer_report(weights, shape: LayerShape, s_fit, s_eval, keep=None, joint=True, seed=0):
    """Everything above for one layer; weights: stream -> fp64 on the device of S (q, k, v [heads, width, dim]; o
    [heads, dim, v_dim]). keep: (source, target) -> {rank: None}, filled by pair_report."""
    keep = keep or {}
    own = {t: spectrum(weights[t], s_fit) for t in STREAMS}
    stacks = {}
    for st in STACKS:
        rows = shape.rows(st)
        rep = self_report(stack(weights, st), s_fit, s_eval)
        rep["direct_macs"] = rows * shape.dim
        rep["break_even_rank"] = rows * shape.dim // (shape.dim + rows)
        stacks[st] = rep
    pairs = {}
    for i, (src, tgt) in enumerate(PAIRS):
        pairs[f"{src}>{tgt}"] = pair_report(
            stack(weights, src), weights[tgt], s_fit, s_eval, keep.get((src, tgt)), joint,
            o=weights["o"] if tgt == "v" else None, own=own[tgt], seed=seed + i, single=len(src) == 1)
    return {
        "shape": {"heads": shape.heads, "qk_dim": shape.qk_dim, "v_dim": shape.v_dim, "dim": shape.dim,
                  "qkv_macs": shape.qkv_macs()},
        "energy": {t: energy(weights[t], s_eval) for t in STREAMS},
        "self": {t: self_report(weights[t], s_fit, s_eval, own[t]) for t in STREAMS},
        "stacks": stacks,
        "pairs": pairs,
    }


def token_cos(x, b, new):
    """Mean over the sample's tokens (its filled rows) and the heads of cos(b_h x, new_h x): the angle QK-norm and
    rotary leave."""
    x = x[x.abs().sum(-1) > 0]
    t, m = torch.einsum("nd,hwd->nhw", x, b), torch.einsum("nd,hwd->nhw", x, new)
    return float(torch.nn.functional.cosine_similarity(t, m, dim=-1).mean())


def shared_input_groups(sums, tol=1e-4):
    """Layers whose second moments are identical (the same input): groups of two or more, in layer order. The
    compiled kernels sum the same input in different orders (layers 8 and 10 differed by 6e-6 of the largest entry in
    the 2027-01-02 run, which a 1e-9 tolerance missed); different inputs differ at order one."""
    layers = sorted(sums)
    groups, used = [], set()
    for i, a in enumerate(layers):
        if a in used:
            continue
        sa = sums[a][0] / sums[a][1]
        group = [a] + [b for b in layers[i + 1:] if b not in used and sums[b][1] == sums[a][1]
                       and float((sums[b][0] / sums[b][1] - sa).abs().max()) <= tol * float(sa.abs().max())]
        if len(group) > 1:
            groups.append(group)
            used.update(group)
    return groups


# ---------------------------------------------------------------------------------------------------------------
# Merge test plan

@dataclass(frozen=True)
class Variant:
    name: str
    kind: str                  # check | pair | own | stack | cross
    target: str                # the stream (stack: the streams) written
    layers: tuple              # the layers written
    rank: int | None
    source: str | None = None
    match: str | None = None   # own: cost-matched to match>target at `rank` (per layer)
    source_layer: int | None = None   # cross: the layer the source comes from
    twin: str | None = None    # pair: the name of its cost-matched own variant


def surgery_plan(mode: str, shapes: tuple) -> list:
    """The merge test's variants (the cross-layer ones are added once the shared-input layers are known)."""
    if mode not in SURGERY_MODES:
        raise ValueError(f"RTX_QKV_DIAG_SURGERY must be one of {SURGERY_MODES}, got {mode!r}")
    if mode == "off":
        return []
    layers = tuple(s.layer for s in shapes)
    plan = [Variant("check_k>v_full", "check", "v", layers, None, "k")]
    if mode == "quick":
        return plan + [Variant("k>v_all_r0", "pair", "v", layers, 0, "k"),
                       Variant("k>v_all_r128", "pair", "v", layers, 128, "k"),
                       Variant("own_v_as_k>v_r0", "own", "v", layers, 0, match="k")]
    twins = {}   # (target, per-layer own ranks) -> own variant name: pairs of equal widths share one
    for src, tgt in PAIRS:
        for r in SURGERY_ALL_RANKS:
            key = (tgt, tuple(equal_cost_rank(s.dim, s.heads, s.width(src), s.width(tgt), r) for s in shapes))
            if key not in twins:
                twins[key] = f"own_{tgt}_as_{src}>{tgt}_r{r}"
                plan.append(Variant(twins[key], "own", tgt, layers, r, match=src))
            plan.append(Variant(f"{src}>{tgt}_all_r{r}", "pair", tgt, layers, r, src, twin=twins[key]))
    for st in SURGERY_STACKS:
        plan += [Variant(f"shared_{st}_all_r{r}", "stack", st, layers, r) for r in SURGERY_STACK_RANKS]
    for src, tgt in SINGLE:
        for layer in layers:
            plan += [Variant(f"{src}>{tgt}_L{layer}_r{r}", "pair", tgt, (layer,), r, src) for r in SURGERY_LAYER_RANKS]
    return plan


def cross_variants(groups) -> list:
    out = []
    for group in groups:
        for a, b in itertools.permutations(group, 2):
            for src, tgt in SURGERY_CROSS:
                out += [Variant(f"L{a}{src}>L{b}{tgt}_r{r}", "cross", tgt, (b,), r, src, source_layer=a)
                        for r in SURGERY_CROSS_RANKS]
    return out


def parse_points(spec: str, boundaries, total_steps: int) -> tuple:
    """The mid-run steps: 'stages' = step 0 and every stage end before the last; 'final' = none; or a comma list.
    Only steps before total_steps count (the final model is always measured)."""
    if spec == "stages":
        steps = [0, *(end for _, end in boundaries[:-1])]
    elif spec == "final":
        steps = []
    else:
        steps = [int(s) for s in spec.split(",") if s.strip()]
    return tuple(sorted({s for s in steps if 0 <= s < total_steps}))


# ---------------------------------------------------------------------------------------------------------------
# Driver

class QkvDiag:
    """Owns the capture buffers, the diagnostic chunks and the output of one trial at a time."""

    def __init__(self, modules: dict, shapes: tuple, head_dim: int, banks, steps_spec: str, num_batches: int,
                 surgery: str, print0):
        self.modules = modules        # layer -> attention module with the capture buffers
        self.shapes = shapes          # in bank order
        self.by_layer = {s.layer: s for s in shapes}
        self.head_dim = head_dim
        self.banks = banks            # () -> (qk_bank, vo_bank) parameters
        self.steps_spec = steps_spec
        self.num_batches = num_batches
        self.surgery = surgery
        self.plan = surgery_plan(surgery, shapes)
        self.print0 = print0
        self.points = ()
        self.batches = []
        self.path = None
        self._merged = {}   # (layer, source, target, rank) -> merged target rows, from the held-out fits
        self._perm = {}     # (source layer, target layer, source, target) -> best head assignment (held out)

    @classmethod
    def for_model(cls, model, bank_order, steps_spec, num_batches, surgery, print0):
        dim = model.qk_bank.shape[-1]
        shapes = tuple(LayerShape(layer, slot, model.num_heads, model.attn_qk_dim(layer), model.attn_v_dim(layer), dim)
                       for slot, layer in enumerate(bank_order))
        modules = {s.layer: model.attn[str(s.layer)] for s in shapes}
        attach(modules.values(), dim, model.qk_bank.device)
        diag = cls(modules, shapes, model.head_dim, lambda: (model.qk_bank, model.vo_bank), steps_spec, num_batches,
                   surgery, print0)
        diag.check_layout(model._attn_weights())
        return diag

    def check_layout(self, attn_weights):
        """stream_views must read exactly the rows the forward reads (GPT._attn_weights), O included."""
        qk, vo = self.banks()
        for shape in self.shapes:
            views = stream_views(qk.data, vo.data, shape, self.head_dim)
            qk_w, v_w = layer_weights(views)
            ref_qk, ref_v, ref_o = attn_weights[shape.layer]
            o_w = views["o"].permute(1, 0, 2).reshape(shape.dim, -1)
            if not (torch.equal(qk_w, ref_qk) and torch.equal(v_w, ref_v) and (ref_o is None or torch.equal(o_w, ref_o))):
                raise AssertionError(f"[qkv-diag] layer {shape.layer}: bank views differ from GPT._attn_weights")
        self.print0(f"QKV_DIAG layout ok: {len(self.shapes)} layers " + " ".join(
            f"L{s.layer}:qk{s.qk_dim}/v{s.v_dim}" for s in self.shapes), console=True)

    # -- per trial ---------------------------------------------------------------------------------------------
    def begin(self, out_dir: Path, name: str, batches: list, boundaries, total_steps: int):
        if len(batches) != self.num_batches:
            raise AssertionError(f"[qkv-diag] {len(batches)} diagnostic chunks, expected {self.num_batches}")
        self.batches = batches
        self.points = parse_points(self.steps_spec, boundaries, total_steps)
        self.path = Path(out_dir) / f"qkv-diag-{name}.jsonl"
        self.path.write_text("")
        self.zero()
        tokens = sum(b.inputs.numel() for b in batches)
        self.print0(f"QKV_DIAG run points={','.join(map(str, self.points)) or 'none'},final chunks={len(batches)} "
                    f"tokens={tokens} surgery={self.surgery} variants={len(self.plan)}+cross out={self.path}",
                    console=True)

    def zero(self):
        for module in self.modules.values():
            module.qkv_sigma.zero_()
            module.qkv_count.zero_()

    def read(self):
        """layer -> (the sum of x x^T, fp64 on the device; its token count)."""
        return {layer: (m.qkv_sigma.clone(), float(m.qkv_count)) for layer, m in self.modules.items()}

    def samples(self):
        return {layer: m.qkv_sample.clone() for layer, m in self.modules.items()}

    def _weights(self):
        qk, vo = self.banks()
        return {s.layer: {t: w.double() for t, w in stream_views(qk.data, vo.data, s, self.head_dim).items()}
                for s in self.shapes}

    def _write(self, record):
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _save(self, step, source, fit_sums, eval_sums, samples):
        """The point's raw material for offline analysis: second moments, the weights the forward reads, the sample."""
        qk, vo = self.banks()
        cpu = lambda sums: {layer: (sig.cpu(), c) for layer, (sig, c) in sums.items()}  # noqa: E731
        weights = {s.layer: {t: w.detach().cpu().clone() for t, w in stream_views(qk.data, vo.data, s, self.head_dim).items()}
                   for s in self.shapes}
        torch.save({"step": step, "source": source, "shapes": [s.__dict__ for s in self.shapes], "fit": cpu(fit_sums),
                    "eval": cpu(eval_sums), "weights": weights,
                    "sample": None if samples is None else {layer: x.cpu() for layer, x in samples.items()}},
                   self.path.with_name(f"{self.path.stem}-step{step}-{source}.pt"))

    def _point(self, step, source, fit_sums, eval_sums, samples, keep_for_surgery=False, joint=False):
        """One record. joint: the map + correction fitted jointly (slow: the final held-out point only; the others
        report the sequential fit, exact and an upper bound). keep_for_surgery: also keep the merged target rows (bank
        dtype) the merge test writes, so it tests exactly the fits this record scores."""
        weights = self._weights()
        dtype = self.banks()[0].dtype
        s_fit = {layer: sig / c for layer, (sig, c) in fit_sums.items()}
        s_eval = {layer: sig / c for layer, (sig, c) in eval_sums.items()}
        layers = {}
        for shape in self.shapes:
            L = shape.layer
            keep = {pair: dict.fromkeys(KEEP_RANKS) for pair in PAIRS} if keep_for_surgery else None
            layers[str(L)] = layer_report(weights[L], shape, s_fit[L], s_eval[L], keep, joint, seed=CONTROL_SEED + 100 * L)
            if keep_for_surgery:
                for (src, tgt), by_rank in keep.items():
                    for r, rows in by_rank.items():
                        self._merged[(L, src, tgt, r)] = rows.to(dtype)
                        if tgt in "qk" and samples is not None:
                            layers[str(L)]["pairs"][f"{src}>{tgt}"].setdefault("token_cos", {})[str(r)] = token_cos(
                                samples[L].double(), weights[L][tgt], rows)
        groups = shared_input_groups(fit_sums)
        cross = {}
        for group in groups:
            for a, b in itertools.permutations(group, 2):
                s_f, s_e = s_fit[a], s_eval[a]
                own = {t: spectrum(weights[b][t], s_f) for t in STREAMS}
                reports = {}
                for i, (src, tgt) in enumerate(itertools.product(STREAMS, STREAMS)):
                    rep = pair_report(weights[a][src], weights[b][tgt], s_f, s_e, joint=False,
                                      o=weights[b]["o"] if tgt == "v" else None, own=own[tgt],
                                      seed=CONTROL_SEED + 10000 + 100 * a + 10 * b + i)
                    reports[f"{src}>{tgt}"] = rep
                    if keep_for_surgery:
                        self._perm[(a, b, src, tgt)] = rep["cross_head"]["best_perm"]
                cross[f"{a}>{b}"] = reports
        record = {"kind": "point", "step": step, "source": source, "corrections": "joint" if joint else "sequential",
                  "tokens_fit": fit_sums[self.shapes[0].layer][1], "tokens_eval": eval_sums[self.shapes[0].layer][1],
                  "shared_input": groups, "layers": layers, "cross": cross}
        self._write(record)
        self.print0(f"QKV_DIAG step {step} {source}: " + summary_line(record), console=True)
        return record

    def _check_counts(self, sums, expected, what):
        counts = {layer: c for layer, (_, c) in sums.items()}
        if any(c != expected for c in counts.values()):
            raise AssertionError(f"[qkv-diag] {what}: token counts {counts}, expected {expected} in every layer")

    def measure(self, step: int, eval_losses):
        """A mid-run point: the eval graph on the diagnostic chunks (the caller has the model in eval mode)."""
        t0 = time.perf_counter()
        self.zero()
        eval_losses()
        sums, samples = self.read(), self.samples()
        self.zero()
        self._check_counts(sums, sum(b.inputs.numel() for b in self.batches), f"step {step}")
        self._save(step, "chunks", sums, sums, samples)
        self._point(step, "chunks", sums, sums, samples)
        self.print0(f"QKV_DIAG step {step} measured in {time.perf_counter() - t0:.1f}s", console=True)

    def finish(self, step: int, eval_losses, val_tokens: int):
        """The final model: the buffers hold the whole final validation; split it into the diagnostic chunks (run
        again) and the rest, report both ways, save them, then the merge test."""
        total = self.read()
        self._check_counts(total, val_tokens, "final validation")
        self.zero()
        eval_losses()
        first, samples = self.read(), self.samples()
        self.zero()
        chunk_tokens = sum(b.inputs.numel() for b in self.batches)
        self._check_counts(first, chunk_tokens, "final chunks")
        rest = {layer: (total[layer][0] - first[layer][0], total[layer][1] - first[layer][1]) for layer in total}
        self._save(step, "chunks", first, first, samples)
        self._save(step, "heldout", rest, first, None)
        self._point(step, "chunks", first, first, samples)
        self._merged, self._perm = {}, {}
        t0 = time.perf_counter()
        record = self._point(step, "heldout", rest, first, samples, keep_for_surgery=bool(self.plan), joint=True)
        self.print0(f"QKV_DIAG joint fits in {time.perf_counter() - t0:.0f}s", console=True)
        if self.plan:
            plan = self.plan + ([] if self.surgery == "quick" else cross_variants(record["shared_input"]))
            self._surgery(step, eval_losses, rest, first, plan)
        self._merged, self._perm = {}, {}
        self.zero()  # the merge test's forwards added to the buffers too
        self.print0(f"QKV_DIAG done out={self.path}", console=True)

    def _new_rows(self, v, layer, views, s_fit):
        """The variant's new rows for one layer: {stream: rows in bank dtype} and the MACs it saves per token."""
        shape, dtype = self.by_layer[layer], views["q"].dtype
        b = views[v.target].double() if v.kind != "stack" else None
        if v.kind == "check":
            new = merged_weights(views[v.source].double(), b, s_fit[layer], None)
            return {v.target: new.to(dtype)}, 0
        if v.kind == "pair":
            return ({v.target: self._merged[(layer, v.source, v.target, v.rank)]},
                    macs(shape, v.target) - macs(shape, v.target, v.rank, v.source))
        if v.kind == "own":
            r = equal_cost_rank(shape.dim, shape.heads, shape.width(v.match), shape.width(v.target), v.rank)
            return {v.target: self_weights(b, s_fit[layer], r).to(dtype)}, macs(shape, v.target) - macs(shape, v.target, r)
        if v.kind == "stack":
            w = stack({t: views[t].double() for t in v.target}, v.target)
            new = self_weights(w, s_fit[layer], v.rank)
            parts = new.split([shape.width(t) for t in v.target], dim=1)
            rows = shape.rows(v.target)
            return ({t: p.to(dtype) for t, p in zip(v.target, parts)},
                    rows * shape.dim - lowrank_macs(shape.dim, rows, v.rank))
        if v.kind == "cross":
            qk, vo = self.banks()
            src_shape = self.by_layer[v.source_layer]
            a = stream_views(qk.data, vo.data, src_shape, self.head_dim)[v.source].double()
            a = a[self._perm[(v.source_layer, layer, v.source, v.target)]]
            s = s_fit[v.source_layer]
            d = fit(a, b, s, "head")
            _, vecs = spectrum(d, s)
            new = b - correct(d, vecs, v.rank)
            saved = macs(shape, v.target) - (map_macs(shape.heads, src_shape.width(v.source), shape.width(v.target))
                                             + lowrank_macs(shape.dim, shape.rows(v.target), v.rank))
            return {v.target: new.to(dtype)}, saved
        raise ValueError(v.kind)

    def _surgery(self, step, eval_losses, fit_sums, eval_sums, plan):
        qk, vo = self.banks()
        backup = (qk.detach().clone(), vo.detach().clone())
        s_fit = {layer: sig / c for layer, (sig, c) in fit_sums.items()}
        s_eval = {layer: sig / c for layer, (sig, c) in eval_sums.items()}
        base = eval_losses().double()
        # The eval's own run-to-run difference (kernels that sum with atomics are not bit-reproducible): the checks
        # below pass within it (at least 1e-6 nats).
        noise = 1000.0 * float((eval_losses().double() - base).abs().max())
        tol = max(noise, 1e-3)
        n = len(base)
        qkv_all = sum(s.qkv_macs() for s in self.shapes)
        results = []
        for v in plan:
            t0 = time.perf_counter()
            saved, predicted = 0, {}
            with torch.no_grad():
                for layer in v.layers:
                    views = stream_views(qk.data, vo.data, self.by_layer[layer], self.head_dim)
                    new, layer_saved = self._new_rows(v, layer, views, s_fit)
                    old = {t: views[t].double() for t in new}
                    # What is written (bank dtype), scored on the diagnostic chunks.
                    err = sum(energy(old[t] - new[t].double(), s_eval[layer]) for t in new)
                    predicted[str(layer)] = err / sum(energy(old[t], s_eval[layer]) for t in new)
                    for t, rows in new.items():
                        views[t].copy_(rows)
                    saved += layer_saved
            losses = eval_losses().double()
            with torch.no_grad():
                qk.data.copy_(backup[0])
                vo.data.copy_(backup[1])
            delta = 1000.0 * (losses - base)
            row = {"name": v.name, "kind": v.kind, "source": v.source, "target": v.target, "layers": list(v.layers),
                   "rank": v.rank, "match": v.match, "source_layer": v.source_layer, "twin": v.twin,
                   "dloss_mnat": float(delta.mean()), "se_mnat": float(delta.std() / math.sqrt(n)) if n > 1 else None,
                   "by_chunk_mnat": delta.tolist(), "saved_macs": saved, "saved_share_of_qkv": saved / qkv_all,
                   "predicted_unexplained": predicted, "seconds": time.perf_counter() - t0}
            results.append(row)
            se = "nan" if row["se_mnat"] is None else f"{row['se_mnat']:.3f}"
            self.print0(f"QKV_SURGERY {v.name} dloss_mnat={row['dloss_mnat']:+.3f} se={se} "
                        f"saved_qkv={100 * row['saved_share_of_qkv']:+.1f}% t={row['seconds']:.1f}s", console=True)
        after = eval_losses().double()
        restore_exact = bool(torch.equal(after, base))
        restore_ok = 1000.0 * float((after - base).abs().max()) <= tol
        check = next((r for r in results if r["kind"] == "check"), None)
        check_exact = check is None or all(d == 0.0 for d in check["by_chunk_mnat"])
        check_ok = check is None or all(abs(d) <= tol for d in check["by_chunk_mnat"])
        self._write({"kind": "surgery", "step": step, "base_loss": base.tolist(), "variants": results,
                     "eval_noise_mnat": noise, "restore_ok": restore_ok, "check_ok": check_ok,
                     "restore_exact": restore_exact, "check_exact": check_exact})
        self.print0(f"QKV_SURGERY done variants={len(results)} base={float(base.mean()):.6f} eval_noise_mnat={noise:.2e} "
                    f"restore_ok={restore_ok} check_ok={check_ok} (bitwise: restore {restore_exact}, check {check_exact})",
                    console=True)


def summary_line(record) -> str:
    """One console line per point: over all layers (target energy weighted), per pair the share left after the map
    per head plus a rank-64 correction, next to the random-source control's and the target's own at equal cost."""
    parts = []
    layers = list(record["layers"].values())
    i64 = RANKS.index(64)
    for src, tgt in PAIRS:
        key = f"{src}>{tgt}"
        w = [layer["energy"][tgt] for layer in layers]
        tot = sum(w)
        avg = lambda xs: sum(x * wi for x, wi in zip(xs, w)) / tot  # noqa: E731
        r64 = avg([layer["pairs"][key]["corrected_eval"][i64] for layer in layers])
        ctrl = avg([layer["pairs"][key]["control"]["corrected_seq_fit"][i64] for layer in layers])
        own = avg([layer["pairs"][key]["own_equal_cost"]["eval"][i64] for layer in layers])
        parts.append(f"{key} r64={r64:.3f} ctrl={ctrl:.3f} own={own:.3f}")
    return "; ".join(parts)
