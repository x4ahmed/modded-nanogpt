"""How far Q, K and V of each attention layer can be computed from one another: RTX_QKV_DIAG=1 (default off;
docs/qkv-share-466.md). Diagnostic only: it trains nothing and changes no training computation.

The idea under test: a layer keeps one projection (the source) and gets another stream (the target) from it
through a cheap map plus a small learned correction read from x, so the target's own projection goes away. All
three streams are linear in the same normed attention input x (q = Wq x, k = Wk x, v = Wv x, before QK-norm,
rotary and the value embeddings), so every linear question has an exact answer from the layer's weights and the
second moment of its input, S = E[x x^T]:

- Capture. The validation forward (the compiled bf16 eval branch of attention.py; the training graph never sees it)
  adds x^T x of every attention layer's input into an fp64 buffer, and the token count. Knob off: no buffer, so the
  eval branch is the base one.
- Points. Step 0 and every stage end (RTX_QKV_DIAG_STEPS), off the clock, on the first RTX_QKV_DIAG_BATCHES
  validation chunks; then the final model on the same chunks and, held out, on the rest of the validation set.
- Metrics, per layer and ordered pair source>target, as the share of the target's energy tr(B S B^T) left
  unexplained (0 = the target is a function of the source, 1 = nothing in common): the tie B = A, one scale per head,
  one scale per channel (the "weighted" merge), a map per head (d_t x d_s; cheap), a full map over the layer's heads
  (as costly as the projection itself: the ceiling of "the same information in other coordinates"), then the map
  per head plus the best rank-r correction read from x. The target's own rank-r spectrum is the competitor: a
  merge pays only if source plus correction needs fewer multiply-adds than a plain low-rank factorization.
- Merge test, after the final validation and the recorded result: the fitted weights of a merged layer (map per
  head + rank-r correction, folded into one matrix: exactly what the merged layer computes, without retraining) are
  written into the banks, the validation loss on the diagnostic chunks is compared with the unchanged model's on the
  same chunks, and the banks are restored. A full-rank fit must change nothing (checked) and the restored model must
  reproduce the base losses bit for bit (checked). Retraining could only lower these costs, so a small cost is
  strong evidence for a merge and a large one is weak evidence against it.
"""
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch

STREAMS = ("q", "k", "v")
# Ordered (source, target) pairs: the target is computed from the source.
DIRECTIONS = (("k", "v"), ("v", "k"), ("q", "k"), ("k", "q"), ("q", "v"), ("v", "q"))
MAPS = ("tie", "scalar", "diag", "head", "layer")
RANKS = (0, 8, 16, 32, 64, 128, 256)
TOLERANCES = (0.01, 0.001)  # unexplained energy shares the rank tables report
CAPTURE_CHUNK_ROWS = 16384  # rows per fp32 x^T x product in the capture, summed in fp64 (16 per 262,144-token chunk)
PINV_RTOL = 1e-12
ALT_ITERS = 100             # at most this many alternating least-squares rounds of the joint map + correction fit
ALT_MIN_ITERS = 5
ALT_TOL = 1e-7              # ... stopping once a round removes less than this share of the target's energy
POWER_STEPS = 2             # block power steps per round for the correction's directions
SURGERY_ALL_RANKS = (0, 32, 128)      # merged pairs, every attention layer at once
SURGERY_SELF_RANKS = (32, 128)        # the competitor: each stream as its own rank-r factorization, every layer
SURGERY_LAYER_RANKS = (0, 64)         # merged pairs, one layer at a time
SURGERY_MODES = ("full", "quick", "off")


# ---------------------------------------------------------------------------------------------------------------
# Capture (runs inside the compiled validation forward)

def attach(attn_modules, dim, device):
    """Fill each attention module's capture buffers (CausalSelfAttention registers them as None, non-persistent:
    never in state_dict), which its eval branch then adds into. Before torch.compile."""
    for module in attn_modules:
        if "qkv_sigma" not in module._buffers or module.qkv_sigma is not None:
            raise AssertionError("[qkv-diag] the attention module has no empty capture buffers")
        module.qkv_sigma = torch.zeros(dim, dim, dtype=torch.float64, device=device)
        module.qkv_count = torch.zeros((), dtype=torch.float64, device=device)


def accumulate(x2d, sigma, count):
    """sigma += x^T x over the rows of x2d ([T, dim], bf16 in the model): fp32 products of at most
    CAPTURE_CHUNK_ROWS rows (bf16 values multiply exactly in fp32 and TF32), summed in fp64; count += T."""
    rows = x2d.shape[0]
    for lo in range(0, rows, CAPTURE_CHUNK_ROWS):
        part = x2d[lo:lo + CAPTURE_CHUNK_ROWS].float()
        sigma.add_((part.mT @ part).double())
    count.add_(rows)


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

    def width(self, stream: str) -> int:
        return self.v_dim if stream == "v" else self.qk_dim

    def qkv_macs(self) -> int:
        """Forward multiply-adds per token of the layer's whole packed Q/K/V projection."""
        return self.heads * (2 * self.qk_dim + self.v_dim) * self.dim


def stream_views(qk_bank, vo_bank, shape: LayerShape, head_dim: int):
    """Writable views of one layer's Q, K and V rows in the banks, each [heads, width, dim]. Mirrors
    GPT._attn_weights: slot j of qk_bank holds its Q heads, then its K heads, head_dim rows each, of which a narrow
    layer reads the leading qk_dim; vo_bank matrix 2j is its V, head_dim rows per head, of which it reads the leading
    v_dim."""
    H, dim = shape.heads, qk_bank.shape[-1]
    heads = qk_bank.view(-1, head_dim, dim)
    first = 2 * H * shape.slot
    return {
        "q": heads[first:first + H, :shape.qk_dim],
        "k": heads[first + H:first + 2 * H, :shape.qk_dim],
        "v": vo_bank[2 * shape.slot].view(H, head_dim, dim)[:, :shape.v_dim],
    }


def layer_weights(views):
    """(qk_w, v_w) as GPT._attn_weights returns them, from stream_views (the layout check compares them)."""
    dim = views["q"].shape[-1]
    qk_w = torch.cat((views["q"].reshape(-1, dim), views["k"].reshape(-1, dim)))
    return qk_w, views["v"].reshape(-1, dim)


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
    """Eigenvalues (descending, >= 0) and eigenvectors of the output covariance D S D^T over the layer's flattened
    rows: the energy a rank-r correction read from x can remove is the sum of the leading r eigenvalues."""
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
    feasible merged layer; the best one seen is kept."""
    heads, _, dim = a.shape
    n = heads * b.shape[1]
    total = energy(b, s)
    g = s @ a.mT @ _pinv(quad(a, s, a))  # [heads, dim, ds]: the map M_h = T_h g_h fits target rows T to the source

    def resid_after_map(l):
        return b - ((b - l) @ g) @ a     # b - M a, with M fitted to b - l

    if rank is None or rank >= n:
        d = resid_after_map(torch.zeros_like(b))
        return Corrected(torch.zeros_like(b), 0.0, None, d)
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
    correction, folded into one [heads, d_t, dim] matrix (rank None: exact)."""
    if rank is None:
        return b - fit_corrected(a, b, s, None).resid
    ladder = fit_ladder(a, b, s, sorted({r for r in RANKS if r < rank} | {rank}))
    return b - ladder[rank].resid


def self_weights(b, s, rank):
    """The target as its own best rank-r factorization in the metric S."""
    _, vecs = spectrum(b, s)
    return b - correct(b, vecs, rank)


def macs(shape: LayerShape, target: str, rank=None, source=None, kind="head") -> int:
    """Forward multiply-adds per token of the target stream of one layer: its own projection (rank None), its own
    rank-r factorization (source None: x -> r -> width), or the source through `kind` plus a rank-r correction. The
    source's projection is not counted: the layer computes it anyway."""
    H, dim, dt = shape.heads, shape.dim, shape.width(target)
    if rank is None and source is None:
        return H * dt * dim
    r = H * dt if rank is None else min(rank, H * dt)
    low = r * dim + r * H * dt
    if source is None:
        return low
    ds = shape.width(source)
    cost = {"tie": 0, "scalar": H * dt, "diag": H * dt, "head": H * ds * dt, "layer": H * ds * H * dt}[kind]
    return cost + low


# ---------------------------------------------------------------------------------------------------------------
# Reports

def pair_report(a, b, s_fit, s_eval, keep=None, joint=True):
    """Source a -> target b of one layer: unexplained shares per map (fit on s_fit, scored on s_fit and s_eval),
    per head for the map per head, the energy-weighted cosine per head (equal widths), and the map per head plus a
    rank-r correction: jointly fitted at RANKS, and the sequential fit's full curve (an upper bound) for the rank a
    tolerance needs. joint=False: the corrections are the sequential fit's (exact and fast; an upper bound on the
    joint fit's share). keep: rank -> None, filled with the merged target rows b - resid (fp64) at those ranks."""
    b_fit, b_eval = energy(b, s_fit), energy(b, s_eval)
    out = {"maps": {}}
    for kind in MAPS:
        d = fit(a, b, s_fit, kind)
        out["maps"][kind] = None if d is None else {"fit": energy(d, s_fit) / b_fit, "eval": energy(d, s_eval) / b_eval}
    if a.shape[1] == b.shape[1]:
        cross = ((b @ s_eval) * a).sum(dim=(1, 2))
        out["cos"] = (cross / (head_energy(a, s_eval) * head_energy(b, s_eval)).sqrt()).tolist()
    d = fit(a, b, s_fit, "head")
    out["head_by_head"] = (head_energy(d, s_eval) / head_energy(b, s_eval)).tolist()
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
    if keep is not None:
        for r in keep:
            keep[r] = b - resid[r]
    return out


def self_report(b, s_fit, s_eval):
    """The target alone: the share left by its own best rank-r factorization (exact: an eigen decomposition)."""
    b_fit, b_eval = energy(b, s_fit), energy(b, s_eval)
    vals, vecs = spectrum(b, s_fit)
    fit_part = [tail_share(vals, b_fit, r) for r in RANKS]
    eval_part = [energy(correct(b, vecs, r), s_eval) / b_eval for r in RANKS]
    return {"ranks": list(RANKS), "lowrank_fit": fit_part, "lowrank_eval": eval_part,
            "rank_for": {str(t): rank_for(vals, b_fit, t) for t in TOLERANCES},
            "participation": float(vals.sum() ** 2 / (vals ** 2).sum()) if float(vals.sum()) > 0 else 0.0}


def layer_report(weights, shape: LayerShape, s_fit, s_eval, keep=None, joint=True):
    """Everything above for one layer; weights: stream -> fp64 [heads, width, dim] on the device of S. keep: (source,
    target) -> {rank: None}, filled by pair_report."""
    keep = keep or {}
    return {
        "shape": {"heads": shape.heads, "qk_dim": shape.qk_dim, "v_dim": shape.v_dim, "dim": shape.dim,
                  "qkv_macs": shape.qkv_macs()},
        "energy": {t: energy(weights[t], s_eval) for t in STREAMS},
        "self": {t: self_report(weights[t], s_fit, s_eval) for t in STREAMS},
        "pairs": {f"{src}>{tgt}": pair_report(weights[src], weights[tgt], s_fit, s_eval, keep.get((src, tgt)), joint)
                  for src, tgt in DIRECTIONS},
    }


# ---------------------------------------------------------------------------------------------------------------
# Merge test plan

@dataclass(frozen=True)
class Variant:
    name: str
    target: str
    layers: tuple
    rank: int | None       # None: exact (the check)
    source: str | None     # None: the target's own rank-r factorization


def surgery_plan(mode: str, layers: tuple) -> list:
    if mode not in SURGERY_MODES:
        raise ValueError(f"RTX_QKV_DIAG_SURGERY must be one of {SURGERY_MODES}, got {mode!r}")
    if mode == "off":
        return []
    plan = [Variant("check_k>v_exact", "v", layers, None, "k")]
    if mode == "quick":
        return plan + [Variant("k>v_all_r0", "v", layers, 0, "k"), Variant("k>v_all_r128", "v", layers, 128, "k"),
                       Variant("self_v_all_r32", "v", layers, 32, None)]
    for src, tgt in DIRECTIONS:
        plan += [Variant(f"{src}>{tgt}_all_r{r}", tgt, layers, r, src) for r in SURGERY_ALL_RANKS]
    for tgt in STREAMS:
        plan += [Variant(f"self_{tgt}_all_r{r}", tgt, layers, r, None) for r in SURGERY_SELF_RANKS]
    for src, tgt in DIRECTIONS:
        for layer in layers:
            plan += [Variant(f"{src}>{tgt}_L{layer}_r{r}", tgt, (layer,), r, src) for r in SURGERY_LAYER_RANKS]
    return plan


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
        self.head_dim = head_dim
        self.banks = banks            # () -> (qk_bank, vo_bank) parameters
        self.steps_spec = steps_spec
        self.num_batches = num_batches
        self.surgery = surgery
        self.plan = surgery_plan(surgery, tuple(s.layer for s in shapes))
        self.print0 = print0
        self.points = ()
        self.batches = []
        self.path = None
        self._merged = {}  # (layer, source, target, rank) -> merged target rows, from the held-out fits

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
        """stream_views must read exactly the rows the forward reads (GPT._attn_weights)."""
        qk, vo = self.banks()
        for shape in self.shapes:
            qk_w, v_w = layer_weights(stream_views(qk.data, vo.data, shape, self.head_dim))
            ref_qk, ref_v, _ = attn_weights[shape.layer]
            if not (torch.equal(qk_w, ref_qk) and torch.equal(v_w, ref_v)):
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
                    f"tokens={tokens} surgery={self.surgery} variants={len(self.plan)} out={self.path}", console=True)

    def zero(self):
        for module in self.modules.values():
            module.qkv_sigma.zero_()
            module.qkv_count.zero_()

    def read(self):
        """layer -> (the sum of x x^T, fp64 on the device; its token count)."""
        out = {}
        for layer, module in self.modules.items():
            count = float(module.qkv_count)
            out[layer] = (module.qkv_sigma.clone(), count)
        return out

    def _weights(self):
        qk, vo = self.banks()
        return {s.layer: {t: w.double() for t, w in stream_views(qk.data, vo.data, s, self.head_dim).items()}
                for s in self.shapes}

    def _write(self, record):
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _point(self, step, source, fit_sums, eval_sums, keep_for_surgery=False, joint=False):
        """One record. joint: the map + correction fitted jointly (slow: the final held-out point only; the others
        report the sequential fit, exact and an upper bound). keep_for_surgery: also keep the merged target rows (bank
        dtype) the merge test writes, so it tests exactly the fits this record scores."""
        weights = self._weights()
        layers = {}
        ranks = sorted({r for v in self.plan if v.source is not None and v.rank is not None for r in [v.rank]})
        assert set(ranks) <= set(RANKS), "merge-test ranks must be RANKS the report fits"
        dtype = self.banks()[0].dtype
        for shape in self.shapes:
            s_fit = fit_sums[shape.layer][0] / fit_sums[shape.layer][1]
            s_eval = eval_sums[shape.layer][0] / eval_sums[shape.layer][1]
            keep = {pair: dict.fromkeys(ranks) for pair in DIRECTIONS} if keep_for_surgery else None
            layers[str(shape.layer)] = layer_report(weights[shape.layer], shape, s_fit, s_eval, keep, joint)
            if keep_for_surgery:
                for (src, tgt), by_rank in keep.items():
                    for r, rows in by_rank.items():
                        self._merged[(shape.layer, src, tgt, r)] = rows.to(dtype)
        record = {"kind": "point", "step": step, "source": source, "corrections": "joint" if joint else "sequential",
                  "tokens_fit": fit_sums[self.shapes[0].layer][1], "tokens_eval": eval_sums[self.shapes[0].layer][1],
                  "layers": layers}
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
        sums = self.read()
        self.zero()
        self._check_counts(sums, sum(b.inputs.numel() for b in self.batches), f"step {step}")
        self._point(step, "chunks", sums, sums)
        self.print0(f"QKV_DIAG step {step} measured in {time.perf_counter() - t0:.1f}s", console=True)

    def finish(self, step: int, eval_losses, val_tokens: int):
        """The final model: the buffers hold the whole final validation; split it into the diagnostic chunks (run
        again) and the rest, report both ways, save the sums, then the merge test."""
        total = self.read()
        self._check_counts(total, val_tokens, "final validation")
        self.zero()
        eval_losses()
        first = self.read()
        self.zero()
        chunk_tokens = sum(b.inputs.numel() for b in self.batches)
        self._check_counts(first, chunk_tokens, "final chunks")
        rest = {layer: (total[layer][0] - first[layer][0], total[layer][1] - first[layer][1]) for layer in total}
        self._point(step, "chunks", first, first)
        self._merged = {}
        t0 = time.perf_counter()
        self._point(step, "heldout", rest, first, keep_for_surgery=bool(self.plan), joint=True)
        self.print0(f"QKV_DIAG joint fits in {time.perf_counter() - t0:.0f}s", console=True)
        torch.save({"layers": [s.__dict__ for s in self.shapes], "head_dim": self.head_dim,
                    "first": {layer: (sig.cpu(), c) for layer, (sig, c) in first.items()},
                    "rest": {layer: (sig.cpu(), c) for layer, (sig, c) in rest.items()},
                    "qk_bank": self.banks()[0].detach().cpu(), "vo_bank": self.banks()[1].detach().cpu()},
                   self.path.with_suffix(".pt"))
        if self.plan:
            self._surgery(step, eval_losses, rest, first)
        self._merged = {}
        self.zero()  # the merge test's forwards added to the buffers too
        self.print0(f"QKV_DIAG done out={self.path}", console=True)

    def _surgery(self, step, eval_losses, fit_sums, eval_sums):
        qk, vo = self.banks()
        backup = (qk.detach().clone(), vo.detach().clone())
        s_fit = {layer: sig / c for layer, (sig, c) in fit_sums.items()}
        s_eval = {layer: sig / c for layer, (sig, c) in eval_sums.items()}
        by_layer = {s.layer: s for s in self.shapes}
        base = eval_losses().double()
        # The eval's own run-to-run difference (kernels that sum with atomics are not bit-reproducible): the checks
        # below pass within it (at least 1e-6 nats).
        noise = 1000.0 * float((eval_losses().double() - base).abs().max())
        tol = max(noise, 1e-3)
        n = len(base)
        qkv_all = sum(s.qkv_macs() for s in self.shapes)
        results = []
        for v in self.plan:
            t0 = time.perf_counter()
            saved, predicted = 0, {}
            with torch.no_grad():
                for layer in v.layers:
                    shape = by_layer[layer]
                    views = stream_views(qk.data, vo.data, shape, self.head_dim)
                    b = views[v.target].double()
                    if v.source is None:
                        new = self_weights(b, s_fit[layer], v.rank).to(qk.dtype)
                    elif v.rank is None:
                        new = merged_weights(views[v.source].double(), b, s_fit[layer], None).to(qk.dtype)
                    else:
                        new = self._merged[(layer, v.source, v.target, v.rank)]
                    # What is written (bank dtype), scored on the diagnostic chunks.
                    predicted[str(layer)] = energy(b - new.double(), s_eval[layer]) / energy(b, s_eval[layer])
                    views[v.target].copy_(new)
                    saved += macs(shape, v.target) - macs(shape, v.target, v.rank, v.source)
            losses = eval_losses().double()
            with torch.no_grad():
                qk.data.copy_(backup[0])
                vo.data.copy_(backup[1])
            delta = 1000.0 * (losses - base)
            row = {"name": v.name, "source": v.source, "target": v.target, "layers": list(v.layers), "rank": v.rank,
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
        check = next((r for r in results if r["rank"] is None), None)
        check_exact = check is None or all(d == 0.0 for d in check["by_chunk_mnat"])
        check_ok = check is None or all(abs(d) <= tol for d in check["by_chunk_mnat"])
        self._write({"kind": "surgery", "step": step, "base_loss": base.tolist(), "variants": results,
                     "eval_noise_mnat": noise, "restore_ok": restore_ok, "check_ok": check_ok,
                     "restore_exact": restore_exact, "check_exact": check_exact})
        self.print0(f"QKV_SURGERY done variants={len(results)} base={float(base.mean()):.6f} eval_noise_mnat={noise:.2e} "
                    f"restore_ok={restore_ok} check_ok={check_ok} (bitwise: restore {restore_exact}, check {check_exact})",
                    console=True)


def summary_line(record) -> str:
    """One console line per point: over all layers (target energy weighted), the share each pair leaves after the
    map per head, and after a rank-64 correction, next to the target's own rank-64 share."""
    parts = []
    layers = record["layers"].values()
    for src, tgt in DIRECTIONS:
        key = f"{src}>{tgt}"
        w = [layer["energy"][tgt] for layer in layers]
        head = [layer["pairs"][key]["maps"]["head"]["eval"] for layer in layers]
        i64 = RANKS.index(64)
        r64 = [layer["pairs"][key]["corrected_eval"][i64] for layer in layers]
        own = [layer["self"][tgt]["lowrank_eval"][i64] for layer in layers]
        tot = sum(w)
        avg = lambda xs: sum(x * wi for x, wi in zip(xs, w)) / tot  # noqa: E731
        parts.append(f"{key} head={avg(head):.3f} r64={avg(r64):.3f} own_r64={avg(own):.3f}")
    return "; ".join(parts)
