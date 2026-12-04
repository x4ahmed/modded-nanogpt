"""Per-head attention statistics for tools/attn_diagnostic.py (branch analysis/attn-diag; offline, no training).

For sampled queries, the layer's attention is recomputed exactly as the record's masks define it
(portable/attention.py): same document, causal, q - kv <= window, in the layer's own positions. Paired
layers interleave two copies of the stream, so layer position 2t + s is token t's copy s, and layer head p
at copy s is the module's head s * (H / 2) + p (the reshape the record applies to V, and the QK kernel's
[2 * tokens, H / 2, d] output layout).

Everything here is plain torch (CPU-testable: tests/test_attn_diag.py).
"""
from __future__ import annotations

import torch

# Distance buckets in tokens: bucket b holds [EDGES[b], EDGES[b + 1]); the last is open.
DIST_EDGES = (0, 1, 2, 8, 64, 256, 1024)
BUCKET_NAMES = ("d0", "d1", "d2_7", "d8_63", "d64_255", "d256_1023", "d1024p")
SUM_KEYS = ("queries", "entropy", "entropy_norm", "top1", "dist", "sink", "dup", "dup_chance",
            "induction", "induction_chance", "cross", *BUCKET_NAMES)


def token_doc_starts(doc_ids: torch.Tensor) -> torch.Tensor:
    """[T] bool: the first token of each document segment (and position 0)."""
    start = torch.ones_like(doc_ids, dtype=torch.bool)
    start[1:] = doc_ids[1:] != doc_ids[:-1]
    return start


def sample_queries(doc_ids: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
    """[count] sorted token positions, uniform over tokens that are not a document start (those attend
    only to themselves). Fewer if the batch has fewer such tokens."""
    allowed = torch.nonzero(~token_doc_starts(doc_ids))[:, 0]
    pick = torch.randperm(allowed.numel(), generator=generator)[:count].to(allowed.device)
    return allowed[pick].sort().values


def layer_positions(qtok: torch.Tensor, paired: bool) -> torch.Tensor:
    """Query positions in the layer's space: t, or (2t, 2t + 1) side by side for paired layers."""
    if not paired:
        return qtok
    return torch.stack((2 * qtok, 2 * qtok + 1), dim=1).reshape(-1)


def window_keys(qpos: torch.Tensor, doc_ids_layer: torch.Tensor, window: int):
    """(idx, valid) [Q, window + 1]: candidate key positions qpos - 0..window and the record's mask."""
    offs = torch.arange(window + 1, device=qpos.device)
    idx = qpos[:, None] - offs[None, :]
    valid = idx >= 0
    idx = idx.clamp(min=0)
    valid &= doc_ids_layer[idx] == doc_ids_layer[qpos][:, None]
    return idx, valid


def head_stats(q, k, v, scale: float, doc_ids_tok, tokens, qpos, window: int, paired: bool,
               bos_id: int | None = None, chunk: int = 64):
    """Per-head sums over the queries `qpos` (layer positions) of one attention layer.

    q, k [L, Hl, d_qk] and v [L, Hl, d_v] are the layer's inputs to the attention kernel (L = T, or 2T for
    paired layers); doc_ids_tok [T] and tokens [T] are token-level. Returns (sums, y): sums maps each
    SUM_KEYS name to a float64 [H] tensor over the module's heads (H = Hl, or 2 * Hl when paired); y [Q, Hl,
    d_v] fp32 is the attention output at the queries (softmax(scale * q.k) @ v over the masked window).
    """
    r = 2 if paired else 1
    L, Hl, _ = q.shape
    T = doc_ids_tok.numel()
    assert L == r * T
    H = r * Hl
    dev = q.device
    doc_layer = doc_ids_tok.repeat_interleave(r) if paired else doc_ids_tok
    starts = token_doc_starts(doc_ids_tok)
    if bos_id is not None:
        starts = starts | (tokens == bos_id)
    edges = torch.tensor(DIST_EDGES, device=dev)
    sums = {name: torch.zeros(H, dtype=torch.float64, device=dev) for name in SUM_KEYS}
    ys = []
    for lo in range(0, qpos.numel(), chunk):
        qp = qpos[lo:lo + chunk]
        C = qp.numel()
        idx, valid = window_keys(qp, doc_layer, window)
        s = torch.einsum("chd,cwhd->chw", q[qp].float(), k[idx].float()) * scale
        s = s.masked_fill(~valid[:, None, :], float("-inf"))
        p = torch.softmax(s, dim=-1)  # [C, Hl, W]
        ys.append(torch.einsum("chw,cwhd->chd", p, v[idx].float()))

        qt, kt = qp // r, idx // r
        dist = (qt[:, None] - kt).clamp(min=0)  # token distance (0 = same token, either copy)
        n = valid.sum(-1).double()  # [C]
        ent = -torch.special.xlogy(p, p).sum(-1).double()  # [C, Hl]
        metrics = {
            "queries": torch.ones(C, Hl, dtype=torch.float64, device=dev),
            "entropy": ent,
            "entropy_norm": ent / torch.log(n.clamp(min=2))[:, None],
            "top1": p.amax(-1).double(),
            "dist": (p * dist[:, None, :]).sum(-1).double(),
        }
        bucket = torch.bucketize(dist, edges, right=True) - 1  # [C, W]
        for b, name in enumerate(BUCKET_NAMES):
            metrics[name] = (p * (bucket == b)[:, None, :]).sum(-1).double()

        def mass(cond):
            return (p * (cond & valid)[:, None, :]).sum(-1).double()

        def chance(cond):
            return ((cond & valid).sum(-1).double() / n)[:, None].expand(C, Hl)

        tq = tokens[qt][:, None]
        dup = (tokens[kt] == tq) & (dist > 0)
        prev_ok = (kt >= 1) & ~starts[kt]  # key kt has a previous token in its document
        ind = prev_ok & (tokens[(kt - 1).clamp(min=0)] == tq) & (dist > 0)
        metrics["sink"] = mass(starts[kt])
        metrics["dup"], metrics["dup_chance"] = mass(dup), chance(dup)
        metrics["induction"], metrics["induction_chance"] = mass(ind), chance(ind)
        metrics["cross"] = mass((idx % 2) != (qp % 2)[:, None]) if paired else torch.zeros(C, Hl, dtype=torch.float64, device=dev)

        if paired:
            head = (qp % 2)[:, None] * Hl + torch.arange(Hl, device=dev)[None, :]  # [C, Hl] module head
        else:
            head = torch.arange(Hl, device=dev)[None, :].expand(C, Hl)
        for name in SUM_KEYS:
            sums[name].index_add_(0, head.reshape(-1), metrics[name].reshape(-1))
    y = torch.cat(ys) if ys else torch.empty(0, Hl, v.shape[-1], device=dev)
    return sums, y


def module_heads(y: torch.Tensor, paired: bool) -> torch.Tensor:
    """y at layer positions -> [Qtok, H, d_v] in the module's head order (paired: rows come as (2t, 2t + 1))."""
    if not paired:
        return y
    Q2, Hl, dv = y.shape
    return y.view(Q2 // 2, 2 * Hl, dv)


def head_writes(y, o_w, v=None, xsa_alpha=None, gate=None):
    """Each head's write into the residual stream at the queries, as CausalSelfAttention applies it.

    y [Q, H, d_v] attention output (module head order); o_w [D, H * d_v] the output projection with its
    scale already applied; v [Q, H, d_v] and xsa_alpha [Q, H] for gated XSA (non-paired layers only);
    gate [Q, H] the per-head output gate. Returns [Q, H, D] fp32; summed over heads it is the module output.
    """
    y = y.float()
    if xsa_alpha is not None:
        v = v.float()
        dot = (y * v).sum(-1, keepdim=True)
        denom = v.square().sum(-1, keepdim=True).clamp_min(1e-8)
        y = y - torch.tanh(xsa_alpha.float())[..., None] * (dot / denom) * v
    if gate is not None:
        y = y * gate.float()[..., None]
    Q, H, dv = y.shape
    w = o_w.float().view(o_w.shape[0], H, dv)  # [D, H, d_v]
    return torch.einsum("qhd,ehd->qhe", y, w)
