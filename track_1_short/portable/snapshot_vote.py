"""The voting math of experiment/snapshot-vote (tools/eval_snapshots.py): pure torch, CPU-testable.

Every combiner takes lp[k, n], model k's log-probability at position n of the ONE vocabulary entry being
scored (at evaluation: the target), and context-only features: per-position statistics of each model's
whole distribution (max log-probability, entropy) or the final model's hidden state. The choice of model
and the weights never depend on which entry is scored, so each combined distribution sums to one over the
vocabulary; tests/test_snapshot_vote.py checks that for every variant, and that a target-reading oracle
fails the same check.

  prob_vote   log sum_k w_k p_k                                   (b) fixed mixing weights
  loglinear   log softmax(sum_k w_k log p_k) at the target        (c) needs whole distributions
  switch      the model with the highest max-probability          (d) per position
  soft_vote   sum_k softmax_k(beta * score_k) p_k                 (e) score = max-prob or -entropy
  route       sum_j softmax_j(tau * cos(h_final, key_j)) p_j      (f) over the step snapshots; the final
              model where the best similarity is below a threshold or the top two are within eps
"""
import torch
from torch import Tensor


def log_probs(logits: Tensor) -> Tensor:
    """[n, V] logits -> fp32 log-probabilities."""
    return torch.log_softmax(logits.float(), dim=-1)


def context_features(logp: Tensor) -> tuple[Tensor, Tensor]:
    """(max log-probability, entropy) per position of [n, V] log-probabilities. No target goes in."""
    return logp.max(dim=-1).values, -(logp.exp() * logp).sum(dim=-1)


def at_targets(logp: Tensor, targets: Tensor) -> Tensor:
    return logp.gather(-1, targets[:, None].long())[:, 0]


def prob_vote(lp: Tensor, weights) -> Tensor:
    """log sum_k w_k p_k; lp [K, N], weights K non-negative numbers summing to 1."""
    # Checked in float64: in float32, 0.7 + 10 * 0.03 misses 1 by more than 1e-9 (seed-999 eval crash).
    w = torch.as_tensor(weights, dtype=torch.float64)
    assert w.shape == lp.shape[:1] and bool((w >= 0).all()) and abs(float(w.sum()) - 1) < 1e-9, w
    w = (w / w.sum()).to(dtype=lp.dtype, device=lp.device)
    return torch.logsumexp(lp + w.log()[:, None], dim=0)


def loglinear(logps, weights, targets: Tensor) -> Tensor:
    """log of softmax(sum_k w_k log p_k) at the targets; logps: K tensors [n, V] (weights need not sum to 1,
    but every caller here passes a convex combination)."""
    z = None
    for logp, w in zip(logps, weights, strict=True):
        z = w * logp if z is None else z.add_(logp, alpha=w)
    return at_targets(z, targets) - torch.logsumexp(z, dim=-1)


def switch(lp: Tensor, max_lp: Tensor) -> tuple[Tensor, Tensor]:
    """Per position, the model with the highest max-probability: (its lp, its index). max_lp [K, N]."""
    choice = max_lp.argmax(dim=0)
    return lp.gather(0, choice[None])[0], choice


def soft_vote(lp: Tensor, score: Tensor, beta: float) -> Tensor:
    """sum_k softmax_k(beta * score_k) p_k per position; score [K, N] (max-prob, or minus the entropy)."""
    return torch.logsumexp(lp + torch.log_softmax(beta * score, dim=0), dim=0)


def route(lp_final: Tensor, lp_snaps: Tensor, sims: Tensor, tau: float, threshold: float, eps: float):
    """(f): (log p, fallback mask, top snapshot index) per position. lp_final [N]; lp_snaps, sims [J, N]."""
    best, gap = best_and_gap(sims)
    top = sims.argmax(dim=0)
    fallback = (best < threshold) | (gap < eps)
    mixed = torch.logsumexp(lp_snaps + torch.log_softmax(tau * sims, dim=0), dim=0)
    return torch.where(fallback, lp_final, mixed), fallback, top


def best_and_gap(sims: Tensor) -> tuple[Tensor, Tensor]:
    """The best similarity and its margin over the second, per position (route's fallback inputs)."""
    if sims.shape[0] == 1:
        return sims[0], torch.full_like(sims[0], float("inf"))
    top2 = sims.topk(2, dim=0).values
    return top2[0], top2[0] - top2[1]


def lower_quantile(x: Tensor, q: float) -> float:
    """The floor(q * (n - 1))-th smallest value (q = 0: the minimum, so a threshold at it drops nothing)."""
    flat = x.reshape(-1)
    return float(flat.kthvalue(int(q * (flat.numel() - 1)) + 1).values)


def cosine_sims(h: Tensor, keys: Tensor) -> Tensor:
    """[J, n]: per snapshot j, the best cosine similarity of each row of h [n, d] to its keys [J, C, d]."""
    hn = torch.nn.functional.normalize(h.float(), dim=-1)
    kn = torch.nn.functional.normalize(keys.float(), dim=-1)
    return torch.einsum("nd,jcd->jcn", hn, kn).amax(dim=1)


def spherical_kmeans(x: Tensor, k: int, iters: int = 25, seed: int = 0) -> Tensor:
    """k unit centroids of the rows of x [n, d] by cosine (deterministic: seeded initial rows)."""
    xn = torch.nn.functional.normalize(x.float(), dim=-1)
    g = torch.Generator().manual_seed(seed)
    centroids = xn[torch.randperm(xn.shape[0], generator=g)[:k].to(xn.device)].clone()
    for _ in range(iters):
        assign = (xn @ centroids.T).argmax(dim=1)
        sums = torch.zeros_like(centroids).index_add_(0, assign, xn)
        empty = sums.norm(dim=1) == 0
        centroids = torch.where(empty[:, None], centroids, torch.nn.functional.normalize(sums, dim=-1))
    return centroids


def sq_singular_values(m: Tensor, base: Tensor | None = None, chunk_rows: int = 1 << 16) -> Tensor:
    """Squared singular values of m (or of m - base), descending, from the fp64 Gram on the narrow side,
    built in row chunks (a 2.6M-row table and its difference never materialise in fp64)."""
    if m.shape[0] < m.shape[1]:
        m = m.T
        base = None if base is None else base.T
    gram = torch.zeros(m.shape[1], m.shape[1], dtype=torch.float64, device=m.device)
    for lo in range(0, m.shape[0], chunk_rows):
        c = m[lo:lo + chunk_rows].double()
        if base is not None:
            c -= base[lo:lo + chunk_rows].double()
        gram += c.T @ c
    return torch.linalg.eigvalsh(gram).clamp(min=0).flip(0)


def energy_kept(sq: Tensor, ranks) -> list[float]:
    """Fraction of the Frobenius energy (sum of squared singular values) in the top r, for each r."""
    total = float(sq.sum())
    return [float(sq[:r].sum()) / total if total > 0 else 1.0 for r in ranks]
