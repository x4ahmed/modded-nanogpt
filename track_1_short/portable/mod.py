"""Mixture-of-Depths on the MLP sublayers (Raposo et al. 2024, arXiv 2404.02258), PORTABLE only: RTX_MOD=1.

On each routed layer a linear router scores every token from the MLP's normed input. A fixed share of the tokens
(RTX_MOD_KEEP of every RTX_MOD_BLOCK positions) runs the layer's MLP (dense or MoE); the others skip it and keep only
the residual path. A kept token's MLP output is scaled by 2 * sigmoid(score), so the router learns through the tokens
it keeps. Attention, the residual scaling, the x0 / n-gram injections and layer 8's parallel low-rank path still run on
every token. Layers 0 and 10 (the MUDD layer) are never routed.

What follows the paper, and what does not (user decisions 2026-12-31, docs/mod-464.md):
  - paper: a linear router per routed block, a fixed capacity (static shapes), the router weight on the block output,
    no gradient through the hard choice, the router learns from step 0 with the model.
  - own adaptation (user choice): the MLP or MoE sublayer is routed, not the whole block (attention stays dense).
  - own adaptation (user choice): the output weight is 2 * sigmoid(score) instead of the raw score, so step 0 runs the
    dense model's scale (the paper's raw score with a small init would shrink every MLP output).
  - own adaptation (user choice): causal routing by a streaming quota, the same in training and validation. The
    paper's top-k over a sequence reads later tokens (validation would not be a probability model of the stream):
      * every block of RTX_MOD_BLOCK consecutive positions of a packed batch keeps exactly K = keep * block tokens;
      * a token is a candidate when its score is above the layer's threshold tau; tokens follow their candidacy until
        one side's quota is full, then the rest of the block takes the other side ("forced"). A decision depends only
        on the token's own score and the earlier ones in its block;
      * tau is the (1 - keep) quantile of the previous training microbatch's scores (detached), so the policy itself
        is causal; validation holds the last training tau. tau starts at 0.
  - own choice: the router starts at N(0, 0.01^2) like the MoE router, drawn from a private generator (the rest of the
    model initializes exactly as without MoD); its Adam settings are moe_router's (training.py).
Knobs (read once, at import; RTX_MOD unset = the #464 port unchanged):
  RTX_MOD=1            on
  RTX_MOD_KEEP         share of tokens kept per block (default 0.5); keep * block must be a multiple of 128
  RTX_MOD_LAYERS       routed MLP layers (default 1,2,3,4,5,6,8: every MLP layer but 0 and 10)
  RTX_MOD_BLOCK        quota block in positions (default 1024); divides every microbatch and validation forward
"""
import os
from typing import NamedTuple

import torch
from torch import Tensor

ENABLED = os.environ.get("RTX_MOD", "0") == "1"
KEEP = float(os.environ.get("RTX_MOD_KEEP", "0.5"))
LAYERS = tuple(int(v) for v in os.environ.get("RTX_MOD_LAYERS", "1,2,3,4,5,6,8").split(",") if v.strip())
BLOCK = int(os.environ.get("RTX_MOD_BLOCK", "1024"))
ROUTER_STD = 0.01
SEED_SALT = 0x4D6F44  # "MoD": the router's private generator is seeded from torch.initial_seed() ^ this

# The MLP layers MoD may route: not the removed MLPs (7, 9), not layer 0 (the first) or 10 (the MUDD layer, whose MLP
# output carries the per-token mu[13]).
ROUTABLE = (1, 2, 3, 4, 5, 6, 8)


def keep_per_block(keep: float = KEEP, block: int = BLOCK) -> int:
    k = round(keep * block)
    assert abs(k - keep * block) < 1e-6, f"RTX_MOD_KEEP={keep} x RTX_MOD_BLOCK={block} is not a whole number of tokens"
    assert 0 < k < block and k % 128 == 0, f"{k} kept tokens per block: must be in (0, {block}) and a multiple of 128"
    return k


def validate(layers=LAYERS, keep: float = KEEP, block: int = BLOCK):
    assert layers and len(set(layers)) == len(layers) and set(layers) <= set(ROUTABLE), \
        f"RTX_MOD_LAYERS={layers}: each layer once, from {ROUTABLE}"
    assert block % 128 == 0 and block > 0, f"RTX_MOD_BLOCK={block} must be a multiple of 128"
    keep_per_block(keep, block)


if ENABLED:
    validate()


def describe() -> str:
    """The proof line: printed at start-up when RTX_MOD=1."""
    k = keep_per_block()
    return (f"MOD run layers={','.join(map(str, LAYERS))} keep={KEEP:g} ({k} of every {BLOCK} positions) "
            f"weight=2*sigmoid(r) routing=streaming-quota tau=prev-microbatch-quantile router_std={ROUTER_STD:g} "
            f"(MLP sublayers only; layers 0 and 10 dense)")


def init_router(num_layers: int, model_dim: int) -> Tensor:
    """[len(LAYERS), model_dim] fp32 router weights from a private generator: no draw from the global RNG."""
    g = torch.Generator(device="cpu").manual_seed(torch.initial_seed() ^ SEED_SALT)
    return ROUTER_STD * torch.randn(num_layers, model_dim, generator=g)


class Route(NamedTuple):
    idx: Tensor      # [T * keep] int64 positions that run the MLP, ascending
    mult: Tensor     # [T * keep] fp32 output weight 2 * sigmoid(score) of those positions (carries the router gradient)
    forced: Tensor   # 0-D int64: positions whose decision the quota reversed
    tau_next: Tensor  # 0-D fp32: the (1 - keep) quantile of this batch's scores, the next batch's threshold


def quota_decisions(scores: Tensor, tau: Tensor, k: int, block: int) -> tuple[Tensor, Tensor]:
    """(keep [T] bool, forced 0-D int64) of the streaming quota over blocks of `block` positions, k kept per block.

    Position j of a block is a candidate when scores > tau. Before either quota fills the decisions are the candidacy;
    from the first position after the one that fills a quota, every decision is the other side. The decision at j
    depends only on scores[block start .. j]. Each block keeps exactly k."""
    T = scores.numel()
    assert T % block == 0, f"{T} positions do not cut into blocks of {block}"
    cand = (scores > tau).view(T // block, block)
    kept = torch.cumsum(cand, dim=1, dtype=torch.int32)                      # candidates kept up to and including j
    pos = torch.arange(1, block + 1, device=scores.device, dtype=torch.int32)
    skipped = pos - kept
    full = (kept >= k) | (skipped >= block - k)                               # some quota is full at j
    first = torch.argmax(full.to(torch.int32), dim=1, keepdim=True)            # always exists: kept + skipped = block
    keeps_full = torch.gather(kept, 1, first) >= k                            # which quota filled first
    after = torch.arange(block, device=scores.device)[None, :] > first
    keep = torch.where(after, ~keeps_full, cand)
    forced = (after & (keep != cand)).sum()
    return keep.view(T), forced


def kept_positions(keep: Tensor, k: int, block: int) -> Tensor:
    """[T // block * k] int64 positions where keep is True, ascending, with a static shape (no nonzero): every block
    keeps exactly k, so a stable sort of each block (kept first) gives them in order. Deterministic."""
    T = keep.numel()
    rows = keep.view(T // block, block)
    order = torch.argsort((~rows).to(torch.int8), dim=1, stable=True)[:, :k]   # kept positions of each block, in order
    base = torch.arange(0, T, block, device=keep.device)[:, None]
    return (order + base).reshape(-1)


def threshold(scores: Tensor, n_keep: int) -> Tensor:
    """Midpoint between the n_keep-th and (n_keep + 1)-th largest score: exactly n_keep scores lie above it (no ties)."""
    top = torch.topk(scores, n_keep + 1, sorted=True).values
    return 0.5 * (top[n_keep - 1] + top[n_keep])


def route(normed: Tensor, router_w: Tensor, tau: Tensor, next_tau: bool, keep: float = KEEP,
          block: int = BLOCK) -> Route:
    """The routing of one layer. normed: [1, T, D] (the MLP's normed input); router_w: [D] fp32; tau: 0-D fp32.
    next_tau (training): also return this batch's quantile, the next batch's tau; validation holds tau (tau_next None)."""
    xin = normed.view(-1, normed.size(-1))
    T = xin.size(0)
    k = keep_per_block(keep, block)
    n_keep = T // block * k
    # fp32 scores (bf16 ones tie at the threshold); one fused reduction when compiled, no fp32 copy of the rows.
    scores = (xin.to(torch.promote_types(xin.dtype, torch.float32)) * router_w).sum(dim=-1)  # [T]
    detached = scores.detach()
    keep_mask, forced = quota_decisions(detached, tau, k, block)
    idx = kept_positions(keep_mask, k, block)
    mult = 2.0 * torch.sigmoid(scores.index_select(0, idx))
    return Route(idx, mult, forced, threshold(detached, n_keep) if next_tau else None)


def gather_rows(normed: Tensor, idx: Tensor) -> Tensor:
    """[1, n_keep, D] contiguous rows of the kept positions."""
    return normed.view(-1, normed.size(-1)).index_select(0, idx).view(1, idx.numel(), normed.size(-1))


def scatter_residual(x_scaled: Tensor, r: Route, mlp_out: Tensor, post: Tensor | None) -> Tensor:
    """x_scaled with the kept positions' weighted MLP outputs added: x + post * mult * f(x) on kept rows, x elsewhere.
    post None: the output already carries the post-lambda (fp8 training folds it into the down projection)."""
    y = mlp_out.view(-1, mlp_out.size(-1)) * r.mult[:, None].to(mlp_out.dtype)
    if post is not None:
        y = y * post
    return x_scaled.index_add(1, r.idx, y.view(1, *y.shape).to(x_scaled.dtype))
