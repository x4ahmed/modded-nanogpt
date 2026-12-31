"""Idea 2 on the #461 + #464 port: Token Superposition Training early in training (arXiv 2605.06546).

The paper (Peng, Gigant, Quesnelle, 2026; Appendix A code): in a first phase, the token stream is cut into
non-overlapping bags of s tokens; each bag's input embeddings are averaged into ONE position, so the model runs on a
sequence s times shorter, and each position predicts the NEXT bag with the multi-hot cross-entropy
    L = (1/s) * sum_{i<s} CE(z, t_{bag+1, i})  =  logsumexp(z) - mean_i z[t_{bag+1, i}]
on the model's own head (no extra parameters). Bag j holds tokens [js, js + s); its targets are the next-token targets
at js + s - 1 ... js + 2s - 2 (labels shifted by s - 1), i.e. tokens js + s ... js + 2s - 1; targets past the end of
the sequence are ignored. Then training reverts to the normal objective on the same parameters (the "recovery").

Here the phase is steps [0, RTX_TST_END) of the record's schedule; outside it nothing changes.

Choices (user 2026-12-31: build every variant of the budget, s / phase and extras; the paper's bag loss with the
record's extra losses off):
  RTX_TST=1                   on (default off: the record's training exactly)
  RTX_TST_S=4                 bag size s (paper's robust range 4-8)
  RTX_TST_END=416             first step after the phase (416 = #461's stage-0 end, 28% of 1495 steps; 208 = half)
  RTX_TST_BUDGET=time         time: the paper's equal-FLOPs setting -- each phase step reads s x the stage's tokens
                              (a bigger stage-0 batch from the same token stream; README rule 1 allows batch size
                              changes), so a bag sequence is as long as the record's token sequence.
                              data: own adaptation -- the phase reads the record's tokens, so its steps run on s x
                              fewer positions (cheaper steps, the paper's equal-data comparison).
  RTX_TST_EXTRAS=mean         #461's other per-token lookups -- the hashed bigram/trigram embedding and the value
                              embeddings (layers 1, 2, 8, 10): mean = averaged over the bag like the input embedding
                              (both tables keep learning); off = zeros in the phase (no table input; their update
                              events still run, on a zero gradient, so only weight decay touches them).
Fixed, as the paper (user: "paper's bag loss, extras off"): the phase loss is the bag loss above on the main head
over the record's softcapped logits 23 * sigmoid((z + 5) / 7.5); #461's multi-token targets, prefix loss and copy
head (CPLM) are off in the phase and return after it.

Own adaptations (the paper does not cover them; labelled here):
  - the <copy> column (COPY_TOKEN_ID, the CPLM gate) is left out of the phase softmax, so the copy gate is not trained
    toward zero while the copy head is off (the record's LM part renormalizes without it too);
  - the phase logits use the bf16 lm_head (the record's fp8 CE kernels assume one target per position);
  - document boundaries in bag units: a document starting at raw position b starts at bag b // s (a bag that
    straddles a boundary belongs to the later document; its earlier tokens are input only);
  - RTX_TST_BUDGET=data with s not dividing the microbatch: the microbatch keeps the largest multiple of 128 * s raw
    tokens (s=6: 16128 of 16384 tokens, the last 256 are skipped) -- the attention masks and MoE kernels need
    128-position blocks;
  - RTX_TST_BUDGET=time chops documents at s x the stage's max length (so bag documents have the record's lengths);
  - the summed bag loss of a microbatch is backpropagated as the record sums token losses (no extra scale).
"""
import math
import os
from typing import NamedTuple

import torch
from torch import Tensor

ENABLED = os.environ.get("RTX_TST") == "1"
BAG = int(os.environ.get("RTX_TST_S", "4"))
END = int(os.environ.get("RTX_TST_END", "416"))
BUDGET = os.environ.get("RTX_TST_BUDGET", "time")
EXTRAS = os.environ.get("RTX_TST_EXTRAS", "mean")

assert BAG >= 2 and END >= 2, (BAG, END)
assert BUDGET in ("time", "data"), BUDGET
assert EXTRAS in ("mean", "off"), EXTRAS

BLOCK = 128  # positions per attention block (portable/attention.py) and MoE tile


class SuperposeArgs(NamedTuple):
    """One bag microbatch, for GPT.forward(superpose=...) (a NamedTuple: torch.compile traces it as a tuple)."""
    bag: int              # s
    seqlens: Tensor       # int32 cu_seqlens in bag units, padded with num_bags (the mask builder reads it)
    targets: Tensor       # [num_bags, s] int64 next-bag targets, -1 = past the end
    extras: bool          # bag-average the n-gram and value embeddings (False: zeros)
    # The bag count is targets.size(0): no property here, torch.compile does not trace NamedTuple properties.


def in_phase(step: int, enabled: bool = ENABLED, end: int = END) -> bool:
    return enabled and step < end


def read_size(batch_size: int, max_seq_len: int, bag: int = BAG, budget: str = BUDGET) -> tuple[int, int, int]:
    """(tokens, max document length, attention-segment cap) a phase step reads: the record's, or s x all three on
    the time budget (so the bag sequence has the record's token-sequence shape)."""
    from track_1_short.config import VIRTUAL_SEQ_CAP
    if budget == "time":
        return batch_size * bag, max_seq_len * bag, VIRTUAL_SEQ_CAP * bag
    return batch_size, max_seq_len, VIRTUAL_SEQ_CAP


def step_read_size(step: int, batch_size: int, max_seq_len: int) -> tuple[int, int, int]:
    """What the loader reads at `step`: read_size in the phase, the record's batch otherwise."""
    if in_phase(step):
        return read_size(batch_size, max_seq_len)
    from track_1_short.config import VIRTUAL_SEQ_CAP
    return batch_size, max_seq_len, VIRTUAL_SEQ_CAP


def phase_microbatch_count(rank_tokens: int, bag: int = BAG) -> int:
    """Microbatches of a phase rank slice: the fewest with at most MAX_MICROBATCH_TOKENS bags each."""
    from track_1_short.portable.config import MAX_MICROBATCH_TOKENS
    n = max(1, math.ceil(rank_tokens / bag / MAX_MICROBATCH_TOKENS))
    assert rank_tokens % n == 0, (rank_tokens, n)
    return n


def raw_microbatch_tokens(rank_tokens: int, num_microbatches: int, bag: int = BAG) -> int:
    """Raw tokens each phase microbatch keeps: whole 128-bag blocks."""
    mb = rank_tokens // num_microbatches
    return mb // (BLOCK * bag) * (BLOCK * bag)


def bag_seqlens(cum_lengths: Tensor, num_raw: int, bag: int) -> Tensor:
    """Segment ends (raw, last = num_raw) -> bag segment ends (last = num_raw // bag), boundaries at b // bag."""
    ends = torch.div(cum_lengths.to(torch.int64), bag, rounding_mode="floor")
    ends = torch.unique_consecutive(ends[(ends > 0) & (ends < num_raw // bag)])
    return torch.cat([ends, torch.tensor([num_raw // bag], dtype=torch.int64)])


def bag_targets(targets: Tensor, bag: int) -> Tensor:
    """[T] next-token targets -> [T // bag, bag]: bag j's row is targets[j*s + s - 1 ... j*s + 2s - 2], -1 past T."""
    T = targets.numel()
    assert T % bag == 0
    shifted = torch.cat([targets[bag - 1:], targets.new_full((bag - 1,), -1)])
    return shifted.view(T // bag, bag)


def bag_mean(t: Tensor, bag: int, dim: int = 0) -> Tensor:
    """Average consecutive groups of `bag` along `dim` (sum in fp32, / s, back to t's dtype; Appendix A)."""
    shape = t.shape
    grouped = t.reshape(*shape[:dim], shape[dim] // bag, bag, *shape[dim + 1:])
    return (grouped.float().sum(dim + 1) / bag).to(t.dtype)


LOSS_CHUNK = 2048  # bag rows per logits chunk: [2048, 50304] fp32 is 0.4 GB


def _softcapped(x: Tensor, w: Tensor, copy_col: int) -> tuple[Tensor, Tensor]:
    """(logits with <copy> at -inf, sigmoid) for one chunk: the record's 23 * sigmoid((x @ W + 5) / 7.5)."""
    sig = torch.sigmoid((x @ w).to(torch.promote_types(x.dtype, torch.float32)).add(5).div(7.5))
    copy = torch.arange(sig.size(1), device=sig.device) == copy_col
    return (23 * sig).masked_fill(copy, float("-inf")), sig


def _multi_hot(targets: Tensor, vocab: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """([N, V] fp32 weights 1/count on each valid target (repeats add up), [N] count)."""
    valid = targets >= 0
    count = valid.sum(1)
    weight = valid.float() / count.clamp_min(1)[:, None]
    hot = torch.zeros(targets.size(0), vocab, dtype=dtype, device=targets.device)
    return hot.scatter_add_(1, targets.clamp_min(0), weight.to(dtype)), count


class _BagCE(torch.autograd.Function):
    """Per-bag multi-hot CE, chunked over rows; the backward recomputes each chunk's logits, so no [N, V] tensor is
    kept (own adaptation for memory; the math is the paper's loss)."""

    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor, targets: Tensor, copy_col: int, chunk: int):
        wx = w.type_as(x)
        out = []
        for lo in range(0, x.size(0), chunk):
            logits, _ = _softcapped(x[lo:lo + chunk], wx, copy_col)
            hot, count = _multi_hot(targets[lo:lo + chunk], logits.size(1), logits.dtype)
            loss = logits.logsumexp(-1) - (logits.masked_fill(hot == 0, 0) * hot).sum(1)
            out.append(torch.where(count > 0, loss, torch.zeros_like(loss)))
        ctx.save_for_backward(x, w, targets)
        ctx.copy_col, ctx.chunk = copy_col, chunk
        return torch.cat(out)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x, w, targets = ctx.saved_tensors
        wx = w.type_as(x)
        gx, gw = [], torch.zeros(w.shape, dtype=torch.promote_types(w.dtype, torch.float32), device=w.device)
        for lo in range(0, x.size(0), ctx.chunk):
            xc = x[lo:lo + ctx.chunk]
            logits, sig = _softcapped(xc, wx, ctx.copy_col)
            hot, count = _multi_hot(targets[lo:lo + ctx.chunk], logits.size(1), logits.dtype)
            # d loss / d logits = softmax - multi-hot (0 on rows with no target); then through the softcap
            g = (logits.softmax(-1) - hot) * (grad_out[lo:lo + ctx.chunk] * (count > 0))[:, None]
            g = g * (23 / 7.5) * sig * (1 - sig)
            g = g.to(x.dtype)  # bf16 GEMMs in training, as the record's head
            gx.append(g @ wx.T)
            gw += (xc.T @ g).to(gw.dtype)
        return torch.cat(gx), gw.to(w.dtype), None, None, None


def bag_loss(x: Tensor, lm_weight: Tensor, targets: Tensor, copy_col: int, chunk: int = LOSS_CHUNK) -> Tensor:
    """Per-bag multi-hot CE over the record's softcapped logits, <copy> left out. x: [N, D] normed final hidden state;
    lm_weight: [D, V] (CastedLinearT layout); targets: [N, s], -1 = ignored. Returns [N] fp32 (0 where no target)."""
    return _BagCE.apply(x, lm_weight, targets, copy_col, chunk)


def describe(bag: int = BAG, end: int = END, budget: str = BUDGET, extras: str = EXTRAS) -> str:
    return (f"TST run bag={bag} phase_steps=0-{end - 1} budget={budget} extras={extras} loss=bag-mce "
            f"(mtp/prefix/copy off in the phase)")


def phase_microbatches(rank_slice, num_microbatches: int, staging, device, bag: int = BAG,
                       extras: bool = EXTRAS == "mean"):
    """One rank slice of a phase step -> [(raw Batch, SuperposeArgs)] per microbatch. The raw batch (inputs, n-gram
    ids, raw document ends) feeds the lookups; the args carry the bag-level document ends and next-bag targets."""
    from track_1_short.portable.data import _upload, cut_boundaries, microbatch_cu_seqlens_rows
    T = rank_slice.inputs.numel()
    assert T % num_microbatches == 0
    mb = T // num_microbatches
    keep = raw_microbatch_tokens(T, num_microbatches, bag)
    assert keep > 0, f"a {mb}-token microbatch holds no whole block of {BLOCK} bags of {bag}"
    num_bags = keep // bag
    rows = microbatch_cu_seqlens_rows(num_bags)
    out = []
    for m in range(num_microbatches):
        lo, hi = m * mb, m * mb + keep
        ids = torch.cat([rank_slice.ngram_ids[lo:hi], rank_slice.ngram_ids[T + lo:T + hi]])
        cuts = cut_boundaries(rank_slice.cum_lengths, lo, hi)
        batch = _upload(rank_slice.inputs[lo:hi], rank_slice.targets[lo:hi], cuts, ids, keep,
                        microbatch_cu_seqlens_rows(keep), staging)
        ends = bag_seqlens(cuts, keep, bag)
        assert len(ends) < rows
        cum = torch.full((rows,), num_bags, dtype=torch.int32)
        cum[0] = 0
        cum[1:len(ends) + 1] = ends.to(torch.int32)
        targets = bag_targets(rank_slice.targets[lo:hi].to(torch.int64), bag)
        out.append((batch, SuperposeArgs(bag, cum.to(device), targets.to(device), extras)))
    return out
