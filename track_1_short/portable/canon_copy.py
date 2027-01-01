"""Canonical copy mass (RTX_CANON_COPY=1): the final validation's canonical mask covers the whole mixture.

Record #350's canonical mask drops, at the final validation, the tokens GPT-2's tokenizer never emits after the current
token. The #464 trainer applies it to the LM logits only (perf/kernels/cplm.py, cplm_loss): the copy pointer's mass on
a dropped token, and the #461 continuation's, stay on that impossible token. With this knob every part of the mixture
loses its mass on dropped tokens and the distribution is renormalized over the tokens that can occur:

    p(v)  = (1 - w) [p_t(v) A + alpha ptr(v)] + w cont(v),        A = 1 - alpha (1 - a_sink)
    p'(v) = p(v) [v not dropped] / (1 - lost),                   lost = sum of p over the dropped tokens
          = (1 - w) A d_lm + (1 - w) alpha d_ptr + w d_cont

d_lm, d_ptr, d_cont: each part's mass on the dropped tokens (the LM's is ~e^-60 after the record's -60 fill; the pointer's
from a second pass of the pointer kernel, the continuation's from the continuation kernel, both in cplm.py). For a
target that can occur this only raises p(y): the loss cannot go up if the mask is right. A dropped target gets zero
(every part); `dropped_targets` in the diagnostics counts them and must be 0.

Where the gain can come from: only the pointer. The continuation proposes x[j] only when its suffix match has length
>= 1, i.e. x[j - 1] == x[i], so every pair (x[i], x[j]) it proposes already occurred in this document, and a correct
mask never drops an occurring pair: d_cont must be 0, and is kept as a check of the mask on real text. The pointer
copies any earlier x[j] whatever precedes it, so its mass can sit on dropped pairs. The LM's part is ~e^-75 (nothing).

Only the final validation has a mask (canonical_mask.py fills it at the last step), so training and every earlier
validation are untouched; the validation forwards are off the clock. Knob off: no buffer, the trainer is unchanged.

This module is torch only (CPU tests); the kernels are in perf/kernels/cplm.py. Source: the idea review of 2027-01-01
(idea 3); not in any upstream PR found (searched 2027-01-01).
"""
import os

import torch

ENABLED = os.environ.get("RTX_CANON_COPY", "0") == "1"

# Sums over the final validation's tokens (float64), in this order.
DIAG_FIELDS = ("tokens", "nll_base", "nll_new", "gain", "lost", "lost_lm", "lost_ptr", "lost_cont", "dropped_targets",
               "rows_with_loss", "ptr_check")   # rows_with_loss: rows where the pointer or the continuation lost mass


def describe() -> str:
    return ("CANON_COPY run: the final validation drops the copy pointer's (and, as a mask check, the continuation's) mass "
            "on non-canonical tokens and renormalizes (RTX_CANON_COPY=1)")


def mask_bits(mask_u8: torch.Tensor) -> torch.Tensor:
    """[V, V/8] uint8 (bit s of byte b = token 8b + s, as cplm_loss reads it) -> [V, V] bool."""
    shifts = torch.arange(8, dtype=torch.uint8, device=mask_u8.device)
    return ((mask_u8[:, :, None] >> shifts) & 1).view(mask_u8.size(0), -1).bool()


def renormalized(p_t, alpha, a_sink, p_copy, freq, w, d_lm, d_ptr, d_cont, target_dropped):
    """Target probability of the mixture without its mass on dropped tokens, renormalized (all [rows], fp32).

    p_t: the LM over the real vocabulary at the target; alpha: the <copy> slot's mass; a_sink: the pointer's sink mass;
    p_copy: the pointer's mass on the target; freq, w: the continuation's target frequency and weight; d_lm, d_ptr,
    d_cont: the LM's (over the real vocabulary), the pointer's and the continuation's mass on dropped tokens;
    target_dropped: whether the target itself is dropped. Returns (p', lost_lm, lost_ptr, lost_cont)."""
    # The numerator is cplm_loss's p, term for term and in the same order, so a row without lost mass keeps its exact
    # fp32 value (the gain is then exactly 0, not rounding).
    lm_w = 1.0 - alpha * (1.0 - a_sink)
    keep = ~target_dropped
    copy_mass = (1.0 - w) * alpha * torch.where(keep, p_copy, 0.0) + w * torch.where(keep, freq, 0.0)
    num = (1.0 - w) * torch.where(keep, p_t, 0.0) * lm_w + copy_mass
    lost_lm = (1.0 - w) * lm_w * d_lm
    lost_ptr = (1.0 - w) * alpha * d_ptr
    lost_cont = w * d_cont
    lost = lost_lm + lost_ptr + lost_cont
    return num / (1.0 - lost).clamp_min(1e-6), lost_lm, lost_ptr, lost_cont


# ---- references (dense torch, small inputs): the CPU tests and the GPU check of the kernels ----

def pointer_reference(q, k, s0, input_seq, target_seq, dstart, L, dropped, chunk=2048):
    """The validation pointer (cplm.py _copy_fwd_kernel, one shift, no lookback cap): query i attends to j < i of its own
    document with j >= (i // L) * L - L, plus the sink s0[i]; it copies input_seq[j]. Returns p_copy (mass on
    target_seq[i]) and d_ptr (mass on tokens dropped after input_seq[i]); dropped: [V, V] bool. Rows in chunks."""
    N, d = q.shape
    kf = k.float()
    cols = torch.arange(N, device=q.device)
    tok = input_seq.long()
    p_copy, d_ptr = [], []
    for lo in range(0, N, chunk):
        i = cols[lo:lo + chunk]
        s = (q[lo:lo + chunk].float() @ kf.T) * d ** -0.5
        band_lo = (i // L) * L - L
        valid = (cols[None, :] < i[:, None]) & (cols[None, :] >= dstart[lo:lo + chunk, None].long()) \
            & (cols[None, :] >= band_lo[:, None])
        s = torch.where(valid, s, float("-inf"))
        attn = torch.cat([s0[lo:lo + chunk].float()[:, None], s], dim=1).softmax(dim=1)[:, 1:]
        hit = tok[None, :] == target_seq[lo:lo + chunk, None].long()
        drop = dropped[tok[lo:lo + chunk]][:, tok]     # [i, j]: the token at j is dropped after the token at i
        p_copy.append((attn * hit).sum(1))
        d_ptr.append((attn * drop).sum(1))
    return torch.cat(p_copy), torch.cat(d_ptr)


def continuation_reference(x, y, dstart, dropped, max_depth=16):
    """The #461 continuation (cplm.py _continuation): the longest suffix (<= 16 tokens) of x[..i] that also ends at some
    j - 1 with start < j < i, all such j tied at that length; their continuations x[j] give freq (share equal to y[i]),
    d_cont (share dropped after x[i]) and the weight 0.5 (best / 16) ** 2.5. Python loop: small inputs only."""
    N = x.numel()
    xs, ys = x.tolist(), y.tolist()
    freq, weight, drop = torch.zeros(N), torch.zeros(N), torch.zeros(N)
    for i in range(N):
        start = int(dstart[i])
        best, conts = 0, []
        for j in range(start + 1, i):
            length = 0
            for d in range(max_depth):
                if j - d - 1 < start + 0 or not (j > start + d) or not (i >= start + d):
                    break
                if xs[j - d - 1] != xs[i - d]:
                    break
                length += 1
            if length == 0:
                continue
            if length > best:
                best, conts = length, [xs[j]]
            elif length == best:
                conts.append(xs[j])
        if conts:
            freq[i] = sum(c == ys[i] for c in conts) / len(conts)
            drop[i] = sum(bool(dropped[xs[i], c]) for c in conts) / len(conts)
        k = best / 16
        weight[i] = 0.5 * k * k * k ** 0.5
    return freq, weight, drop
