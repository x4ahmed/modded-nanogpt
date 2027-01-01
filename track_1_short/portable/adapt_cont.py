"""Adaptive continuation weight per document (RTX_ADAPT_CONT=1), at validation.

#461 mixes the document-local continuation into the validation distribution with a fixed weight of the match length:

    p(y) = (1 - w) q(y) + w freq(y),   w = 0.5 (best / 16) ** 2.5

(q: the CPLM mixture of the LM and the copy pointer; freq: the share of the longest suffix match's continuations equal
to y; perf/kernels/cplm.py, cplm_loss). Documents repeat themselves by different amounts (code, lists, prose), so one
formula cannot fit all. With this knob the validation runs K fixed experts, the #461 weight times c_k,

    p_k(y) = (1 - w_k) q(y) + w_k freq(y),   w_k = min(c_k w, W_MAX)

and predicts with their Bayesian mixture inside each document: the posterior of expert k at token i is its prior times
the probability it gave every earlier target of the same document,

    p(y_i) = sum_k pi_k(i) p_k(y_i),   pi_k(i) ∝ prior_k prod_{dstart <= t < i} p_k(y_t)

Causal: token i reads only targets t < i (y_t = x_{t+1}, already seen). No parameters, no training change; only the
validation NLL changes, and validation forwards are off the clock. Per document the mixture's total loss is at most
the best expert's plus -log prior_k (Bayes); experts agree wherever w = 0 (no match), so those tokens cost nothing.

Own adaptations (the review named the idea, not these): the experts are multiples of #461's weight (SCALES), capped at
W_MAX; the prior puts PRIOR_BASE on c = 1 (the record's formula) and splits the rest evenly; the posterior restarts at
every document start of a validation forward (as the pointer and the continuation do). Knob off: the trainer is
unchanged.
"""
import os

import torch

ENABLED = os.environ.get("RTX_ADAPT_CONT", "0") == "1"
SCALES = tuple(float(v) for v in os.environ.get("RTX_ADAPT_SCALES", "0,0.5,1,1.5,2").split(","))
PRIOR_BASE = float(os.environ.get("RTX_ADAPT_PRIOR", "0.5"))
W_MAX = 0.95

# Final-validation sums (float64): then per expert the NLL sum and the posterior-weight sum.
DIAG_HEAD = ("tokens", "nll_base", "nll_mix", "gain", "matched", "base_check")


def validate(scales=SCALES, prior_base=PRIOR_BASE):
    assert len(scales) >= 2 and len(set(scales)) == len(scales), scales
    assert all(c >= 0 for c in scales) and 1.0 in scales, "the experts must include the record's formula (c = 1)"
    assert 0 < prior_base < 1, prior_base


if ENABLED:
    validate()


def diag_size(k=len(SCALES)):
    return len(DIAG_HEAD) + 2 * k


def log_prior(scales=SCALES, prior_base=PRIOR_BASE, dtype=torch.float64, device=None):
    rest = (1.0 - prior_base) / (len(scales) - 1)
    return torch.tensor([prior_base if c == 1.0 else rest for c in scales], dtype=dtype, device=device).log()


def describe() -> str:
    return (f"ADAPT_CONT run: validation continuation weight = Bayesian mixture per document of {len(SCALES)} experts "
            f"w_k = min(c_k * w_461, {W_MAX}), c = {','.join(f'{c:g}' for c in SCALES)}, prior {PRIOR_BASE:g} on c=1 "
            f"(RTX_ADAPT_CONT=1)")


def expert_log_probs(q, freq, w, scales=SCALES):
    """[N] CPLM target probability q, continuation frequency freq, #461 weight w -> [N, K] log p_k(y) (float64)."""
    c = torch.tensor(scales, dtype=torch.float64, device=q.device)
    wk = (w.double()[:, None] * c[None, :]).clamp(max=W_MAX)
    p = (1.0 - wk) * q.double()[:, None] + wk * freq.double()[:, None]
    return p.clamp_min(1e-30).log()


def mixture(logp, dstart, prior):
    """logp [N, K] (float64), dstart [N] (each row's document start), prior [K] (log) -> (nll [N], posterior [N, K]).

    S_k(i) = sum of logp_k over the rows dstart[i] <= t < i: an exclusive prefix sum minus its value at the start."""
    excl = logp.cumsum(0) - logp
    past = excl - excl.index_select(0, dstart.long())
    log_post = prior[None, :] + past
    log_post = log_post - log_post.logsumexp(1, keepdim=True)
    nll = -(log_post + logp).logsumexp(1)
    return nll, log_post.exp()
