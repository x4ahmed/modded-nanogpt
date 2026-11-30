"""n residual streams without mixing (RTX_HC_STREAMS, experiment/hc-streams): the plain-torch pieces.

Hyper-Connections (arXiv 2409.19606) / mHC (arXiv 2512.24880, eq. 7-8) with H_res = r * I: the residual
state is X = n streams (n, B, T, D). Each compute sublayer reads one mix of the streams and writes its
output back into every stream with a per-stream gain; nothing moves between streams. A ceiling probe:
unfused, plain torch ops on the 4-D state (model/gpt.py calls these behind `if self.hc_n:`).

  coefficients  rstd = rsqrt(mean_{n,D} X^2 + eps); h = rstd * einsum(X, phi) (the RMSNorm of the
                flattened streams times phi, without the normed tensor); H_pre = sigmoid(a_pre h_pre + b_pre),
                H_post = 2 sigmoid(a_post h_post + b_post), each (B, T, n) fp32
  read          u = sum_j H_pre_j X_j
  write         X <- r X + H_post y  (r: the resid lambda, the same on every stream; y: the sublayer output)
  readout       R(X) = mean_j X_j, fp32 accumulation. The mean (not HC's sum) keeps the n = 1 net at init:
                identical streams with H_post = 1 read out as the single stream, and every read goes
                through norm(), so the scale of sum_j H_pre_j does not matter.
  last layer    RTX_HC_STREAMS_LAST_LAYER = L: the streams live in layers 0..L only; right after layer L
                X collapses to R(X) and the later layers run the record's single-stream code.

Init (initial_bias): phi = 0, alpha = 0.01, b_post = 0 (H_post = 1), b_pre = logit(0.7) on stream
(s mod n) of sublayer s and logit(0.1) on the others, so the reads differ and the streams' gradients
break their symmetry from the first backward.
"""
import math

import torch
from torch import Tensor

from track_1_short.perf.residual_fusion import RMS_NORM_EPS

HC_PRE_MAIN, HC_PRE_OTHER = 0.7, 0.1
HC_ALPHA_INIT = 0.01


def _accumulation_dtype(x: Tensor) -> torch.dtype:
    """fp32 for bf16 / fp16 / fp32 states; fp64 stays fp64 (the CPU tests)."""
    return torch.promote_types(x.dtype, torch.float32)


def initial_bias(num_sublayers: int, n: int) -> Tensor:
    """[num_sublayers, 2n] fp32: the pre half logit(0.7) on stream (s mod n), logit(0.1) elsewhere; post 0."""
    logit = lambda p: math.log(p / (1 - p))
    bias = torch.zeros(num_sublayers, 2 * n)
    bias[:, :n] = logit(HC_PRE_OTHER)
    bias[torch.arange(num_sublayers), torch.arange(num_sublayers) % n] = logit(HC_PRE_MAIN)
    return bias


def coefficients(x: Tensor, phi: Tensor, alpha: Tensor, bias: Tensor) -> tuple[Tensor, Tensor]:
    """(H_pre, H_post), each (B, T, n) in the accumulation dtype, from the state x (n, B, T, D).

    phi: (n, D, 2n); alpha: (2,) = (pre, post); bias: (2n,) = (pre, post).
    """
    n = x.size(0)
    acc = _accumulation_dtype(x)
    rstd = torch.rsqrt(x.to(acc).square().mean(dim=(0, -1)) + RMS_NORM_EPS)       # (B, T)
    h = torch.einsum("nbtd,ndk->btk", x, phi).to(acc) * rstd.unsqueeze(-1)         # (B, T, 2n)
    pre = torch.sigmoid(alpha[0] * h[..., :n] + bias[:n])
    post = 2 * torch.sigmoid(alpha[1] * h[..., n:] + bias[n:])
    return pre, post


def lanes(coef: Tensor, dtype: torch.dtype) -> Tensor:
    """(B, T, n) coefficients as (n, B, T, 1) in the state's dtype, to broadcast over the streams."""
    return coef.to(dtype).permute(2, 0, 1).unsqueeze(-1)


def read(x: Tensor, pre: Tensor) -> Tensor:
    """u = sum_j H_pre_j X_j: (B, T, D)."""
    return (lanes(pre, x.dtype) * x).sum(dim=0)


def write(x: Tensor, r: Tensor, post: Tensor, y: Tensor) -> Tensor:
    """X <- r X + H_post y: r a 0-D lambda or a per-token (B, T, 1) coefficient, y (B, T, D)."""
    return r * x + lanes(post, x.dtype) * y


def effective_last_layer(last_layer: int) -> int:
    """RTX_HC_STREAMS_LAST_LAYER: layer 7 has no compute sublayer (it only rescales and injects, which
    commute with the mean readout), so streams through layer 7 are streams through layer 6, collapsed after
    it (as RTX_HC_DELTA_LAST_LAYER on experiment/hc-delta)."""
    return 6 if last_layer == 7 else last_layer


def readout(x: Tensor) -> Tensor:
    """R(X) = mean over the streams, accumulated in fp32, in the state's dtype: (B, T, D)."""
    return x.mean(dim=0, dtype=_accumulation_dtype(x)).to(x.dtype)
