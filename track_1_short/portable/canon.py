"""Four independent depthwise coefficients per channel, including the current position."""
from importlib.util import find_spec

import torch

if find_spec("triton") is not None:
    from track_1_short.perf.kernels.canon import launch


def segment_ids(cu, tokens):
    # cu starts at zero and is padded with the terminal token index. No host sync.
    positions = torch.arange(tokens, device=cu.device, dtype=cu.dtype)
    return torch.searchsorted(cu.contiguous(), positions, right=True, out_int32=True)


def reference(x, taps, ids):
    y = x + x * taps[0]
    pos = torch.arange(len(ids), device=ids.device)
    for lag in (1, 2, 3):
        valid = (pos >= lag) & (ids == ids.roll(lag))
        y = y + torch.where(valid[:, None], x.roll(lag, 0), 0.) * taps[lag]
    return y


def mix(x, taps, ids):
    if x.is_cuda:
        return launch(x, taps, ids, None)
    return reference(x, taps, ids)


def mix_backward(x, taps, ids, dy):
    if x.is_cuda:
        return launch(x, taps, ids, dy.contiguous())
    dx = dy + dy * taps[0]
    dw = [(dy * x).sum(0)]
    pos = torch.arange(len(ids), device=ids.device)
    for lag in (1, 2, 3):
        valid = (pos + lag < len(ids)) & (ids == ids.roll(-lag))
        future = torch.where(valid[:, None], dy.roll(-lag, 0), 0.)
        dw.append((future * x).sum(0))
        dx = dx + future * taps[lag]
    return dx, torch.stack(dw)


class Canon(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, taps, ids):
        ctx.save_for_backward(x, taps, ids)
        return mix(x, taps, ids)

    @staticmethod
    def backward(ctx, dy):
        dx, dw = mix_backward(*ctx.saved_tensors, dy)
        return dx, dw, None
