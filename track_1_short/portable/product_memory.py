"""Content-addressed memory. A pair of subkey indices names one trainable value."""
import math

import torch
from torch import nn
import torch.nn.functional as F


def product_topk(scores, k):
    # [2, tokens, side]. A top-k sum must use a top-k entry on each side
    # (up to ties). Score just k*k pairs, never tokens x side**2.
    a, b = scores.topk(k, dim=-1)
    if a.dtype in (torch.float16, torch.bfloat16):
        a = a.float()
    pairs = a[0, :, :, None] + a[1, :, None, :]
    logits, which = pairs.flatten(1).topk(k, dim=-1)
    rows = b[0].gather(1, which // k) * scores.size(-1) + b[1].gather(1, which % k)
    return logits, rows


class ProductMemory(nn.Module):
    def __init__(self, width, side=256, key_dim=32, value_dim=256, k=4):
        super().__init__()
        assert 1 <= k <= side
        self.k = k
        # A separate CPU stream leaves the control's RNG state intact.
        rng = torch.Generator().manual_seed(torch.initial_seed() ^ 0x504B4D)

        def weight(shape, std):
            return nn.Parameter(torch.empty(shape).normal_(std=std, generator=rng))

        self.query = weight((2 * key_dim, width), width ** -0.5)
        self.keys = weight((2, side, key_dim), 1.)
        self.values = weight((side * side, value_dim), 0.1)
        self.out = weight((width, value_dim), value_dim ** -0.5)

    def retrieve(self, x):
        dim = self.keys.size(-1)
        q = F.linear(x, self.query.to(x.dtype)).view(-1, 2, dim).transpose(0, 1)
        # Scaled cosine similarity bounds the logits despite changes in query/key norm.
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        q = F.normalize(q.to(acc), dim=-1).to(x.dtype)
        keys = F.normalize(self.keys.to(acc), dim=-1).to(x.dtype)
        scores = torch.bmm(q, keys.transpose(1, 2))
        logits, rows = product_topk(scores, self.k)
        gates = (logits * math.sqrt(dim)).softmax(-1)
        v = (self.values[rows] * gates.unsqueeze(-1)).sum(1)
        return F.linear(v.to(x.dtype), self.out.to(x.dtype))

    def forward(self, x):
        flat = x.reshape(-1, x.size(-1))
        # Training fits one tile. Bound temporary storage on the 262144-token validation pass.
        if flat.size(0) <= 32768:
            return self.retrieve(flat).view_as(x)
        return torch.cat([self.retrieve(t) for t in flat.split(32768)]).view_as(x)
