"""Causal fixed-budget routing of layer 10 only. No target, label or future gate is a router input."""
import math

import torch

BLOCK = 1024
SKIP = BLOCK // 4
KEEP = BLOCK - SKIP


def calibration(scores):
    """Cutoff and tie fraction for future batches. Remain on device, including during training."""
    s = scores.detach().reshape(-1).float()
    k = s.numel() // 4
    q = s.sort().values[k - 1]
    fraction = (k - (s < q).sum()).float() / (s == q).sum().clamp_min(1)
    return torch.stack((q, fraction))


def decisions(scores, cutoff):
    """Exactly 256 skips in each 1024 positions. Force only after a budget fills."""
    s = scores.detach().float().reshape(-1, BLOCK)
    # A permutation of positions handles the constant coefficient at initialization.
    j = torch.arange(BLOCK, device=s.device)
    tie = ((j * 405 + 17) % BLOCK + 0.5) < cutoff[1] * BLOCK
    prefer = (s < cutoff[0]) | ((s == cutoff[0]) & tie)
    n = prefer.cumsum(1, dtype=torch.int32)
    # Inclusive prefix counts. Only one quota can overflow in a block.
    skip = (prefer & (n <= SKIP)) | (j + 1 - n > KEEP)
    return skip, prefer


def kept_rows(skip):
    """Stable fixed-shape compaction. No nonzero, CPU round trip or host-dependent shape."""
    skip = skip.reshape(-1, BLOCK)
    idx = torch.arange(skip.numel(), device=skip.device).view_as(skip)
    j = idx % BLOCK
    n = skip.cumsum(1)
    # A permutation of [0, BLOCK) in each row. Skipped indices form the unused tail.
    pos = torch.where(skip, KEEP + n - 1, j - n)
    return torch.empty_like(idx).scatter_(1, pos, idx)[:, :KEEP].reshape(-1)


def pack(x, rows):
    return x.index_select(1, rows)


def restore(x, rows, out):
    # All rows are unique. Gradients only flow through the retained entries.
    return torch.zeros_like(x).index_copy(1, rows, out)


class GateProbe:
    """Compare two compact interventions to the identical dense weights and tokens."""
    def __init__(self, device, seed):
        self.generator = torch.Generator(device=device).manual_seed(seed + 19217)
        self.sums = torch.zeros(8, dtype=torch.float64, device=device)

    @torch.no_grad()
    def observe(self, scores, cutoff, dense, evaluate):
        skip, prefer = decisions(scores, cutoff)
        gated = kept_rows(skip)
        # Uniform random subset per block, independent of all gates, tokens and labels.
        rand = torch.rand(skip.shape, generator=self.generator, device=skip.device)
        random_rows = rand.topk(KEEP, dim=1).indices.sort(1).values
        starts = torch.arange(skip.size(0), device=skip.device)[:, None] * BLOCK
        random_rows = (random_rows + starts).flatten()
        assert dense.numel() == skip.numel()

        def total(rows):
            losses = evaluate(rows)
            assert losses.numel() == dense.numel()
            return losses.double().sum()

        low, random = total(gated), total(random_rows)
        s = scores.reshape_as(skip).double()
        self.sums.add_(torch.stack((
            dense.double().sum(), low, random,
            (s * skip).sum(), (s * ~skip).sum(), (skip != prefer).sum(),
            skip.sum(), s.new_full((), skip.numel()),
        )))

    def report(self, expected, reference):
        values = self.sums.tolist()
        total, low, random, small, large, forced, skipped, n = values
        if n != expected or skipped * 4 != n or not all(map(math.isfinite, values)):
            raise RuntimeError(f"Invalid MoD totals: {self.sums.tolist()}")
        if abs(total / n - reference) > 1e-5:
            raise RuntimeError("Probe reference disagrees with official dense validation")
        return (f"MOD_PROBE tokens={int(n)} skipped={int(skipped)} dense={total/n:.7f} "
                f"gated={low/n:.7f} random={random/n:.7f} gated_delta={(low-total)/n:+.7f} "
                f"random_delta={(random-total)/n:+.7f} advantage={(random-low)/n:+.7f} "
                f"skip_abs_mu={small/skipped:.6f} keep_abs_mu={large/(n-skipped):.6f} "
                f"forced_fraction={forced/n:.6f}")
