"""An isolated two-update learning-rate change on the RTX #422 dense layer 10."""
import random

import torch

MATRIX = 6
FIRST, LAST = 361, 410  # printed (one-based) updates
WIDTH = 4
EARLIEST, LATEST = FIRST + WIDTH - 1, LAST - 1
SCALE = 0.90


def random_start(seed):
    # No draws from the trainer's CPU or GPU generators.
    return random.Random(seed).randint(EARLIEST, LATEST)


def observation(grad, previous):
    """Same FP32 per-matrix reductions as pulse-probe, before this step's ANVIL."""
    x = grad.float()
    squares = (x * x).flatten(1).sum(dim=1)
    g = x[MATRIX]
    denom = torch.sqrt(squares[MATRIX].double() * (previous * previous).sum().double())
    total = squares.double().sum()
    valid = (denom > 0) & (total > 0)
    cosine = (g * previous).sum().double() / denom.clamp_min(1e-100)
    share = squares[MATRIX].double() / total.clamp_min(1e-100)
    return torch.stack((cosine.clamp(-1, 1), share, valid.double()))


class AdaptivePulse:
    """Installed only after reset. One call for each optimizer bank, in eager Python."""

    def __init__(self, mode, seed, bank_update, device):
        if mode not in ("adaptive", "random") or seed is None:
            raise ValueError("Choose adaptive or random and provide TRAIN_SEED")
        self.mode = mode
        self.original = bank_update
        self.update = 0
        self.previous = None
        self.random_at = random_start(seed) if mode == "random" else None
        self.start = torch.zeros((), dtype=torch.int64, device=device)
        self.history = torch.empty((LAST - FIRST + 1, 3), dtype=torch.float64, device=device)
        self.before = []
        self.after = []

    @torch.no_grad()
    def __call__(self, bank):
        if bank.label == "mlp_bank":
            self.update += 1
            if FIRST - 1 <= self.update <= LAST + 1:
                self._apply(bank)
        return self.original(bank)

    def _apply(self, bank):
        t = self.update
        lr = bank.eff_lr.flatten()
        if bank.grad.shape[0] != lr.numel() or not bank.eff_lr.is_contiguous():
            raise RuntimeError("Unexpected per-matrix LR layout")
        self.before.append(lr.clone())
        if FIRST <= t <= LAST:
            i = t - FIRST
            self.history[i].copy_(observation(bank.grad, self.previous))
            if EARLIEST <= t <= LATEST:
                c, share, valid = self.history[i + 1 - WIDTH:i + 1].mean(0).unbind()
                eligible = (valid == 1) & (c < -0.80) & (share > 0.55)
                if self.mode == "random":
                    eligible = t == self.random_at
                # A latch on device. No synchronization or decision from a future batch.
                self.start.add_(((self.start == 0) & eligible).long() * t)
            if t >= EARLIEST:
                active = (self.start == t) | (self.start == t - 1)
                # The optimizer stages fresh per-matrix rates every step. eff_lr
                # also scales the existing cautious decay term for this matrix.
                lr[MATRIX].mul_(1.0 - active.float() * (1.0 - SCALE))
        self.previous = bank.grad[MATRIX].to(torch.float32, copy=True) if t < LAST else None
        self.after.append(lr.clone())

    def audit(self):
        """Check the actual staged LR, including untouched slots and recovery at 411."""
        if self.update < LAST + 1 or len(self.before) != LAST - FIRST + 3:
            raise RuntimeError("Incomplete pulse observation interval")
        before, after = torch.stack(self.before).cpu(), torch.stack(self.after).cpu()
        obs = self.history.cpu()
        if not (torch.isfinite(obs).all() and torch.isfinite(before).all()
                and (before[:, MATRIX] > 0).all()):
            raise RuntimeError("Invalid pulse signal or LR")
        matches = {}
        for t in range(EARLIEST, LATEST + 1):
            i = t - FIRST
            c, share, valid = obs[i + 1 - WIDTH:i + 1].mean(0).tolist()
            if valid == 1 and c < -0.8 and share > 0.55:
                matches[t] = (c, share)
        start = int(self.start.item())
        if start != (self.random_at or next(iter(matches), 0)):
            raise RuntimeError("Pulse timing disagrees with observation history")
        expected = before.clone()
        if start:
            i = start - FIRST + 1
            expected[i:i + 2, MATRIX] *= SCALE
        torch.testing.assert_close(after, expected, rtol=0, atol=0)
        audit = dict(mode=self.mode, matrix=MATRIX, start=start, count=2 if start else 0,
                     flags=len(matches), first_flag=next(iter(matches), 0), recovery=True)
        if start:
            audit.update(base=before[i:i + 3, MATRIX].tolist(), applied=after[i:i + 3, MATRIX].tolist(),
                         cosine=float(obs[i - WIDTH:i, 0].mean()), share=float(obs[i - WIDTH:i, 1].mean()))
        return audit
