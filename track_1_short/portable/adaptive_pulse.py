"""An isolated two-update learning-rate change on the RTX #422 dense layer 10."""
import random

import torch

MATRIX = 6
FIRST, LAST = 361, 410  # printed (one-based) updates
WIDTH = 4
EARLIEST, LATEST = FIRST + WIDTH - 1, LAST - 1
SCALES = dict(adaptive=.90, random=.90, fixed=.90, deep=.75, boost=1.10,
              repeat=.90, random3=.90, observe=1.)
OFFSETS = (0, 157, 248)  # pilot windows start at 361, 518, 609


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
        if mode not in SCALES or seed is None:
            raise ValueError("Choose a pulse mode and provide TRAIN_SEED")
        self.mode = mode
        self.scale = SCALES[mode]
        self.offsets = OFFSETS if mode in ("repeat", "random3", "observe") else (0,)
        self.windows = ",".join(f"{FIRST+d}-{LAST+d}" for d in self.offsets)
        self.rng = random.Random(seed)
        self.original = bank_update
        self.update = 0
        self.device = device
        self._reset_window(0)

    def _reset_window(self, offset):
        self.offset = offset
        self.previous = None
        self.scheduled = None
        if self.mode in ("random", "random3"):
            self.scheduled = self.rng.randint(EARLIEST, LATEST) + offset
        elif self.mode == "fixed":
            self.scheduled = 386
        elif self.mode == "observe":
            self.scheduled = 0
        self.start = torch.zeros((), dtype=torch.int64, device=self.device)
        self.history = torch.empty((LAST - FIRST + 1, 3), dtype=torch.float64, device=self.device)
        self.before = []
        self.after = []
        self.losses = []

    @torch.no_grad()
    def __call__(self, bank):
        if bank.label == "mlp_bank":
            self.update += 1
            if self.update - FIRST + 1 in self.offsets[1:]:
                self._reset_window(self.update - FIRST + 1)
            if FIRST - 1 <= self.update - self.offset <= LAST + 1:
                self._apply(bank)
        return self.original(bank)

    def record_loss(self, step, loss, batch_size):
        if self.update != step:
            raise RuntimeError("ANVIL and trainer steps disagree")
        t = step - self.offset
        if FIRST - 1 <= t <= LAST + 16:
            self.losses.append(loss.detach() / batch_size)
            if t == LAST + 16:
                report = self.audit()
                report[f"loss_from_{FIRST - 1 + self.offset}"] = torch.stack(self.losses).cpu().tolist()
                return report

    def _apply(self, bank):
        t = self.update
        local = t - self.offset
        lr = bank.eff_lr.flatten()
        if bank.grad.shape[0] != lr.numel() or not bank.eff_lr.is_contiguous():
            raise RuntimeError("Unexpected per-matrix LR layout")
        self.before.append(lr.clone())
        if FIRST <= local <= LAST:
            i = local - FIRST
            self.history[i].copy_(observation(bank.grad, self.previous))
            if EARLIEST <= local <= LATEST:
                c, share, valid = self.history[i + 1 - WIDTH:i + 1].mean(0).unbind()
                eligible = (valid == 1) & (c < -0.80) & (share > 0.55)
                if self.scheduled is not None:
                    eligible = t == self.scheduled
                # A latch on device. No synchronization or decision from a future batch.
                self.start.add_(((self.start == 0) & eligible).long() * t)
            if local >= EARLIEST and self.mode != "observe":
                active = (self.start == t) | (self.start == t - 1)
                # The optimizer stages fresh per-matrix rates every step. eff_lr
                # also scales the existing cautious decay term for this matrix.
                lr[MATRIX].mul_(1.0 - active.float() * (1.0 - self.scale))
        self.previous = bank.grad[MATRIX].to(torch.float32, copy=True) if local < LAST else None
        self.after.append(lr.clone())

    def audit(self):
        """Check the actual staged LR, including untouched slots and recovery."""
        if self.update - self.offset < LAST + 1 or len(self.before) != LAST - FIRST + 3:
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
                matches[t + self.offset] = (c, share)
        start = int(self.start.item())
        if start != (self.scheduled if self.scheduled is not None else next(iter(matches), 0)):
            raise RuntimeError("Pulse timing disagrees with observation history")
        expected = before.clone()
        if start:
            i = start - self.offset - FIRST + 1
            expected[i:i + 2, MATRIX] *= self.scale
        torch.testing.assert_close(after, expected, rtol=0, atol=0)
        audit = dict(mode=self.mode, matrix=MATRIX, start=start, count=2 if start else 0,
                     first=FIRST + self.offset, signal=obs.tolist(),
                     flags=len(matches), first_flag=next(iter(matches), 0), recovery=True)
        if start:
            audit.update(base=before[i:i + 3, MATRIX].tolist(), applied=after[i:i + 3, MATRIX].tolist(),
                         cosine=float(obs[i - WIDTH:i, 0].mean()), share=float(obs[i - WIDTH:i, 1].mean()))
        return audit
