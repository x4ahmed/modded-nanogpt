"""Two one-based #422 updates. No gradient reads or changes to the scheduler."""
from contextlib import contextmanager

import torch


class FixedPulse:
    window = range(385, 389)  # includes the updates immediately before and after
    matrix = 6

    def __init__(self, optimizer, layer_slot, total_steps):
        lr = optimizer.banks["mlp_bank"].eff_lr
        if (optimizer.world_size != 1 or total_steps != 1049 or 2 * layer_slot != self.matrix
                or lr.shape != (16, 1, 1) or lr.dtype != torch.float32):
            raise RuntimeError("Fixed pulse requires the single-GPU #422 layer 10 layout and schedule")
        self.optimizer = optimizer
        self.trace = {}

    @contextmanager
    def at_update(self, update):
        """Intercept the freshly staged rates just before ANVIL consumes them."""
        if update not in self.window or update in self.trace:
            raise RuntimeError(f"Unexpected pulse audit update {update}")
        original = self.optimizer.bank_update

        def apply(bank):
            if bank.label == "mlp_bank":
                if update in self.trace:
                    raise RuntimeError("Duplicate MLP update")
                lr = bank.eff_lr[:, 0, 0]
                before = lr.clone()
                if update in (386, 387):
                    lr[self.matrix].mul_(0.90)
                self.trace[update] = (before, lr.clone())
            return original(bank)

        self.optimizer.bank_update = apply
        try:
            yield
        finally:
            self.optimizer.bank_update = original
        if update not in self.trace:
            raise RuntimeError(f"Missing MLP update {update}")

    def verify(self):
        """Read back only after timing. Slot 0 is another live c_fc at the same base rate."""
        if list(self.trace) != list(self.window):
            raise RuntimeError("Incomplete fixed pulse")
        before, applied = torch.stack([torch.stack(pair) for pair in self.trace.values()]).cpu().unbind(1)
        if not (torch.isfinite(before).all() and (before[:, self.matrix] > 0).all()
                and torch.equal(before[:, self.matrix], before[:, 0])):
            raise RuntimeError("Invalid or stale scheduled MLP rate")
        expected = before.clone()
        expected[1:3, self.matrix] *= 0.90
        torch.testing.assert_close(applied, expected, rtol=0, atol=0)
        return "FIXED_PULSE_CHECK updates=386,387 scale=0.90 restored=388 other_rates=unchanged"
