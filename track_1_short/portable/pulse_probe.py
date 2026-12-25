"""Read-only, single-rank ANVIL diagnostics. Only imported for the pilot."""
import csv
from pathlib import Path

import numpy as np
import torch

from track_1_short.portable.config import VIRTUAL_WORLD

BANKS = ("qk_bank", "vo_bank", "mlp_bank", "moe_bank")
# Each column is additive over matrices. Aggregate BEFORE taking square roots/ratios.
FIELDS = ("g2", "prev_g2", "fast2", "slow2", "prev_move2", "weight2",
          "g_prev_g", "g_fast", "g_slow", "fast_slow", "g_prev_move")
COLUMNS = ("seed", "update", "phase", "phase_update", "batch_tokens", "seq_len",
           "sampled_classes", "prefix_weight", "mtp2", "mtp3", "lr_factor",
           "train_loss_per_token", "bank", "min_active_lr", "max_active_lr",
           "grad_norm", "grad_norm_per_token", "prev_move_norm", "weight_norm",
           "cos_prev_grad", "cos_fast", "cos_slow", "cos_fast_slow", "cos_prev_move")


def master_weight(bank):
    # The optimizer stores the top 16 bits directly in bf16 and the low 16 separately.
    high = bank.p_slice.view(torch.uint16).to(torch.int32)
    return high.bitwise_left_shift_(16).bitwise_or_(bank.mantissa.to(torch.int32)).view(torch.float32)


def dot(a, b):
    return (a * b).flatten(1).sum(dim=1)


def measure(grad, bank, previous):
    """Use only the current released gradient and state from BEFORE the update."""
    raw = grad.detach().view(bank.p_slice.shape)
    g = raw.float()
    fast, slow = bank.velocity.unbind(0)
    weight = master_weight(bank)
    if previous is None:
        prev = move = torch.zeros_like(g)
    else:
        prev = previous[0].float()
        # Descent direction, including decay. Positive dot means the last
        # movement still points downhill on the current training batch.
        move = previous[1] - weight
    row = torch.stack((dot(g, g), dot(prev, prev), dot(fast, fast), dot(slow, slow),
                       dot(move, move), dot(weight, weight), dot(g, prev), dot(g, fast),
                       dot(g, slow), dot(fast, slow), dot(g, move)), dim=1)
    return row, (raw.clone(), weight)


def summarize(matrix_sums, tokens):
    g, p, f, s, d, w, gp, gf, gs, fs, gd = matrix_sums.sum(axis=0, dtype=np.float64)

    def cosine(product, x, y):
        return float(np.clip(product / np.sqrt(x * y), -1, 1)) if x and y else None

    return (np.sqrt(g), np.sqrt(g) * VIRTUAL_WORLD / tokens, np.sqrt(d), np.sqrt(w),
            cosine(gp, g, p), cosine(gf, g, f), cosine(gs, g, s),
            cosine(fs, f, s), cosine(gd, g, d))


class PulseProbe:
    def __init__(self, directory, seed, steps, tm, sampled_counts):
        self.steps, self.seed = steps, seed
        self.schedule, self.counts = tm.schedule, sampled_counts
        opt = tm.optimizer
        self.banks = opt.banks
        self.params = {cfg.label: (p, cfg) for p, cfg in opt.param_cfgs.items() if cfg.optim == "anvil"}
        if set(self.params) != set(BANKS) or opt.world_size != 1 or seed is None:
            raise ValueError("Expected seeded, single-rank #422 ANVIL banks")
        self.base_lrs = {}
        self.rows = {}
        self.previous = {}
        self.next_step = 0
        self.written = 0
        self.stem = Path(directory) / f"seed-{seed}"
        self.stem.parent.mkdir(exist_ok=True, parents=True)
        for label in BANKS:
            p, cfg = self.params[label]
            bank = self.banks[label]
            n = bank.p_slice.shape[0]
            mul = cfg.per_matrix_lr_mul or [1.] * n
            self.base_lrs[label] = np.asarray(mul) * cfg.lr_mul * cfg.initial_lr
            self.rows[label] = torch.empty((steps, n, len(FIELDS)), device=p.device, dtype=torch.float32)
        self.losses = torch.empty(steps, device=self.rows[BANKS[0]].device, dtype=torch.float32)
        with self.stem.with_suffix(".csv").open("x", newline="") as out:
            csv.writer(out).writerow(COLUMNS)

    @torch.no_grad()
    def observe(self, step, loss_sum):
        if step != self.next_step or step >= self.steps:
            raise ValueError(f"Unexpected probe step {step}, expected {self.next_step}")
        self.losses[step].copy_(loss_sum)
        for label, (p, _) in self.params.items():
            if p.grad is None:
                raise RuntimeError(f"No released gradient for {label} at {step}")
            row, self.previous[label] = measure(p.grad, self.banks[label], self.previous.get(label))
            self.rows[label][step].copy_(row)
        self.next_step += 1
        if self.next_step == self.steps:
            self.previous.clear()

    def flush(self):
        # Called at the trainer's existing logging boundary, never per microbatch.
        lo, hi = self.written, self.next_step
        losses = self.losses[lo:hi].cpu().numpy()
        data = {k: v[lo:hi].cpu().numpy() for k, v in self.rows.items()}
        for name, x in [("loss", losses), *data.items()]:
            if not np.isfinite(x).all():
                raise RuntimeError(f"Nonfinite {name} in updates {lo + 1}..{hi}")
        with self.stem.with_suffix(".csv").open("a", newline="") as out:
            writer = csv.writer(out)
            for i, step in enumerate(range(lo, hi)):
                stage, t = self.schedule.lookup(step)
                phase, start = next((j, a) for j, (a, b) in enumerate(self.schedule.boundaries, 1)
                                    if a <= step < b)
                mtp = [a + (b - a) * t for a, b in zip(stage.mtp_weights_start, stage.mtp_weights_end)]
                mtp += [0.] * (3 - len(mtp))
                factor = self.schedule.get_lr(step)
                common = (self.seed, step + 1, phase, step - start + 1, stage.batch_size,
                          stage.train_max_seq_len, self.counts[step], self.schedule.prefix_weight(step),
                          mtp[1], mtp[2], factor, float(losses[i]) / stage.batch_size)
                for label in BANKS:
                    lr = self.base_lrs[label] * factor
                    stats = summarize(data[label][i], stage.batch_size)
                    writer.writerow((*common, label, lr[lr > 0].min(), lr.max(), *stats))
        self.written = hi

    def finish(self):
        if self.next_step != self.steps:
            raise RuntimeError("Incomplete gradient trace")
        if self.written < self.steps:
            self.flush()
        arrays = {k: v.cpu().numpy() for k, v in self.rows.items()}
        np.savez(self.stem.with_suffix(".npz"), fields=np.array(FIELDS), **arrays,
                 **{k + "_base_lr": v for k, v in self.base_lrs.items()})
