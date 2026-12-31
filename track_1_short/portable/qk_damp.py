"""Idea 1 on the #461 port: damp the upper attention layers' Q/K learning rate early in training (arXiv 2605.10504).

The paper (a 270M AdamW model) lowers the learning rate of the upper layers' query and key weights at the start of
training, then releases it. Here that is ANVIL's per-matrix learning-rate multiplier (optim/anvil.py
per_matrix_lr_mul, already used for mlp_bank's c_proj) on qk_bank's matrices of the damped layers. The bank's
weight decay is multiplied by the same per-matrix rate (anvil.py _sign_aligned_decay_update), so it is damped too,
as AdamW's decoupled decay is.

qk_bank layout (model/gpt.py): slot j belongs to layer ATTN_BANK_ORDER[j] = (0, 2, 5, 1, 8, 3, 10); a slot is
num_heads matrices of two full-width heads, the Q heads first, then the K heads. So damping layer L damps matrices
slot * num_heads ... slot * num_heads + num_heads - 1, both Q and K.

Schedule, as a fraction of the run's total steps (own defaults, not the paper's: it releases on a diagnostic):
  step / total_steps <= RELEASE            multiplier FACTOR
  RELEASE < ... < RELEASE + RAMP           linear from FACTOR to 1
  >= RELEASE + RAMP                        1 (the record's values exactly: 1.0 * lr_mul * lr)

Knobs (default off; off = the record's optimizer, per_matrix_lr_mul stays None):
  RTX_QK_DAMP=1                 on
  RTX_QK_DAMP_LAYERS=8,10       attention layers to damp
  RTX_QK_DAMP_FACTOR=0.25       multiplier while damped
  RTX_QK_DAMP_RELEASE=0.04      end of the damped part (fraction of total steps)
  RTX_QK_DAMP_RAMP=0.01         length of the linear release (fraction of total steps; 0 = a step)
"""
import os

ENABLED = os.environ.get("RTX_QK_DAMP") == "1"
LAYERS = tuple(int(x) for x in os.environ.get("RTX_QK_DAMP_LAYERS", "8,10").split(",") if x.strip())
FACTOR = float(os.environ.get("RTX_QK_DAMP_FACTOR", "0.25"))
RELEASE = float(os.environ.get("RTX_QK_DAMP_RELEASE", "0.04"))
RAMP = float(os.environ.get("RTX_QK_DAMP_RAMP", "0.01"))

assert 0.0 <= FACTOR <= 1.0 and 0.0 <= RELEASE < 1.0 and RAMP >= 0.0


def damp_factor(step: int, total_steps: int, factor: float = FACTOR, release: float = RELEASE,
                ramp: float = RAMP) -> float:
    """The learning-rate multiplier of the damped matrices at `step`."""
    frac = step / total_steps
    if frac <= release:
        return factor
    if ramp <= 0.0 or frac >= release + ramp:
        return 1.0
    return factor + (1.0 - factor) * (frac - release) / ramp


def damped_matrices(layers, bank_order, groups_per_slot: int) -> tuple[int, ...]:
    """qk_bank's global matrix indices of `layers` (Q and K)."""
    missing = set(layers) - set(bank_order)
    assert not missing, f"not attention layers: {sorted(missing)}"
    return tuple(slot * groups_per_slot + g for slot, layer in enumerate(bank_order) if layer in layers
                 for g in range(groups_per_slot))


class QKDamp:
    """Sets qk_bank's per-matrix learning-rate multipliers before each optimizer step."""

    def __init__(self, training_manager, bank_order, groups_per_slot: int, total_steps: int, rank: int = 0,
                 layers=LAYERS, factor: float = FACTOR, release: float = RELEASE, ramp: float = RAMP):
        self.training_manager = training_manager
        self.total_steps = total_steps
        self.rank = rank
        self.layers, self.factor, self.release, self.ramp = tuple(layers), factor, release, ramp
        self.matrices = frozenset(damped_matrices(self.layers, bank_order, groups_per_slot))
        assert self._cfg().per_matrix_lr_mul is None, "qk_bank already has per-matrix multipliers"

    def _cfg(self):
        cfgs = [c for c in self.training_manager.optimizer.param_cfgs.values() if c.label == "qk_bank"]
        assert len(cfgs) == 1 and cfgs[0].optim == "anvil"
        return cfgs[0]

    def apply(self, step: int) -> float:
        cfg = self._cfg()  # looked up each step: a trial reset may rebuild the configs
        f = damp_factor(step, self.total_steps, self.factor, self.release, self.ramp)
        start = self.rank * cfg.chunk_size
        cfg.per_matrix_lr_mul = [f if start + i in self.matrices else 1.0 for i in range(cfg.chunk_size)]
        return f

    def describe(self) -> str:
        damped = [s for s in range(self.total_steps) if damp_factor(s, self.total_steps, self.factor, self.release,
                                                                    self.ramp) == self.factor]
        full = next(s for s in range(self.total_steps + 1)
                    if damp_factor(s, self.total_steps, self.factor, self.release, self.ramp) == 1.0)
        return (f"QK_DAMP run layers={','.join(map(str, self.layers))} matrices={sorted(self.matrices)} "
                f"factor={self.factor:g} release={self.release:g} ramp={self.ramp:g} "
                f"damped_steps=0-{damped[-1]} full_from={full} total_steps={self.total_steps}")
