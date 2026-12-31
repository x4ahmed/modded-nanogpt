"""Idea A on the #461 + #464 port: freeze the first layers late in training, so the backward stops above them
(FreezeOut-style; Brock et al. 2017, AutoFreeze arXiv 2102.01386 -- both mostly fine-tuning; own adaptation here).

From step START = round(total_steps * (1 - RTX_FREEZE_FRAC)) on, layers 0 .. RTX_FREEZE_LAYERS are frozen:
  - the residual stream after layer K (and layer 3's cache, which the layer-6 skip and the final mix read, when
    K >= 3) is detached, and so is the MoE load-balancing loss of the frozen MoE layers (1, 3): autograd never
    reaches layers 0 .. K, which is the time saved;
  - their weight matrices in the four ANVIL banks (qk_bank, vo_bank, mlp_bank, moe_bank) then get a zero gradient.
    RTX_FREEZE_WEIGHTS=stop sets their learning rate to 0 (with it their decay; they do not move, as in FreezeOut);
    =coast leaves the optimizer alone, so their momentum keeps moving them as it decays;
  - the in-place gradient buffers (moe_bank_grad, mlp_bank_grad) of the frozen layers are zeroed after every
    microbatch (their backward no longer overwrites them).
RTX_FREEZE_EMBED=train: the token embedding, n-gram table and value embeddings keep training through the later
layers' injections (cheap); =freeze: their outputs are detached too, and the table update events are skipped.
Own choices (user 2026-12-31 picked the grid; labelled): small per-layer parameters held in shared tensors (scalars,
gates, router rows) are not frozen, they just get no gradient from the frozen layers; the record's MUDD gates keep
training; validation is unchanged.

Knobs (default off = the #464 port exactly):
  RTX_FREEZE=1  RTX_FREEZE_LAYERS=1|2|3  RTX_FREEZE_FRAC=0.1|0.2  RTX_FREEZE_WEIGHTS=stop|coast
  RTX_FREEZE_EMBED=train|freeze
"""
import os

import torch

ENABLED = os.environ.get("RTX_FREEZE") == "1"
LAST_LAYER = int(os.environ.get("RTX_FREEZE_LAYERS", "2"))
FRAC = float(os.environ.get("RTX_FREEZE_FRAC", "0.1"))
WEIGHTS = os.environ.get("RTX_FREEZE_WEIGHTS", "stop")
EMBED = os.environ.get("RTX_FREEZE_EMBED", "train")
assert 0 <= LAST_LAYER <= 5 and 0 < FRAC < 1, (LAST_LAYER, FRAC)
assert WEIGHTS in ("stop", "coast") and EMBED in ("train", "freeze"), (WEIGHTS, EMBED)

BANKS = ("qk_bank", "vo_bank", "mlp_bank", "moe_bank")


def start_step(total_steps: int, frac: float = FRAC) -> int:
    return round(total_steps * (1 - frac))


def frozen_layers(last_layer: int = LAST_LAYER) -> tuple[int, ...]:
    return tuple(range(last_layer + 1))


def bank_matrices(layers, attn_bank_order, qk_groups_per_slot: int, mlp_slot_of_layer: dict, moe_index: dict,
                  moe_experts: int) -> dict[str, frozenset]:
    """{bank: the matrix indices (in the bank's ANVIL reshape) that belong to `layers`}.
    qk_bank: slot j = layer attn_bank_order[j], matrices j*groups .. +groups-1; vo_bank: slot j's V = 2j, O = 2j+1;
    mlp_bank: dense slot s = matrices 2s, 2s+1; moe_bank: MoE layer k = matrices k*2E .. (k+1)*2E-1."""
    layers = set(layers)
    slots = [j for j, layer in enumerate(attn_bank_order) if layer in layers]
    return {
        "qk_bank": frozenset(j * qk_groups_per_slot + g for j in slots for g in range(qk_groups_per_slot)),
        "vo_bank": frozenset(m for j in slots for m in (2 * j, 2 * j + 1)),
        "mlp_bank": frozenset(m for layer, s in mlp_slot_of_layer.items() if layer in layers for m in (2 * s, 2 * s + 1)),
        "moe_bank": frozenset(m for layer, k in moe_index.items() if layer in layers
                              for m in range(k * 2 * moe_experts, (k + 1) * 2 * moe_experts)),
    }


class LateFreeze:
    def __init__(self, training_manager, model, total_steps: int, matrices: dict, last_layer: int = LAST_LAYER,
                 frac: float = FRAC, weights: str = WEIGHTS, embed: str = EMBED, rank: int = 0):
        self.training_manager, self.model = training_manager, model
        self.total_steps, self.start = total_steps, start_step(total_steps, frac)
        self.last_layer, self.frac, self.weights, self.embed, self.rank = last_layer, frac, weights, embed, rank
        self.matrices = matrices
        self.base = {}  # bank -> its per-matrix multipliers before the freeze (None = all 1)

    def active(self, step: int) -> bool:
        return step >= self.start

    def forward_args(self, step: int) -> dict:
        """GPT.forward kwargs: freeze_upto (-1 = nothing frozen) and freeze_embed."""
        on = self.active(step)
        return {"freeze_upto": self.last_layer if on else -1, "freeze_embed": on and self.embed == "freeze"}

    def _cfg(self, label):
        cfgs = [c for c in self.training_manager.optimizer.param_cfgs.values() if c.label == label]
        assert len(cfgs) == 1 and cfgs[0].optim == "anvil", label
        return cfgs[0]

    def apply(self, step: int):
        """Before the optimizer step: lr 0 for the frozen matrices (stop), the record's multipliers before START."""
        if self.weights != "stop":
            return
        for label in BANKS:
            cfg = self._cfg(label)
            if label not in self.base:  # the record's multipliers, saved before the first change
                self.base[label] = None if cfg.per_matrix_lr_mul is None else list(cfg.per_matrix_lr_mul)
            base = self.base[label]
            if not self.active(step):
                # Before the freeze: the record's values. The warmup runs the freeze steps before the real run and the
                # trial reset keeps the configs, so they must be put back here.
                cfg.per_matrix_lr_mul = None if base is None else list(base)
                continue
            base = base if base is not None else [1.0] * cfg.chunk_size
            lo = self.rank * cfg.chunk_size
            frozen = self.matrices[label]
            cfg.per_matrix_lr_mul = [0.0 if lo + i in frozen else m for i, m in enumerate(base)]

    @torch.no_grad()
    def clean_inplace(self, step: int):
        """After each microbatch's backward, before GradAccumulator.collect: zero the frozen layers' slices of the
        in-place bank gradients (no backward writes them any more, so they would hold a stale gradient)."""
        if not self.active(step):
            return
        m = self.model
        for label, buf in (("moe_bank", getattr(m, "moe_bank_grad", None)), ("mlp_bank", getattr(m, "mlp_bank_grad", None))):
            if buf is None or not self.matrices[label]:
                continue
            flat = buf.view(-1, *buf.shape[-2:])
            flat[sorted(self.matrices[label])] = 0

    def describe(self) -> str:
        counts = ",".join(f"{b}:{len(self.matrices[b])}" for b in BANKS)
        return (f"FREEZE run layers=0-{self.last_layer} from_step={self.start}/{self.total_steps} "
                f"(last {self.frac:g}) weights={self.weights} embed={self.embed} matrices={counts}")
