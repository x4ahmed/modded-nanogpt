"""Diagnostics of #466's optimizer geometry: RTX_GEO_STATS=1 (default off; docs/geo-stats-466.md).

Every RTX_GEO_STATS_EVERY steps (default 25) of the timed run, with all eight virtual ranks, one record goes to
TRACK1_OUTPUT_DIR/geo-stats-<label>.jsonl:

- experts: each MoE layer's per-expert token counts over the whole step (all microbatches; the router's counts,
  summed on the device by model/moe.py).
- banks: for every matrix of qk_bank, vo_bank, mlp_bank and moe_bank, from the fp32 master before and after the
  optimizer step: the radius r, the applied change in log radius, and the applied rotation angle (the angle between
  the old and the new master, atan2 of the tangent part over the radial part). Q and K are also measured separately
  for the active rows of each head in attention bank order.
- grads: for the same matrices, the gradient of the first four rank slices against that of the last four (the step's
  two halves): their cosine and norms. Low agreement is a proxy for gradient noise.

Router counts accumulate on every forward. Only sampled steps read the statistics back to the host. Timing of a run
with the knob on is not a clean measurement. tools/geo_stats_summary.py turns the file into the numbers that decide
the follow-ups in docs/ideas-466.md.
"""
import json
from pathlib import Path

import torch

BANKS = ("qk_bank", "vo_bank", "mlp_bank", "moe_bank")


def active_qk_heads(bank, num_heads, head_dim, widths):
    """Mirror GPT's unpacking. Each slot contains all Q heads followed by all K heads.

    ANVIL groups adjacent heads in pairs. A group can contain two Qs or two Ks.
    Zero inactive rows on a separate tensor so they contribute to neither norm nor angle.
    """
    slots = len(widths)
    if bank.shape[0] < slots * num_heads or bank.shape[1] != 2 * head_dim:
        raise ValueError(f"Unexpected Q/K bank shape {bank.shape}")
    heads = bank[:slots * num_heads].view(slots, 2, num_heads, head_dim, bank.shape[-1]).clone()
    for slot, width in enumerate(widths):
        if not 0 < width <= head_dim:
            raise ValueError(f"Invalid active Q/K width {width}")
        if width < head_dim:
            heads[slot, :, :, width:].zero_()
    return tuple(part.flatten(0, 1) for part in heads.unbind(1))


def per_matrix(fn, a, b):
    """Limit fp64 temporary storage on the 80-matrix expert bank."""
    parts = [fn(x, y) for x, y in zip(a.split(8), b.split(8), strict=True)]
    return tuple(torch.cat(values) for values in zip(*parts, strict=True))


def master_fp32(hi, lo):
    """The fp32 master from its two 16-bit halves (the bank's bf16 data and ANVIL's mantissa), any shape."""
    bits = ((hi.view(torch.int16).to(torch.int32) & 0xFFFF) << 16) | (lo.view(torch.int16).to(torch.int32) & 0xFFFF)
    return bits.view(torch.float32)


def matrix_stats(w_old, w_new):
    """Per matrix (dim 0), fp64: radius before, change in log radius, rotation angle."""
    w = w_old.double().flatten(1)
    d = (w_new - w_old).double().flatten(1)
    r = w.norm(dim=1)
    safe = r.clamp_min(1e-30)
    along = (w * d).sum(1) / safe
    tangent = d - (along / safe)[:, None] * w
    theta = torch.atan2(tangent.norm(dim=1), r + along)
    # No angle from a zero matrix (the zero-initialized down projections at step 0): NaN, skipped by the medians.
    theta = torch.where(r > 0, theta, torch.full_like(theta, float("nan")))
    r_new = w_new.double().flatten(1).norm(dim=1)
    dlogr = torch.where(r > 0, torch.log(r_new.clamp_min(1e-30) / safe), torch.zeros_like(r))
    return r, dlogr, theta


def halves_stats(g_first, g_total):
    """Per matrix: cosine between the first half's gradient and the rest, and both norms."""
    a = g_first.double().flatten(1)
    b = g_total.double().flatten(1) - a
    na, nb = a.norm(dim=1), b.norm(dim=1)
    return (a * b).sum(1) / (na * nb).clamp_min(1e-30), na, nb


def _round(t, digits=7):
    return [float(f"{x:.{digits}g}") for x in t.tolist()]


class GeoStats:
    """Hooks for Trainer.train_step; every hook is a no-op unless the step is logged."""

    def __init__(self, every, out, print0, model, optimizer, grads, attention_layers=(), moe_layers=()):
        self.every, self.print0 = every, print0
        self.out = Path(out) if out else None
        self.model, self.optimizer, self.grads = model, optimizer, grads
        self.active = every is not None and model is not None
        self.step = None
        if self.active:
            self.params = {label: optimizer._param_by_label[label] for label in BANKS}
            self.widths = [model.attn_qk_dim(layer) for layer in attention_layers]
            if not self.widths or len(moe_layers) != model.moe_stat_counts.shape[0]:
                raise ValueError("Missing or inconsistent geometry layout")
            self.layout = dict(attention_layers=list(attention_layers), qk_widths=self.widths,
                               num_heads=model.num_heads, moe_layers=list(moe_layers))

    @classmethod
    def disabled(cls):
        return cls(None, None, None, None, None, None)

    def due(self, step):
        return self.active and step % self.every == 0

    def _masters(self):
        out = {}
        for label in BANKS:
            state = self.optimizer.live_bank_state(label)
            out[label] = master_fp32(state["p_slice"], state["mantissa"])
        return out

    def begin_step(self, step, batch_size):
        self.step = step if self.due(step) else None
        if self.step is not None:
            self.batch_size = batch_size
            self.model.moe_stat_counts.zero_()

    def after_half(self):
        """After the first half of the step's rank slices: snapshot the accumulated bank gradients."""
        if self.step is None:
            return
        self.g_first = {label: self.grads.acc[p].clone() for label, p in self.params.items()}

    def before_release(self):
        """Before the accumulated gradients are released to the optimizer: compare the two halves."""
        if self.step is None:
            return
        self.halves = {}
        for label, p in self.params.items():
            shape = self.optimizer.live_bank_state(label)["mantissa"].shape
            cos, n1, n2 = per_matrix(halves_stats, self.g_first[label].view(shape), self.grads.acc[p].view(shape))
            self.halves[label] = dict(cos=_round(cos, 5), n1=_round(n1, 5), n2=_round(n2, 5))
        del self.g_first

    def before_update(self):
        if self.step is not None:
            self.w_old = self._masters()

    def after_update(self):
        if self.step is None:
            return
        w_new = self._masters()
        banks = {}
        for label in BANKS:
            r, dlogr, theta = per_matrix(matrix_stats, self.w_old[label], w_new[label])
            banks[label] = dict(r=_round(r), dlogr=_round(dlogr), theta=_round(theta))
        args = (self.model.num_heads, self.model.head_dim, self.widths)
        old = active_qk_heads(self.w_old["qk_bank"], *args)
        new = active_qk_heads(w_new["qk_bank"], *args)
        for half, before, after in zip(("q", "k"), old, new, strict=True):
            r, dlogr, theta = matrix_stats(before, after)
            banks[f"qk_{half}"] = dict(r=_round(r), dlogr=_round(dlogr), theta=_round(theta))
        experts = self.model.moe_stat_counts.tolist()
        totals = [sum(counts) for counts in experts]
        if any(total != self.batch_size for total in totals):
            raise RuntimeError(f"Step {self.step} expected {self.batch_size} tokens per MoE layer, got {totals}")
        record = dict(step=self.step, experts=experts, banks=banks, grads=self.halves, layout=self.layout,
                      batch_size=self.batch_size)
        if self.out is not None:
            with self.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        self.print0(self.line(record), console=True)
        del self.w_old, self.halves
        self.step = None

    @staticmethod
    def line(record):
        def med(xs):
            xs = sorted(x for x in xs if x == x)
            return xs[len(xs) // 2] if xs else float("nan")
        parts = [f"GEO_STATS step {record['step']}"]
        if record["experts"]:
            shares = [c / max(sum(layer), 1.0) for layer in record["experts"] for c in layer]
            parts.append(f"expert share min {min(shares):.3f} max {max(shares):.3f}")
        b = record["banks"]
        parts.append("theta median " + " ".join(f"{k} {med(v['theta']):.2e}" for k, v in b.items()
                                                if k in BANKS))
        parts.append(f"moe grad cos median {med(record['grads']['moe_bank']['cos']):.3f}")
        return "; ".join(parts)
