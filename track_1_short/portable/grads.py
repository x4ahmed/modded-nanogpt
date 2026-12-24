"""Gradient accumulation over a step's microbatches, in fp32, handed to the optimizer as the record's
rank-averaged gradient.

The record: each rank backpropagates loss.sum() over its microbatch, the optimizer averages the ranks
(AVG reduce-scatter / all-reduce), and the Adam parameters sum two steps' gradients before their update
on odd steps (StepGraphs.backward). Here: every microbatch's .grad is added into an fp32 accumulator
right after its backward (so bf16 rounding does not compound over up to 24 microbatches); at the step's
end the ANVIL banks get sum / VIRTUAL_WORLD, and on Adam steps the Adam parameters get their two-step
sum / VIRTUAL_WORLD -- the record's numbers, with the rank average replaced by an exact power-of-two scale.

A parameter that received no gradient during its window is left without one, as in the record, where
the optimizer then skips it.

In-place bank gradients (record #393 / #396): the experts' backward writes moe_bank's gradient into the model's
moe_bank_grad (autograd returns None for the bank), and with EXACT_LEVERS=bankinplace the dense MLPs write mlp_bank's
into mlp_bank_grad. Each backward overwrites its buffer, so collect() folds the buffer into the bank's accumulator
after every microbatch, exactly as it folds a .grad. A direct bank instead writes additive updates
into the FP32 accumulator itself. It still participates in release() and reset().
"""
import torch
from torch import nn

from track_1_short.portable.config import VIRTUAL_WORLD

# The row-sparse tables never get a .grad (portable/tables.py owns their gradients).
SPARSE_LABELS = frozenset({"value_embeds"})


class GradAccumulator:
    def __init__(self, param_cfgs: dict, inplace_grads: dict | None = None, direct_grads: dict | None = None):
        """inplace_grads: {parameter: the buffer its backward writes its gradient into, overwriting it}."""
        self.inplace = dict(inplace_grads or {})
        self.direct = dict(direct_grads or {})
        for p, buf in self.direct.items():
            assert p not in self.inplace and param_cfgs[p].optim == "anvil"
            assert buf.shape == p.shape and buf.dtype == torch.float32 and buf.device == p.device
            assert buf.is_contiguous() and not buf.requires_grad and buf.data_ptr() != p.data_ptr()
        self.params = [p for p, cfg in param_cfgs.items() if cfg.label not in SPARSE_LABELS]
        # By identity: `p in list` falls back to tensor ==, which compares (and broadcasts) elementwise.
        owned = {id(p) for p in self.params}
        assert all(id(p) in owned for p in self.inplace.keys() | self.direct.keys()), \
            "an in-place gradient for a parameter the optimizer does not own"
        self.anvil = [p for p in self.params if param_cfgs[p].optim == "anvil"]
        self.adam = [p for p in self.params if param_cfgs[p].optim == "adam"]
        self.acc = {p: self.direct[p] if p in self.direct else torch.zeros_like(p, dtype=torch.float32)
                    for p in self.params}
        self.seen: set[nn.Parameter] = set()

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.acc.values())

    def reset(self):
        for t in self.acc.values():
            t.zero_()
        self.seen.clear()
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def collect(self):
        """After one microbatch's backward: fold every .grad into its accumulator and drop it."""
        live = [p for p in self.params if p.grad is not None]
        assert not any(p in self.inplace or p in self.direct for p in live), "an in-place bank also got an autograd gradient"
        grads = [p.grad for p in live] + list(self.inplace.values())
        if grads:
            torch._foreach_add_([self.acc[p] for p in live] + [self.acc[p] for p in self.inplace], grads)
        for p in live:
            p.grad = None
        self.seen.update(live)
        self.seen.update(self.inplace)
        self.seen.update(self.direct)

    @torch.no_grad()
    def _release(self, params):
        for p in params:
            if p in self.seen:
                acc = self.acc[p]
                p.grad = (acc * (1.0 / VIRTUAL_WORLD)).to(p.dtype)
                acc.zero_()
                self.seen.discard(p)
            else:
                p.grad = None

    def release(self, do_adam: bool):
        """Before the optimizer step: the banks' gradient every step, the Adam parameters' on Adam steps
        (their accumulators keep summing across the even step otherwise)."""
        self._release(self.anvil)
        if do_adam:
            self._release(self.adam)
        else:
            for p in self.adam:
                p.grad = None
