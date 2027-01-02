"""A snapshot of the whole training state, restored in place (analysis/fp8-overhead-466, portable/step_bench.py).

The step benchmark primes the trainer to a point of the real schedule (the steps before it, from the post-warmup
state), takes one Snapshot, and then starts every timed run of every arm from that snapshot. The state is whatever is
reachable from the given roots (the Trainer, the tables, the TrainingManager):

- every tensor's storage, copied byte for byte (views share it; the copy is of the storage, so a view's offset and the
  flat buffers behind the optimizer's replicated moments come back too), restored in place: compiled graphs and
  kernels that baked an address still read the same memory;
- every reference held by a walked object, dict, list or set (an attribute rebound after the snapshot is rebound back;
  dict keys added after it, such as per-shape caches, are kept, never deleted);
- Python scalars, numpy arrays (copied, restored in place), numpy / Python / torch random generators' states, and the
  global torch CPU and CUDA, numpy and Python RNG states.

Walked: containers, nn.Modules (not torch._dynamo's wrappers: their module is walked through the trainer's own
reference), and instances of this repo's classes (track_1_short.*). Anything else (functions, streams, compiled
kernels, modules) is kept by reference and not entered. A storage whose size changed between capture and restore fails
loudly. The step benchmark checks the snapshot's fidelity on the GPU: the primed state's own next step against the same
step from the restored snapshot (step_bench.compare).
"""
import random as _random

import numpy as np
import torch
from torch import nn

SCALARS = (int, float, bool, str, bytes, complex, type(None))


def _walkable(obj):
    if isinstance(obj, nn.Module):
        return not type(obj).__module__.startswith("torch._dynamo")
    return type(obj).__module__.split(".")[0] == "track_1_short"


def _slots(obj):
    names = []
    for cls in type(obj).__mro__:
        s = cls.__dict__.get("__slots__", ())
        names += [s] if isinstance(s, str) else list(s)
    return [n for n in names if n not in ("__dict__", "__weakref__")]


class Snapshot:
    def __init__(self, roots, pin=True):
        self.roots = tuple(roots)
        self.pin = pin
        self.storages = {}        # (device, data_ptr) -> [live uint8 view, host copy]
        self.dicts, self.lists, self.sets, self.slots = [], [], [], []
        self.arrays, self.generators, self.grads = [], [], []
        self.rng = None

    @property
    def nbytes(self):
        return sum(saved.numel() for _, saved in self.storages.values())

    # ---- capture ----
    def capture(self):
        """Walk the roots and copy everything. Host buffers of the previous capture are reused where a storage has
        the same key and size (the benchmark captures once per workload)."""
        old = self.storages
        self.storages = {}
        self.dicts, self.lists, self.sets, self.slots = [], [], [], []
        self.arrays, self.generators, self.grads = [], [], []
        seen = set()
        keep = []   # objects seen, kept alive so their ids stay unique during the walk
        stack = list(self.roots)
        while stack:
            obj = stack.pop()
            if isinstance(obj, SCALARS) or id(obj) in seen:
                continue
            seen.add(id(obj))
            keep.append(obj)
            if isinstance(obj, torch.Tensor):
                self._tensor(obj, old)
                if isinstance(obj, nn.Parameter):
                    self.grads.append((obj, obj.grad))
                    if obj.grad is not None:
                        stack.append(obj.grad)
            elif isinstance(obj, np.ndarray):
                if obj.flags.writeable and obj.dtype != object:
                    self.arrays.append((obj, obj.copy()))
            elif isinstance(obj, np.random.Generator):
                self.generators.append((obj, "np", obj.bit_generator.state))
            elif isinstance(obj, np.random.RandomState):
                self.generators.append((obj, "rs", obj.get_state()))
            elif isinstance(obj, _random.Random):
                self.generators.append((obj, "py", obj.getstate()))
            elif isinstance(obj, torch.Generator):
                self.generators.append((obj, "torch", obj.get_state()))
            elif isinstance(obj, dict):
                self.dicts.append((obj, dict(obj)))
                stack.extend(obj.keys())
                stack.extend(obj.values())
            elif isinstance(obj, list):
                self.lists.append((obj, list(obj)))
                stack.extend(obj)
            elif isinstance(obj, set):
                self.sets.append((obj, set(obj)))
                stack.extend(obj)
            elif isinstance(obj, (tuple, frozenset)):
                stack.extend(obj)
            elif _walkable(obj):
                if hasattr(obj, "__dict__"):
                    self.dicts.append((obj.__dict__, dict(obj.__dict__)))
                    stack.extend(obj.__dict__.values())
                for name in _slots(obj):
                    if hasattr(obj, name):
                        value = getattr(obj, name)
                        self.slots.append((obj, name, value))
                        stack.append(value)
        cuda = torch.cuda.is_available() and torch.cuda.is_initialized()
        self.rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if cuda else None, np.random.get_state(),
                    _random.getstate())
        if cuda:
            torch.cuda.synchronize()
        return self

    def _tensor(self, t, old):
        if t.device.type == "meta":
            return
        st = t.untyped_storage()
        n = st.nbytes()
        if n == 0:
            return
        key = (str(t.device), st.data_ptr())
        if key in self.storages:
            return
        live = torch.empty(0, dtype=torch.uint8, device=t.device)
        live.set_(st, 0, (n,), (1,))
        prev = old.get(key)
        if prev is not None and prev[1].numel() == n:
            saved = prev[1]
        else:
            saved = None
            if self.pin and t.device.type == "cuda":
                try:
                    saved = torch.empty(n, dtype=torch.uint8, pin_memory=True)
                except RuntimeError:   # pinned memory exhausted: pageable (slower copies, same bytes)
                    self.pin = False
            if saved is None:
                saved = torch.empty(n, dtype=torch.uint8)
        with torch.no_grad():
            saved.copy_(live, non_blocking=True)
        self.storages[key] = [live, saved]

    # ---- restore ----
    def restore(self):
        for d, saved in self.dicts:
            d.update(saved)
        for lst, saved in self.lists:
            lst[:] = saved
        for s, saved in self.sets:
            s.clear()
            s.update(saved)
        for obj, name, value in self.slots:
            setattr(obj, name, value)
        for p, g in self.grads:
            p.grad = g
        with torch.no_grad():
            for key, (live, saved) in self.storages.items():
                if live.untyped_storage().nbytes() != saved.numel():
                    raise RuntimeError(f"storage {key} changed size since the snapshot "
                                       f"({saved.numel()} -> {live.untyped_storage().nbytes()} bytes)")
                live.copy_(saved, non_blocking=True)
        for arr, saved in self.arrays:
            if arr.shape != saved.shape:
                raise RuntimeError(f"numpy array changed shape since the snapshot ({saved.shape} -> {arr.shape})")
            np.copyto(arr, saved)
        for g, kind, state in self.generators:
            if kind == "np":
                g.bit_generator.state = state
            elif kind == "rs":
                g.set_state(state)
            elif kind == "py":
                g.setstate(state)
            else:
                g.set_state(state)
        cpu, cuda, np_global, py_global = self.rng
        torch.set_rng_state(cpu)
        np.random.set_state(np_global)
        _random.setstate(py_global)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
            torch.cuda.synchronize()


CHUNK = 1 << 24


def _sums(tensors):
    """fp64 sum and sum of squares over the tensors, in chunks of CHUNK elements (no full fp64 copy), in a fixed
    order: the same bytes give the same two numbers."""
    parts = []
    for t in tensors:
        flat = t.detach().reshape(-1)
        for chunk in flat.split(CHUNK):
            c = chunk.double()
            parts.append(torch.stack((c.sum(), (c * c).sum())))
    if not parts:
        return [0.0, 0.0]
    return [float(x) for x in torch.stack(parts).sum(0).cpu()]


def fingerprint(params, tables=()):
    """Four numbers for a step's result, exact for identical inputs (deterministic fp64 reductions in a fixed order):
    the sum and the sum of squares over all parameters, then the same over `tables` (the n-gram table). step_bench
    puts the step's loss in front."""
    with torch.no_grad():
        return _sums(list(params)) + _sums(list(tables))
