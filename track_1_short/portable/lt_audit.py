"""Audit and no-planning switch for perf/kernels/selected_lt.py (analysis/fp8-overhead-466). Diagnostics only: nothing
here is active unless a benchmark installs it, and uninstall() restores the module exactly.

Every fp8 GEMM spelled selected_mm (QKV, dense MLP, lm_head / sampled head) reaches selected_lt.run through the
nanogpt::selected_lt custom op; run() looks up the module-level plan() for its planned path, and the bf16 output
projection's nanogpt::projection_lt op calls plan() too. install() swaps both names for wrappers:

- audit: per call of run(), its shape and path, classified with run()'s own conditions before the call:
    long           the long-K table (long_cfg; never on the port's shapes)
    untuned        shape not in choices or a non-plannable layout -> torch._scaled_mm
    rejected       the shape/alignment failed its byte check once -> torch._scaled_mm
    capture_skip   unverified while a CUDA graph is captured -> torch._scaled_mm
    planned        a cuBLASLt plan built (descriptors, heuristic query of up to 96 algorithms), launched, destroyed
    planned_first  the same, plus the one-time byte check against torch._scaled_mm
    missing        a plan built, the table's algorithm not offered on this card -> destroyed, then torch._scaled_mm
  with the host time of the whole call and of its plan() part; plan() calls from other callers (projection_lt) by
  caller name, launched or not.
- noplan: run() calls torch._scaled_mm directly (the same operands, scales, accumulation and out=) instead of planning.
  Bitwise the same result, as run() only launches a planned algorithm whose output matched torch._scaled_mm byte for
  byte on this card (the long path, which checks to a tolerance instead, keeps run()).
"""
import sys
import time

import torch


class LtAudit:
    def __init__(self, lt):
        self.lt = lt
        self.real_run, self.real_plan = lt.run, lt.plan
        self.audit = False
        self.noplan = False
        self.installed = False
        self.calls = {}     # (shape, path) -> [calls, host_us, plan_us]
        self.plans = {}     # (caller, m, n, k, launched) -> [calls, us]
        self._current = None

    # -- installation ---------------------------------------------------------------------------------------
    def install(self):
        assert not self.installed and self.lt.run is self.real_run and self.lt.plan is self.real_plan
        self.lt.run, self.lt.plan = self._run, self._plan
        self.installed = True

    def uninstall(self):
        if self.installed:
            self.lt.run, self.lt.plan = self.real_run, self.real_plan
            self.installed = False

    def reset(self):
        self.calls.clear()
        self.plans.clear()

    # -- classification ---------------------------------------------------------------------------------------
    def shape_of(self, a, b, fast, dt):
        lt = self.lt
        return (a.size(0), b.size(1), a.size(1), lt.codes[a.dtype], lt.codes[b.dtype], dt, int(fast))

    def path_of(self, a, b, sa, sb, fast, dt, out=None):
        lt = self.lt
        shape = self.shape_of(a, b, fast, dt)
        plannable = a.is_contiguous() and b.T.is_contiguous()
        if plannable and shape in lt.long_cfg and (out is None or lt.long_cfg[shape][0] == 0):
            return shape, "long"
        if shape not in lt.choices or not plannable:
            return shape, "untuned"
        key = (shape, a.data_ptr() % 256, b.data_ptr() % 256, sa.data_ptr() % 16, sb.data_ptr() % 16)
        state = lt.verified.get(key)
        if state is False:
            return shape, "rejected"
        if state is None and torch.cuda.is_current_stream_capturing():
            return shape, "capture_skip"
        return shape, ("planned_first" if state is None else "planned")

    # -- wrappers -----------------------------------------------------------------------------------------------
    def _run(self, a, b, sa, sb, fast, dt, out=None):
        if self.noplan:
            shape, path = self.path_of(a, b, sa, sb, fast, dt, out)
            if path != "long":
                return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, use_fast_accum=fast,
                                        out_dtype=self.lt.types[dt], out=out)
        if not self.audit:
            return self.real_run(a, b, sa, sb, fast, dt, out)
        shape, path = self.path_of(a, b, sa, sb, fast, dt, out)
        self._current = {"launched": 0, "plan_us": 0.0}
        start = time.perf_counter()
        try:
            result = self.real_run(a, b, sa, sb, fast, dt, out)
        finally:
            host_us = (time.perf_counter() - start) * 1e6
            current, self._current = self._current, None
        if path.startswith("planned") and not current["launched"]:
            path = "missing"
        slot = self.calls.setdefault((shape, path), [0, 0.0, 0.0])
        slot[0] += 1
        slot[1] += host_us
        slot[2] += current["plan_us"]
        return result

    def _plan(self, handle, work, a, b, sa, sb, out, fast, limit=96, expand=None):
        if not self.audit:
            return self.real_plan(handle, work, a, b, sa, sb, out, fast, limit, expand)
        caller = sys._getframe(1).f_code.co_name
        start = time.perf_counter()
        launch, ids, close = self.real_plan(handle, work, a, b, sa, sb, out, fast, limit, expand)
        spent = [(time.perf_counter() - start) * 1e6]
        state = {"launched": False}
        current = self._current if caller == "run" else None
        dims = (a.size(0), b.size(0), a.size(1))

        def launch_wrapped(j):
            state["launched"] = True
            if current is not None:
                current["launched"] += 1
            return launch(j)

        def close_wrapped():
            t0 = time.perf_counter()
            try:
                close()
            finally:
                spent[0] += (time.perf_counter() - t0) * 1e6
                if current is not None:
                    current["plan_us"] += spent[0]
                slot = self.plans.setdefault((caller, *dims, state["launched"]), [0, 0.0])
                slot[0] += 1
                slot[1] += spent[0]

        return launch_wrapped, ids, close_wrapped

    # -- report -------------------------------------------------------------------------------------------------
    def report(self, per=1.0, site=None):
        """Lists of dicts, per `per` units (e.g. steps): run() calls by shape and path, and plan() calls by caller."""
        rows = [{"shape": list(shape), "path": path, "site": site(shape) if site else None, "calls": n / per,
                 "host_us": us / per, "plan_us": pu / per} for (shape, path), (n, us, pu) in sorted(self.calls.items())]
        plans = [{"caller": caller, "mnk": [m, n, k], "launched": launched, "calls": c / per, "us": us / per}
                 for (caller, m, n, k, launched), (c, us) in sorted(self.plans.items())]
        return {"run": rows, "plan": plans}


def site_of(shape, dim, tokens, qkv_widths, qkv_fwd_widths, mlp_hidden):
    """Which model part issues a selected_mm of this shape (m, n, k, ...) on the port: 'qkv' (forward, dW, dX of the
    packed projection at the port's microbatch sizes `tokens`), 'mlp' (a dimension equal to the dense hidden width),
    'lm_head' (a vocabulary-sized or sampled-candidate dimension other than a token count), else 'other'."""
    m, n, k = shape[:3]
    fwd = m in tokens and k == dim and n in qkv_fwd_widths
    dw = n == dim and k in tokens and m in qkv_widths
    dx = m in tokens and n == dim and k in qkv_widths
    if fwd or dw or dx:
        return "qkv"
    if mlp_hidden in (m, n, k):
        return "mlp"
    if any(x >= 4096 and x not in tokens for x in (m, n, k)):
        return "lm_head"
    return "other"
