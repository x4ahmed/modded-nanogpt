"""Time the nested block, control against candidate: RTX_PROFILE_STEPS=a:b (default off; docs/nested-464.md).

Diagnostic only, never on a pool run: it needs RTX_MAX_STEPS >= 2b - a (a short run, which then validates as usual).
Both windows hold n = b - a consecutive steps of the timed loop, after the warmup compiled every graph, with all eight
virtual ranks, inside one candidate count, stage and attention-window setting:

  steps a .. b-1       clean window, no profiler. Host time (perf_counter) and GPU time (CUDA events) of each phase
                       of train_step: candidate construction (build_rank, host only), upload (sampled.microbatch: the
                       position and candidate copies, which block until the GPU has caught up, then the row gather),
                       forward and backward; the rest of the step is the remainder of the window's wall time.
  steps b .. 2b-a-1    kernel window, torch.profiler with CPU ops and shapes. GPU busy time (the union of kernels,
                       copies and fills), the lm_head's output GEMMs by their shapes (nanogpt::selected_lt with a
                       dimension equal to the step's candidate count P: logits x @ W^T -> [R, P], dX g @ W with K = P,
                       the sampled dW g^T @ x -> [P, D]), the sampled dW op as a whole, the weighted CE kernel, the row
                       gather kernel, and host time blocked in CUDA synchronizations (under the profiler's overhead).

Uncovered time is the part of the profiled window outside the union of its recorded device intervals. It includes
tracing overhead and cannot identify CPU stalls or idle time in the clean window. All times are per step in
TRACK1_OUTPUT_DIR/profile-<label>.json and one PROFILE_SUMMARY line. tools/profile_nested_464.py compares two runs.
"""
import contextlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

PHASES = ("build", "upload", "forward", "backward")
GPU_PHASES = ("upload", "forward", "backward")
CE_KERNELS = frozenset({"cplm_ce_fwd_bwd_lut_kernel", "stratified_cplm_ce_fwd_bwd_lut_kernel"})
GATHER_KERNEL = "_gather_dual_fp8_kernel"
GEMM_OP = "nanogpt::selected_lt"
DW_OP = "nanogpt::sampled_head_wg_densify"
SYNC_CALLS = frozenset({"cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize"})
# Inductor numbers its kernels per compiled graph (triton_poi_fused_add_mul_17): group by the name without the number.
_INDUCTOR_SUFFIX = re.compile(r"^(triton_(?:poi|red|per|tem)_\w*?)_\d+$")


def parse_steps(spec):
    """'1000:1016' -> (1000, 1016); '' or None -> None."""
    if not spec:
        return None
    start, end = (int(x) for x in spec.split(":"))
    if not 0 <= start < end:
        raise ValueError(f"RTX_PROFILE_STEPS must be start:end with 0 <= start < end, got {spec!r}")
    return start, end


def kernel_group(name):
    m = _INDUCTOR_SUFFIX.match(name)
    return m.group(1) if m else name


def classify_gemm(shapes, width):
    """Input shapes of nanogpt::selected_lt -> 'logit' | 'dx' | 'dw' | None, for the lm_head at candidate count width."""
    if not shapes or len(shapes) < 2 or len(shapes[0]) != 2 or len(shapes[1]) != 2:
        return None
    (a0, a1), (b0, b1) = shapes[0], shapes[1]
    if b1 == width and a1 == b0 != width:
        return "logit"  # x [R, D] @ W^T [D, P] -> [R, P]
    if a1 == width and b0 == width:
        return "dx"  # g [R, P] @ W [P, D] -> [R, D]
    if a0 == width and a1 == b0:
        return "dw"  # sampled g^T [P, R / GROUP] @ x [R / GROUP, D] -> [P, D]
    return None


def busy_union(intervals):
    """Total length covered by [start, end) intervals (overlaps counted once)."""
    total, lo, hi = 0.0, None, None
    for start, end in sorted(intervals):
        if hi is None or start > hi:
            if hi is not None:
                total += hi - lo
            lo, hi = start, end
        else:
            hi = max(hi, end)
    return total + (hi - lo if hi is not None else 0.0)


def _device_us(event):
    value = getattr(event, "device_time_total", None)
    return value if value is not None else getattr(event, "cuda_time_total", 0.0)


def summarize_kernels(events, width, cuda_type):
    """profiler events -> busy_us, lm_head parts (us), calls, host sync us, kernel groups (us)."""
    busy, groups = [], defaultdict(float)
    lm, calls = defaultdict(float), defaultdict(int)
    host_sync = 0.0
    for e in events:
        span = e.time_range.end - e.time_range.start
        if e.device_type == cuda_type:
            busy.append((e.time_range.start, e.time_range.end))
            groups[kernel_group(e.name)] += span
            if e.name in CE_KERNELS:
                lm["weighted_ce"] += span
                calls["weighted_ce"] += 1
            elif e.name == GATHER_KERNEL:
                lm["row_gather"] += span
                calls["row_gather"] += 1
        elif e.name in SYNC_CALLS:
            host_sync += span
        elif e.name == GEMM_OP:
            kind = classify_gemm(getattr(e, "input_shapes", None), width)
            if kind:
                lm[f"{kind}_gemm"] += _device_us(e)
                calls[f"{kind}_gemm"] += 1
        elif e.name == DW_OP:
            lm["dw_op"] += _device_us(e)
            calls["dw_op"] += 1
    return busy_union(busy), dict(lm), dict(calls), host_sync, dict(groups)


class NestedProfile:
    """Per-trial profile state; inactive (every hook a no-op) unless RTX_PROFILE_STEPS is set."""

    def __init__(self, spec, max_steps, out, print0, describe, counts=None, schedule=None,
                 event=None, sync=None, profiler=None):
        self.window = parse_steps(spec)
        self.out = Path(out) if out else None
        self.print0 = print0
        self.describe = describe
        self.state = "off"
        self.host = defaultdict(float)
        self.gpu = defaultdict(list)
        self.kernel_microbatches = 0
        self._event, self._sync, self._profiler = event, sync, profiler
        if not self.window:
            return
        a, b = self.window
        self.kernel_end = 2 * b - a
        if max_steps is None or max_steps < self.kernel_end:
            raise ValueError(f"RTX_PROFILE_STEPS {a}:{b} needs RTX_MAX_STEPS >= {self.kernel_end} "
                             f"(a clean and a profiled window of {b - a} steps each)")
        if counts is not None and len({counts[s] for s in range(a, self.kernel_end)}) != 1:
            raise ValueError("RTX_PROFILE_STEPS: both windows must keep one candidate count")
        if schedule is not None:
            edges = {start for start, _ in schedule.boundaries} | set(schedule.window_change_steps())
            if any(s in edges for s in range(a + 1, self.kernel_end)):
                raise ValueError("RTX_PROFILE_STEPS: both windows must stay inside one stage and attention window")
        self.width = counts[b] if counts is not None else None

    @classmethod
    def disabled(cls):
        return cls(None, None, None, None, {})

    def phase(self, name):
        if self.state == "kernels" and name == "forward":
            self.kernel_microbatches += 1
        if self.state != "clean":
            return contextlib.nullcontext()
        return self._timed(name)

    @contextlib.contextmanager
    def _timed(self, name):
        start = self._new_event() if name in GPU_PHASES else None
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.host[name] += 1000 * (time.perf_counter() - t0)
            if start is not None:
                self.gpu[name].append((start, self._new_event()))

    def _new_event(self):
        if self._event is None:
            import torch
            self._event = lambda: torch.cuda.Event(enable_timing=True)
        e = self._event()
        e.record()
        return e

    def _synchronize(self):
        if self._sync is None:
            import torch
            self._sync = torch.cuda.synchronize
        self._sync()

    def before_step(self, step):
        """At the top of the timed loop's body, before the step's data and validation."""
        if not self.window or self.state == "done":
            return
        a, b = self.window
        if step == a:
            self._synchronize()
            self.state, self.t_clean = "clean", time.perf_counter()
        elif step == b:
            self._synchronize()
            self.clean_ms = 1000 * (time.perf_counter() - self.t_clean)
            if self._profiler is None:
                from torch.profiler import ProfilerActivity, profile
                self._profiler = lambda: profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                                                 record_shapes=True)
            self.prof = self._profiler()
            self.prof.__enter__()
            self.state, self.t_kernels = "kernels", time.perf_counter()
        elif step == self.kernel_end:
            self._synchronize()
            kernel_ms = 1000 * (time.perf_counter() - self.t_kernels)
            self.prof.__exit__(None, None, None)
            self.state = "done"
            self.report(kernel_ms)

    def report(self, kernel_ms):
        from torch.autograd import DeviceType
        a, b = self.window
        n = b - a
        clean_mb = len(self.gpu["forward"])
        host = {k: self.host[k] / n for k in PHASES}
        host["rest"] = self.clean_ms / n - sum(host.values())
        gpu = {k: sum(s.elapsed_time(e) for s, e in self.gpu[k]) / n for k in GPU_PHASES}
        busy_us, lm, calls, sync_us, groups = summarize_kernels(self.prof.events(), self.width, DeviceType.CUDA)
        busy = busy_us / 1000 / n
        traced_wall = kernel_ms / n
        uncovered = traced_wall - busy if 0 < busy <= traced_wall else None
        result = dict(
            arm=self.describe, width=self.width, clean_steps=[a, b], kernel_steps=[b, self.kernel_end],
            microbatches_per_step=dict(clean=clean_mb / n, kernels=self.kernel_microbatches / n),
            clean=dict(wall_ms=self.clean_ms / n, host_ms=host, gpu_ms=gpu),
            kernels=dict(wall_ms=traced_wall, busy_ms=busy, uncovered_ms=uncovered, host_sync_ms=sync_us / 1000 / n,
                         lm_head_ms={k: v / 1000 / n for k, v in sorted(lm.items())},
                         calls_per_step={k: v / n for k, v in sorted(calls.items())},
                         top_kernels_ms=[[k, v / 1000 / n] for k, v in
                                         sorted(groups.items(), key=lambda kv: -kv[1])[:30]]),
        )
        if self.out is not None:
            self.out.parent.mkdir(parents=True, exist_ok=True)
            self.out.write_text(json.dumps(result, indent=1) + "\n")
        short = dict(arm=self.describe, wall=round(result["clean"]["wall_ms"], 2),
                     build=round(host["build"], 2), upload=round(host["upload"], 2),
                     gpu_backward=round(gpu["backward"], 2), busy=round(busy, 2),
                     profiled_wall=round(traced_wall, 2),
                     profiled_uncovered_ms=round(uncovered, 2) if uncovered is not None else None,
                     lm_head={k: round(v, 2) for k, v in result["kernels"]["lm_head_ms"].items()})
        self.print0("PROFILE_SUMMARY " + json.dumps(short), console=True)
        return result
