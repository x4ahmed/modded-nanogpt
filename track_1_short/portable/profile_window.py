"""Kernel profile of a window of training steps: RTX_PROFILE_STEPS=start:end (default off).

Diagnostic only, never on a timed run: it requires RTX_MAX_STEPS (a short run). The window is synchronized
on both ends, so it holds exactly the kernels of steps start .. end-1 (the CUDA-graph replays included:
CUPTI traces the kernels inside a graph). Every GPU kernel and copy is summed by name into
RTX_PROFILE_OUT (JSON, default logs/profile.json) with the window's microbatch count, and one line
`RTX_PROFILE ...` goes to the console. tools/profile_compare.py compares two such files.
"""
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

# Inductor numbers its kernels per compiled graph (triton_poi_fused_add_mul_17); a change upstream in the
# graph renumbers the rest, so the comparison groups by the name without the trailing number.
_INDUCTOR_SUFFIX = re.compile(r"^(triton_(?:poi|red|per|tem)_\w*?)_\d+$")


def parse_steps(spec):
    """'200:210' -> (200, 210); '' or None -> None."""
    if not spec:
        return None
    start, end = (int(x) for x in spec.split(":"))
    if not 0 <= start < end:
        raise ValueError(f"RTX_PROFILE_STEPS must be start:end with 0 <= start < end, got {spec!r}")
    return start, end


def kernel_group(name):
    m = _INDUCTOR_SUFFIX.match(name)
    return m.group(1) if m else name


def summarize(kernels):
    """[(name, duration_us)] -> {group: {"calls": n, "us": total}}."""
    out = defaultdict(lambda: {"calls": 0, "us": 0.0})
    for name, us in kernels:
        g = out[kernel_group(name)]
        g["calls"] += 1
        g["us"] += us
    return dict(out)


class ProfileWindow:
    def __init__(self, spec, out, max_steps, print0):
        self.window = parse_steps(spec)
        self.out = Path(out or "logs/profile.json")
        self.print0 = print0
        self.prof = None
        self.microbatches = 0
        if self.window and max_steps is None:
            raise ValueError("RTX_PROFILE_STEPS needs RTX_MAX_STEPS: profiling is for short diagnostic runs only")
        if self.window and self.window[1] > max_steps:
            raise ValueError(f"RTX_PROFILE_STEPS end {self.window[1]} is past RTX_MAX_STEPS {max_steps}")

    def before_step(self, step):
        if not self.window or step != self.window[0]:
            return
        import torch
        from torch.profiler import ProfilerActivity, profile
        torch.cuda.synchronize()
        self.prof = profile(activities=[ProfilerActivity.CUDA])
        self.prof.__enter__()
        self.t0 = time.perf_counter()

    def after_step(self, step, microbatches):
        if self.prof is None:
            return
        self.microbatches += microbatches
        if step != self.window[1] - 1:
            return
        import torch
        torch.cuda.synchronize()
        wall_ms = 1000 * (time.perf_counter() - self.t0)
        self.prof.__exit__(None, None, None)
        kernels = [(e.name, e.time_range.end - e.time_range.start) for e in self.prof.events()
                   if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA]
        groups = summarize(kernels)
        report = dict(steps=list(self.window), microbatches=self.microbatches, wall_ms=wall_ms,
                      chorus=" ".join([os.environ.get("RTX_CHORUS", "off")] + [  # with the speed-variant knobs set
                          f"{k.removeprefix('RTX_CHORUS_').lower()}={os.environ[k]}" for k in
                          ("RTX_CHORUS_LAYERS", "RTX_CHORUS_NARROW", "RTX_CHORUS_FUSED", "RTX_CHORUS_SCALE")
                          if k in os.environ]), kernels=groups)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.out.write_text(json.dumps(report, indent=1) + "\n")
        total_ms = sum(g["us"] for g in groups.values()) / 1000
        self.print0(f"RTX_PROFILE steps={self.window[0]}:{self.window[1]} microbatches={self.microbatches} "
                    f"kernels={len(kernels)} kernel_ms={total_ms:.1f} wall_ms={wall_ms:.1f} out={self.out}", console=True)
        self.prof = None
