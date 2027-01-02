"""torch.profiler accounting without double counting (analysis/fp8-overhead-466).

The shared-QK study summed every CUDA-side profiler event, which counts the compiled graph's own GPU range (a
gpu_user_annotation spanning its kernels) on top of the kernels inside it, so compiled runs showed more GPU time than
wall time (negative idle). Here only device activities count (kernels, memcpys, memsets: the trace's "kernel",
"gpu_memcpy" and "gpu_memset" categories; never annotations or ranges), and GPU busy time is the union of their
intervals inside the measured window, so it can never exceed the window and idle is in [0, 1].
CPU side: per operator name, calls and summed duration of the "cpu_op" events (custom ops appear by name, e.g.
nanogpt::selected_lt), with nested ranges of the same name counted once (only the outermost).
"""
import json

DEVICE_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")


def union_us(intervals):
    """Total length of the union of [start, end) intervals."""
    total, cur_start, cur_end = 0.0, None, None
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_end is not None:
        total += cur_end - cur_start
    return total


def clip(intervals, lo, hi):
    return [(max(s, lo), min(e, hi)) for s, e in intervals if min(e, hi) > max(s, lo)]


def kind_of(name):
    n = name.lower()
    if "memcpy" in n or "memset" in n:
        return "copy"
    if "_bf16_backward" in n or "norm_rope_pack_fp8_backward" in n:
        return "norm_rope_bwd"
    if "qk_norm_rope_forward" in n:
        return "norm_rope_fwd"
    if "quant" in n or "glue_fp8" in n or n.strip("_") in ("pack", "amax") or "_amax" in n:
        return "quantize"
    if any(t in n for t in ("gemm", "cutlass", "xmma", "nvjet", "sm90_", "sm100_", "sm120_", "cublas", "matmul",
                            "_mma")):
        return "gemm"
    if "transpose" in n:
        return "transpose"
    if n.startswith("triton_"):
        return "fused_elementwise"
    return "elementwise/other"


def summarize_events(events, window=None, iterations=1):
    """events: chrome-trace dicts (ph 'X', ts/dur in us, cat, name). window (lo, hi) in trace us: the measured region
    (default: first to last device activity). Returns per iteration: device activities, summed device time, busy
    (union) time, idle fraction of the window, device time by kind, and the CPU op table."""
    device = [e for e in events if e.get("ph") == "X" and e.get("cat") in DEVICE_CATEGORIES]
    spans = [(float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0.0))) for e in device]
    if window is None:
        window = (min(s for s, _ in spans), max(e for _, e in spans)) if spans else (0.0, 0.0)
    lo, hi = window
    inside = clip(spans, lo, hi)
    busy = union_us(inside)
    width = max(hi - lo, 0.0)
    by_kind = {}
    for e, (s, t) in zip(device, spans):
        if t <= lo or s >= hi:
            continue
        slot = by_kind.setdefault(kind_of(e.get("name", "")), {"count": 0, "us": 0.0})
        slot["count"] += 1
        slot["us"] += min(t, hi) - max(s, lo)
    n = max(iterations, 1)
    for slot in by_kind.values():
        slot["count"] /= n
        slot["us"] /= n
    kernels = sum(1 for e, (s, t) in zip(device, spans) if e.get("cat") == "kernel" and t > lo and s < hi)
    return {"window_us": width / n, "device_events": len(inside) / n, "kernels": kernels / n,
            "device_sum_us": sum(t - s for s, t in inside) / n, "busy_us": busy / n,
            "idle_frac": (1.0 - busy / width) if width > 0 else 0.0, "by_kind": by_kind,
            "cpu_ops": cpu_ops(events, window, n)}


def cpu_ops(events, window, iterations=1):
    """{name: {calls, us}} per iteration over cpu_op events inside the window, outermost occurrence of a name only."""
    lo, hi = window
    ops = sorted((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0.0)), e.get("name", ""), e.get("tid"))
                 for e in events if e.get("ph") == "X" and e.get("cat") == "cpu_op")
    open_until = {}
    out = {}
    for s, t, name, tid in ops:
        if t <= lo or s >= hi:
            continue
        key = (name, tid)
        if open_until.get(key, -1.0) > s:     # nested inside an open range of the same name on this thread
            continue
        open_until[key] = t
        slot = out.setdefault(name, {"calls": 0, "us": 0.0})
        slot["calls"] += 1
        slot["us"] += t - s
    n = max(iterations, 1)
    return {k: {"calls": v["calls"] / n, "us": v["us"] / n} for k, v in out.items()}


def load_trace(path):
    with open(path) as f:
        data = json.load(f)
    return data["traceEvents"] if isinstance(data, dict) else data


def window_of(events, name):
    """(start, end) in trace us of the user annotation range called `name` (the measured region)."""
    for e in events:
        if e.get("ph") == "X" and e.get("name") == name and e.get("cat") in ("user_annotation", "cpu_op"):
            return float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0.0))
    raise KeyError(f"no range {name!r} in the trace")


def profile_fn(fn, iterations, trace_path, warm=1):
    """Run fn `iterations` times under torch.profiler inside one annotated, synchronized window; write the chrome trace
    to trace_path and return summarize_events over that window (GPU only)."""
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with record_function("fp8ovh_window"):
            for _ in range(iterations):
                fn()
            torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    events = load_trace(trace_path)
    return summarize_events(events, window_of(events, "fp8ovh_window"), iterations)
