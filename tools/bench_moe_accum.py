"""RTX 5090 check of both dW paths, then isolated CUDA-event timings on synthetic tensors."""
import os
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__":
    for key in list(os.environ):
        if key.startswith("RTX_") or key == "NUM_SCHEDULED_ITERATIONS":
            del os.environ[key]
    os.environ["PORTABLE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from track_1_short.perf.kernels import moe_mlp as mm

LAYERS, D, TOKENS = 5, 768, 16384


def measure(cases, repeats=20):
    """Warm every case. Alternate order within adjacent rounds."""
    for fn in cases.values():
        for _ in range(5):
            fn()
    torch.cuda.synchronize()
    events = {name: [] for name in cases}
    for i in range(repeats):
        for name in (list(cases) if i % 2 == 0 else list(reversed(cases))):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            cases[name]()
            end.record()
            events[name].append((start, end))
    torch.cuda.synchronize()
    return {name: median(a.elapsed_time(b) * 1000 for a, b in pairs) for name, pairs in events.items()}


def projections(e, h, skew=False):
    """One full microbatch per layer, including the router's 128-row padding."""
    jobs = []
    for layer in range(LAYERS):
        route = torch.randint(0, e - int(skew), (TOKENS,), device="cuda")
        if skew:
            route[:TOKENS // 3] = 0  # one busy expert, last expert empty
        _, src, offs, _, _ = mm.moe_dispatch(route, e)
        m = src.numel()
        def operand(rows, dtype):
            x = torch.randn(rows, m, device="cuda")
            x[:, src >= TOKENS] = 0
            return x.to(dtype)
        for down in (1, 0):
            a = operand(h, mm.E4M3 if down else mm.E5M2)
            b = operand(D, mm.E5M2 if down else mm.E4M3)
            jobs.append((a, b, offs, (2 * layer + down) * e))
    return jobs


def bench_dw(e, h):
    shape = (2 * LAYERS * e, h, D)
    tmp = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    reference = torch.zeros(shape, device="cuda")
    direct = torch.zeros_like(reference)
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    sa = torch.tensor([0.0173], device="cuda")
    sb = torch.tensor([0.0311], device="cuda")
    regular = projections(e, h)

    def backward(jobs, dest):
        for a, b, offs, slot in jobs:
            torch.ops.nanogpt_moe.dw_into_bank(a, b, offs, sa, sb, dest, slot, flag)

    def collect():
        torch._foreach_add_([reference], [tmp])

    def original():
        backward(regular, tmp)
        collect()

    cases = {"original_us": original}
    skew = projections(e, h, skew=True)
    for n in (8, 24):
        reference.zero_()
        direct.zero_()
        for i in range(n):
            jobs = regular if i % 2 == 0 else skew
            sa.fill_((1 if i % 3 else -1) * (0.0173 + i * 0.0007))
            backward(jobs, tmp)
            collect()
            backward(jobs, direct)
            if i in (0, 1, n - 1) and not torch.equal(reference, direct):
                raise RuntimeError(f"dW mismatch window={n} microbatch={i+1} "
                                   f"max_abs={(reference - direct).abs().max().item()}")
        if not torch.isfinite(direct).all() or not direct.any():
            raise RuntimeError("Invalid accumulated expert gradients")
        print(f"MOE_CHECK shape={e}x{h} window={n} exact=yes empty_expert=yes slots={2 * LAYERS * e}")
    del skew, jobs
    sa.fill_(0.0173)
    cases["direct_us"] = lambda: backward(regular, direct)
    stats = measure(cases)
    stats.update(measure({"collect_alone_us": collect}))
    print(f"MOE_DW shape={e}x{h} " + " ".join(f"{k}={v:.2f}" for k, v in stats.items()))
    return stats


@torch.no_grad()
def main():
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Use the allocated RTX 5090 for this profile")
    torch.manual_seed(999)
    print(f"MOE_DEVICE {torch.cuda.get_device_name()} torch={torch.__version__}")
    timings = bench_dw(8, 1024)
    saved = timings["original_us"] - timings["direct_us"]
    print(f"MOE_PROFILE status=pass saved_us_per_microbatch={saved:+.2f} projected_s={saved * 17620 / 1e6:+.3f}")


if __name__ == "__main__":
    main()
