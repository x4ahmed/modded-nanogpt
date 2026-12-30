"""GPU time of the Chorus read alone on one H100, at the run's per-rank shapes: proj against fp8, forward + backward.

    python records/track_1_short/2026-12-28_ChorusOn422/chorus_bench.py     (repository root; GPUs otherwise idle)

Per mode and per-rank token count (16k: stages 1 and 5; 32k: stage 2; 48k: stage 3; 40k: taper), both layers' reads
(layer 2: P [768, 768], layer 8: P [384, 768]) compiled as one graph (torch.compile, fullgraph), with z's and both
reads' gradients as in training. Prints:
  - kernel ms per call: the summed CUDA kernel time (torch.profiler), what a CUDA-graphed step pays; and the wall ms
    per call between CUDA events (adds launch gaps, which the run's CUDA graphs mostly remove);
  - the ms per 16k tokens, to compare with stage_time.py's measured "extra ms per 16k tokens/rank" (if the run's
    extra is much larger than this, the cost is outside the read: fusions it broke, memory traffic, communication);
  - the top kernels of the 48k call for each mode, grouped into quantize/cast, fp8 GEMM, bf16 GEMM and elementwise.
Not covered: the replicated Adam update and all-reduce of the 884,880 new parameters (per step, not per token), and
any effect on #422's own kernels around the read.
"""
import argparse
import os
import sys

sys.path[0] = os.getcwd()  # the repository root, not this folder
import torch
from torch.profiler import ProfilerActivity, profile

from track_1_short import chorus

H, HD, DIM = 6, 128, 768
V_DIMS = (128, 64)
TOKENS = (16, 32, 40, 48)  # thousands of tokens per rank per step (x 1024)


def build(mode, tokens, device, backend):
    model = torch.nn.Module()
    model.num_heads, model.ngram_dim, model.device = H, DIM, device
    chorus.init_read(model, mode, list(V_DIMS))
    gen = torch.Generator(device="cpu").manual_seed(0)
    with torch.no_grad():
        model.chorus_proj.copy_(0.02 * torch.randn(model.chorus_proj.shape, generator=gen))
        model.chorus_gate.copy_(0.5 * torch.randn(model.chorus_gate.shape, generator=gen))
    z = torch.randn(1, tokens, DIM, generator=gen).bfloat16().to(device).requires_grad_()
    head = torch.randn(1, tokens, 6, generator=gen).bfloat16().to(device)
    grads = [torch.randn(1, tokens, H, HD, generator=gen).bfloat16().to(device) for _ in V_DIMS]

    def forward(z, head):
        prep = chorus.prepare(model, z)
        return [chorus.read(z, head, *r, HD, prep) for r in chorus.weights(model).values()]

    compiled = torch.compile(forward, backend=backend, fullgraph=True)

    def call():
        torch.autograd.backward(compiled(z, head), grads)
        z.grad = None
        model.chorus_proj.grad = model.chorus_gate.grad = None

    return call


def kernel_rows(prof):
    """[(name, kernel us total)] of the CUDA kernels in a profile."""
    rows = []
    for event in prof.key_averages():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            rows.append((event.key, getattr(event, "self_device_time_total", 0) or getattr(event, "self_cuda_time_total", 0)))
    return rows


def group(name):
    n = name.lower()
    if any(k in n for k in ("scaled_mm", "e4m3", "e5m2", "f8f8", "fp8")):
        return "fp8 GEMM"
    if "gemm" in n or "cutlass" in n or "sm90_xmma" in n or "ampere" in n or "nvjet" in n:
        return "GEMM"
    if "amax" in n or "reduce" in n:
        return "amax/reduce"
    return "elementwise/other"


def measure(call, iters, device):
    for _ in range(5):
        call()
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
    for _ in range(iters):
        call()
    if cuda:
        end.record()
        torch.cuda.synchronize(device)
        wall = start.elapsed_time(end) / iters
    else:
        wall = float("nan")
    with profile(activities=[ProfilerActivity.CUDA] if cuda else [ProfilerActivity.CPU]) as prof:
        for _ in range(iters):
            call()
        if cuda:
            torch.cuda.synchronize(device)
    rows = kernel_rows(prof)
    return sum(us for _, us in rows) / iters / 1000, wall, [(name, us / iters / 1000) for name, us in rows]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--tokens", type=int, nargs="*", default=[k * 1024 for k in TOKENS])
    parser.add_argument("--backend", default="inductor")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    torch._dynamo.config.capture_scalar_outputs = True
    torch._dynamo.config.cache_size_limit = 64
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"CHORUS_BENCH device={name} torch={torch.__version__} iters={args.iters}")
    print("| Mode | Tokens/rank | Kernel ms/call | Wall ms/call | Kernel ms per 16k tokens |")
    print("| --- | --- | --- | --- | --- |")
    tops = {}
    for mode in ("proj", "fp8"):  # the two-layer reads this kit measured (lean: 2026-12-30_ChorusL8On422)
        for tokens in args.tokens:
            kernel, wall, rows = measure(build(mode, tokens, device, args.backend), args.iters, device)
            print(f"| {mode} | {tokens // 1024}k | {kernel:.3f} | {wall:.3f} | {kernel * 16384 / tokens:.3f} |")
            tops[mode] = (tokens, rows)
    for mode, (tokens, rows) in tops.items():
        groups = {}
        for kname, ms in rows:
            groups[group(kname)] = groups.get(group(kname), 0.0) + ms
        print(f"\n{mode} at {tokens // 1024}k tokens, by group: "
              + ", ".join(f"{g} {ms:.3f} ms" for g, ms in sorted(groups.items(), key=lambda x: -x[1])))
        for kname, ms in sorted(rows, key=lambda x: -x[1])[:8]:
            print(f"  {ms:.3f} ms  {kname[:110]}")


if __name__ == "__main__":
    main()
