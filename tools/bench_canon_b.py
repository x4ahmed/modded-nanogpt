"""On the 5090, compare identical packed projections and their gradients before training."""
import argparse
from pathlib import Path
import statistics
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from track_1_short.perf.kernels import qkv_rope as qr
from track_1_short.portable.canon import segment_ids

MODES = ("baseline", "off", "reuse", "fused", "both")


def case(t, d, ssmax=True):
    """Same input, nonzero taps, key offset at 128 and fixed upstream adjoints across all modes."""
    h = 6
    width = 3 * h * d

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    boundaries = [0, 1, 4, 17, 30, 32, 33, 35, 63, 64, 65, 98, *range(197, t, 503), t, t]
    ids = segment_ids(torch.tensor(boundaries, dtype=torch.int32, device="cuda"), t)
    x = rand(1, t, 768).bfloat16().requires_grad_()
    w = (rand(width, 768) / 32).bfloat16().requires_grad_()
    scale = torch.tensor(0.875, device="cuda", requires_grad=True)
    sx, sw, sg = [torch.tensor([a], device="cuda") for a in (8 / 448, .25 / 448, 1 / 448)]
    xf = (x.detach()[0].float() / sx).to(torch.float8_e4m3fn)
    wf = (w.detach().float() / sw).to(torch.float8_e4m3fn)
    theta = rand(t, d // 2).repeat_interleave(2, dim=1)
    theta[:, 64:] = 0.
    f1, f2 = theta.cos().bfloat16(), theta.sin().bfloat16()
    f2[:, 1::2].neg_()
    log = rand(t) if ssmax else None
    s = torch.linspace(-.4, .4, h, device="cuda", requires_grad=True) if ssmax else None
    taps = (rand(4, width) * .04).requires_grad_()
    dy = tuple((rand(t, h, d) * .025).bfloat16() for _ in range(3))
    args = (x, w[:2*h*d], w[2*h*d:], wf, wf.T.contiguous(), sw, scale, sx, sg,
            f1, f2, h, False, d == 128, 64, xf, xf.T.contiguous(), log, s)
    params = (x, w, scale) + ((s,) if ssmax else ())

    def step(mode):
        base = mode == "baseline"
        y = qr.PackedFP8QKV(*args, None if base else taps, None if base else ids, mode=mode)
        grads = torch.autograd.grad(y, params if base else (*params, taps), dy)
        return (*y, *grads)
    return step


def check_packed(d, ssmax=True):
    step = case(512, d, ssmax)
    ref = step("off")
    for mode in MODES[2:]:
        got = step(mode)
        torch.testing.assert_close(got[:3], ref[:3], rtol=0., atol=0.)
        names = ["input", "projection", "scale"] + (["ssmax"] if ssmax else []) + ["taps"]
        errors = []
        for name, a, b in zip(names, got[3:], ref[3:], strict=True):
            diff = (a.float() - b.float()).norm()
            norm = b.float().norm()
            if not (torch.isfinite(norm) and norm > 0 and diff <= 1e-4 + .005 * norm):
                raise RuntimeError(f"{mode} d={d} bad {name} gradient: norm={norm}, error={diff}")
            errors.append((diff / norm).item())
        print(f"CANON_CHECK d={d} ssmax={ssmax} mode={mode} forward=exact worst_grad_rel={max(errors):.6g}")


def check_layouts(d):
    # Exercise a partial tile too. Compare both packed FP8 layouts byte for byte.
    t, h = 101, 6
    width = 3 * h * d
    ids = segment_ids(torch.tensor([0, 2, 29, 30, 33, 65, 100, t], device="cuda"), t)
    raw = torch.randn(t, width, device="cuda", dtype=torch.bfloat16)
    taps = torch.randn(4, width, device="cuda") * .06
    mixed = qr.rolling(raw, taps, ids)
    torch.testing.assert_close(mixed, qr.mix(raw, taps, ids), rtol=0, atol=0)
    qk = mixed[:, :2*h*d].view(t, 2*h, d)
    f = torch.randn(t, d, device="cuda", dtype=torch.bfloat16)
    grads = (torch.randn(t, h, 3*d, device="cuda", dtype=torch.bfloat16) * .03).chunk(3, -1)
    scale = torch.tensor([.01], device="cuda")
    log = torch.randn(t, device="cuda")
    s = torch.linspace(-.45, .45, h, device="cuda")
    row, col, dw, ds = qr.fused(*grads, qk, f, f, log, s, raw, taps, ids, scale, d == 128, 64)
    if not torch.equal(row.view(torch.uint8), col.view(torch.uint8).T):
        raise RuntimeError(f"Inconsistent FP8 gradient layouts d={d}")
    if not all(torch.isfinite(a.float()).all() for a in (row, dw, ds)):
        raise RuntimeError(f"Nonfinite packed backward d={d}")
    print(f"CANON_LAYOUT d={d} copies=identical")


def profile(d, rounds=10, reps=12):
    # Graph replay removes the Python launch gaps in short microbenchmarks.
    # This is isolated profiling only. The trainer and its timer stay unchanged.
    step = case(16384, d)
    graphs = {}
    for mode in MODES:
        for _ in range(4):
            step(mode)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = step(mode)
        graphs[mode] = (graph, outputs)
    for graph, _ in graphs.values():
        for _ in range(5):
            graph.replay()
    times = {key: [] for key in MODES}
    for r in range(rounds):
        order = MODES[r % len(MODES):] + MODES[:r % len(MODES)]
        for mode in order:
            g = graphs[mode][0]
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            g.replay()
            start.record()
            for _ in range(reps):
                g.replay()
            end.record()
            end.synchronize()
            times[mode].append(1000 * start.elapsed_time(end) / reps)
    medians = {mode: statistics.median(values) for mode, values in times.items()}
    for mode, median in medians.items():
        print(f"CANON_PROFILE d={d} mode={mode} median_us={median:.2f} "
              f"vs_original_us={median-medians['off']:+.2f}")
    return medians


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or "5090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Run on a single allocated RTX 5090")
    torch.manual_seed(999)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for d in (64, 128):
            check_layouts(d)
            for ss in (False, True):
                check_packed(d, ss)
        if not args.check_only:
            a, b = profile(64), profile(128)
            for mode in MODES:
                elapsed = a[mode] + b[mode]
                print(f"CANON_TOTAL mode={mode} projection_us={elapsed:.2f} "
                      f"vs_original_us={elapsed-a['off']-b['off']:+.2f} "
                      f"vs_baseline_us={elapsed-a['baseline']-b['baseline']:+.2f}")
    stream.synchronize()


if __name__ == "__main__":
    main()
