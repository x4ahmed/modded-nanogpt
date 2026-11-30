"""Stage 0 of fast P2 (hc-streams): the bandwidth floor of n residual streams, one GPU, no training.

Question: can any implementation of P2 (n = 4 streams, per-token read / write weights on all 17 compute
sublayers) pay for its -6.15 mnat on the port? At 0.43% port time per mnat, break-even is +2.6% port time.

Per sublayer, forward and backward, eager and torch.compile(dynamic=False, fullgraph=True), each timed as
one CUDA graph replay (as the port replays its step graphs) with L2 flushed before every replay:
  record  the record's single-stream ops (model/gpt.py, fp8 path): h = norm(x); x <- scale(r, x) + y
  p2      the branch's ops (perf/hyper_streams.py): coefficients(X); h = norm(read(X, H_pre));
          X <- write(X, r, H_post, y)
  touch   X * 0.9 on n = 1 and n streams: one read + one write forward, one read + one write backward, the
          least any implementation must move per sublayer. touch(n) - touch(1) = the floor of n-1 extra streams.
The backward is torch.autograd.grad of (h, X_new) with fixed random output gradients, w.r.t. every input
(x / X, r, y and phi, alpha, bias), so no .grad accumulation is timed.

Projection: extra us per sublayer x 17 sublayers x 20,060 microbatches, against the baseline's 41.9 ms per
microbatch (840.5 s). Lower bound for the floor: the other n-wide ops of P2 (injections, readouts at the
cache layers, the layer-6 skip, the MUDD recombination) are not counted.

Rule (user, 2026-11-30, docs/hc-streams.md "Stage 0"): compiled touch floor > 2.6% -> verdict=PARK (fast P2
cannot pay on the port; do not build stage A); <= 2.6% -> verdict=BUILD_STAGE_A.

Run from the repo root on one GPU: python -u tools/bench_hc_floor.py. --cpu-tiny: a CPU wiring check only
(tiny shapes, eager, one forward and backward per case, no timing, no verdict).
"""
import argparse
from pathlib import Path
import statistics
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from track_1_short.perf import hyper_streams as hs  # noqa: E402
from track_1_short.perf.residual_fusion import scale  # noqa: E402

TOKENS, DIM, STREAMS = 16384, 768, 4          # port microbatch (RTX_MICROBATCH_TOKENS), model_dim, P2's n
SUBLAYERS, MICROBATCHES, BASE_MS = 17, 20060, 41.9
THRESHOLD_PCT = 2.6                            # -6.15 mnat x 0.43% port time per mnat
WARM_ITERATIONS, WARM_REPLAYS = 3, 5


def project(extra_us: float) -> tuple[float, float]:
    """(percent of baseline port time, seconds over the run) for extra_us per sublayer per microbatch."""
    seconds = extra_us * SUBLAYERS * MICROBATCHES / 1e6
    return 100 * seconds / (BASE_MS * MICROBATCHES / 1e3), seconds


def verdict(touch_floor_pct: float) -> str:
    return "PARK" if touch_floor_pct > THRESHOLD_PCT else "BUILD_STAGE_A"


def record_ops(x, r, y):
    """The record's stream ops around one sublayer: its input norm(x) and x <- scale(r, x) + y."""
    return F.rms_norm(x, (x.size(-1),)), scale(r, x) + y


def p2_ops(x, r, y, phi, alpha, bias):
    """P2's stream ops around one sublayer (model/gpt.py under hc_live): coefficients, read, norm, write."""
    pre, post = hs.coefficients(x, phi, alpha, bias)
    return F.rms_norm(hs.read(x, pre), (x.size(-1),)), hs.write(x, r, post, y)


def touch(x):
    return x * 0.9


def make_cases(tokens: int, dim: int, n: int, device, dtype):
    """name -> (fn, inputs needing grad, output gradients), shapes as in the model (B = 1)."""
    gen = torch.Generator(device=device).manual_seed(0)
    rand = lambda *shape, dt=dtype: torch.randn(*shape, generator=gen, device=device, dtype=dt)
    leaf = lambda t: t.requires_grad_()
    x, y = leaf(rand(1, tokens, dim)), leaf(rand(1, tokens, dim))
    states = {k: leaf(rand(k, 1, tokens, dim)) for k in sorted({1, n})}
    r = leaf(torch.tensor(1.05, device=device))                                   # fp32 0-D resid lambda
    phi = leaf(0.02 * rand(n, dim, 2 * n))                                        # bf16, as cast_matrix_weights_bf16
    alpha = leaf(torch.full((2,), hs.HC_ALPHA_INIT, device=device))               # fp32
    bias = leaf(hs.initial_bias(SUBLAYERS, n)[0].to(device))                      # fp32
    g_h, g_x = rand(1, tokens, dim), rand(n, 1, tokens, dim)
    return {
        "record": (record_ops, (x, r, y), (g_h, rand(1, tokens, dim))),
        "p2": (p2_ops, (states[n], r, y, phi, alpha, bias), (g_h, g_x)),
        "touch1": (touch, (states[1],), (rand(1, 1, tokens, dim),)),
        f"touch{n}": (touch, (states[n],), (g_x,)),
    }


def fwd_bwd(fn, inputs, grad_outputs):
    outs = fn(*inputs)
    outs = outs if isinstance(outs, tuple) else (outs,)
    return torch.autograd.grad(outs, inputs, grad_outputs)


def time_case(fn, inputs, grad_outputs, samples: int, flush: torch.Tensor) -> tuple[float, float, str]:
    """(median us, min us, timing) of one forward + backward, L2 flushed before each sample."""
    run = lambda: fwd_bwd(fn, inputs, grad_outputs)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # compiles, autotunes and cuBLAS setup happen here, outside the capture
        for _ in range(WARM_ITERATIONS):
            run()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph, timing = torch.cuda.CUDAGraph(), "cuda_graph"
    try:
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            static_grads = run()  # noqa: F841 (keeps the graph's outputs alive)
        step = graph.replay
    except RuntimeError as err:  # reported on its own line and in every result line of this case
        print(f"HC_FLOOR warning=graph_capture_failed error={str(err).splitlines()[0]!r} timing=stream", flush=True)
        torch.cuda.synchronize()
        graph, timing, step = None, "stream", run
    for _ in range(WARM_REPLAYS):
        step()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(samples)]
    for start, end in events:
        flush.zero_()
        start.record()
        step()
        end.record()
    torch.cuda.synchronize()
    us = [start.elapsed_time(end) * 1e3 for start, end in events]
    del graph
    torch.cuda.empty_cache()
    return statistics.median(us), min(us), timing


def cpu_tiny() -> None:
    """Every case once in eager fp32 on the CPU: shapes, finiteness and gradient wiring only."""
    cases = make_cases(64, DIM, STREAMS, "cpu", torch.float32)
    for name, (fn, inputs, grad_outputs) in cases.items():
        grads = fwd_bwd(fn, inputs, grad_outputs)
        for t, g in zip(inputs, grads):
            assert g.shape == t.shape and torch.isfinite(g).all(), name
    print(f"HC_FLOOR cpu_tiny=pass cases={','.join(cases)}", flush=True)


def main(argv=None) -> str | None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--cpu-tiny", action="store_true")
    args = parser.parse_args(argv)
    if args.cpu_tiny:
        cpu_tiny()
        return None
    if not torch.cuda.is_available():
        raise SystemExit("bench_hc_floor needs a CUDA GPU (use --cpu-tiny for the CPU wiring check)")

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    l2 = getattr(props, "L2_cache_size", 0) or 128 * 2**20
    flush = torch.empty(max(2 * l2, 256 * 2**20), dtype=torch.uint8, device=device)
    n = STREAMS
    print(f"HC_FLOOR gpu={props.name!r} cc={props.major}.{props.minor} torch={torch.__version__} "
          f"l2_mib={l2 / 2**20:.0f} tokens={TOKENS} dim={DIM} streams={n} dtype=bf16 sublayers={SUBLAYERS} "
          f"microbatches={MICROBATCHES} base_ms_per_microbatch={BASE_MS} samples={args.samples}", flush=True)

    summary = {}
    for mode in ("eager", "compiled"):
        us = {}
        for name, (fn, inputs, grad_outputs) in make_cases(TOKENS, DIM, n, device, torch.bfloat16).items():
            if mode == "compiled":
                fn = torch.compile(fn, dynamic=False, fullgraph=True)
            med, low, timing = time_case(fn, inputs, grad_outputs, args.samples, flush)
            us[name] = med
            print(f"HC_FLOOR case mode={mode} op={name} median_us={med:.1f} min_us={low:.1f} timing={timing}",
                  flush=True)
        p2_extra, touch_extra = us["p2"] - us["record"], us[f"touch{n}"] - us["touch1"]
        p2_pct, p2_s = project(p2_extra)
        touch_pct, touch_s = project(touch_extra)
        gbps = 4 * (n - 1) * TOKENS * DIM * 2 / (touch_extra * 1e-6) / 1e9 if touch_extra > 0 else float("nan")
        print(f"HC_FLOOR mode={mode} record_ops_us={us['record']:.1f} p2_ops_us={us['p2']:.1f} "
              f"p2_extra_us={p2_extra:.1f} p2_ops_pct={p2_pct:.2f} p2_ops_s={p2_s:.1f} "
              f"touch1_us={us['touch1']:.1f} touch{n}_us={us[f'touch{n}']:.1f} touch_extra_us={touch_extra:.1f} "
              f"touch_floor_pct={touch_pct:.2f} touch_floor_s={touch_s:.1f} touch_extra_gbps={gbps:.0f}", flush=True)
        summary[mode] = (us, p2_pct, touch_pct, touch_s)

    us, p2_pct, touch_pct, touch_s = summary["compiled"]
    result = verdict(touch_pct)
    print(f"HC_FLOOR touch_floor_pct={touch_pct:.2f} p2_ops_pct={p2_pct:.2f} record_ops_us={us['record']:.1f} "
          f"p2_ops_us={us['p2']:.1f} touch_floor_s={touch_s:.1f} eager_p2_ops_pct={summary['eager'][1]:.2f} "
          f"threshold_pct={THRESHOLD_PCT} (compiled; x{SUBLAYERS} sublayers x{MICROBATCHES} microbatches vs "
          f"{BASE_MS} ms/microbatch)", flush=True)
    print(f"HC_FLOOR verdict={result} touch_floor_pct={touch_pct:.2f} threshold_pct={THRESHOLD_PCT}", flush=True)
    return result


if __name__ == "__main__":
    main()
