"""Phase 1 of the shared-QK study (docs/shared-qk-466.md): GPU time of the attention Q/K/V projection path on the #466
port, its own ('orig') against the shared-QK one, at the real shapes, microbatches, kernels and formats. RTX 5090:

    python tools/shared_qk_bench.py --out <dir>/bench.json [--quick] [--no-compile]

Per layer shape (narrow paired 0/2/5, half-V 1/8, wide 3/10; checked against MODEL_KW and gpt.py) and microbatch size
(the run's 16,384 / 20,480 / 24,576 tokens), one microbatch's forward and backward of the projection, from the x the
attention reads to dX and the weight gradients (x quantization, QK-norm, rotary, SSMax, pairing and key offset
included; attention itself and everything else excluded), for
  orig                 #466 (PackedFP8QKVFunction's computation, split into steps; bit-identical, see the check)
  fp8 / hybrid / bf16  the shared projection at ranks 128 and 192 (portable/shared_qk.py), and for the paired shape
  <config>+packed      V and Z from one GEMM (V copied dense) instead of two.
Timing modes, each in interleaved rounds (a new random variant order per round, the same shape and size per group):
  graph     CUDA-graph replays of the whole forward and backward: GPU time without host launch cost (what a
            CUDA-graphed run, as the 8xH100 record, pays)
  compiled  torch.compile of the same steps, launched normally: what the port (compiled, no CUDA graphs) pays,
            host launch cost included (CUDA events from first launch to last kernel)
  eager     the steps launched one by one; host = CPU time to issue one eager iteration
Per step (a CUDA graph of that step alone): GPU time and, from portable/shared_qk.step_model's first-order bytes and
FLOPs, the achieved bandwidth and arithmetic rate against this GPU's measured copy bandwidth and large-GEMM rates:
memory-bound, compute-bound or neither (overhead/latency: small-kernel fixed costs). torch.profiler over eager and
compiled iterations: kernels per iteration and their summed device time by kind. Per optimizer step, timed apart: the
weight caches each path refreshes (the optimizer's own cost for P/A/B is not measured: see the doc).
"""
import argparse
import ast
import json
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TOKENS = (16384, 20480, 24576)
RANKS = (128, 192)
ATTN_SCALE = {"narrow": 0.13, "half_v": 0.13, "wide": 0.085}


# ---------------------------------------------------------------------------------------------------------------
# Shapes and the schedule, from the repo (CPU)

def model_kw(path=ROOT / "train_gpt_rtx.py"):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "MODEL_KW" for t in node.targets):
            return {kw.arg: ast.literal_eval(kw.value) for kw in node.value.keywords}
    raise SystemExit("MODEL_KW not found")


def gpt_constants(path=ROOT / "track_1_short/model/gpt.py"):
    out = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def specs():
    from track_1_short.portable import shared_qk as sq
    kw, c = model_kw(), gpt_constants()
    return sq.specs_466(dim=kw["model_dim"], heads=kw["num_heads"], head_dim=kw["head_dim"], narrow=c["NARROW_HEAD_DIM"])


def check_specs():
    """The three shapes of specs_466 are the model's: layers, widths, pairing and key offset (gpt.py)."""
    kw, c = model_kw(), gpt_constants()
    attn = tuple(i for i in range(c["NUM_LAYERS"]) if i not in c["NO_ATTN_LAYERS"])
    wide, half_v, paired = c["LONG_WINDOW_LAYERS"], c["HALF_V_LAYERS"], set(c["PAIRED_HEAD_LAYERS"])
    narrow = tuple(i for i in attn if i not in wide + half_v)
    expect = {"narrow": (narrow, c["NARROW_HEAD_DIM"], kw["head_dim"]),
              "half_v": (half_v, c["NARROW_HEAD_DIM"], c["NARROW_HEAD_DIM"]),
              "wide": (wide, kw["head_dim"], kw["head_dim"])}
    names = []
    for s in specs():
        layers, qk, v = expect[s.name]
        assert (s.layers, s.qk_dim, s.v_dim, s.heads, s.dim) == (layers, qk, v, kw["num_heads"], kw["model_dim"]), s
        assert s.paired == all(i in paired for i in s.layers) and (s.paired or not any(i in paired for i in s.layers))
        assert s.key_offset == all(i in wide for i in s.layers)   # gpt.py: key_offset = layer in LONG_WINDOW_LAYERS
        names.append(s.name)
    return names


def launcher_env(path=ROOT / "run_rtx.sh"):
    return dict(re.findall(r'^export (\w+)="\$\{\1:-([^}]*)\}"', Path(path).read_text(), flags=re.M))


def schedule():
    """({microbatch tokens: microbatches per run}, optimizer steps per run) at the launcher's settings."""
    for key, value in launcher_env().items():
        os.environ.setdefault(key, value)
    import torch
    from track_1_short.config import LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, WS_POST_YARN_EXT, Hyperparameters
    from track_1_short.portable.config import VIRTUAL_WORLD, microbatches_per_rank
    from track_1_short.schedule import TrainingSchedule
    args = Hyperparameters()
    sch = TrainingSchedule(TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations,
                           device=torch.device("cpu"), cooldown_frac=LR_COOLDOWN_FRAC,
                           split_embed_stage=SPLIT_EMBED_STAGE, ws_post_yarn_ext=WS_POST_YARN_EXT)
    counts = {}
    for stage, (lo, hi) in zip(TRAINING_STAGES, sch.boundaries):
        rank_tokens = stage.batch_size // VIRTUAL_WORLD
        n = microbatches_per_rank(rank_tokens)
        counts[rank_tokens // n] = counts.get(rank_tokens // n, 0) + (hi - lo) * VIRTUAL_WORLD * n
    return counts, sch.total_steps


def run_microbatches():
    return schedule()[0]


def per_run_seconds(ms_by_tokens, counts, layers=1):
    """Seconds per run: each microbatch size's ms times its count, over `layers` layers of the shape."""
    return sum(ms_by_tokens[t] * n for t, n in counts.items()) / 1000 * layers


def expected_cases(quick):
    """Cases a complete benchmark measures: every variant of every shape at every size (27 per size)."""
    return sum(len(variants_for(s)) for s in specs()) * (1 if quick else len(TOKENS))


def x_reusers():
    """Attention layers that reuse another layer's quantized input (gpt.py: every attention layer after layer 7 reads
    norm(cache[7]), quantized once by the first of them): all of them but the first, (10,) on #466."""
    c = gpt_constants()
    late = [i for i in range(c["NUM_LAYERS"]) if i not in c["NO_ATTN_LAYERS"] and i > 7]
    return tuple(late[1:])


def variants_for(spec):
    from track_1_short.portable.shared_qk import CONFIGS
    out = [("orig", None)]
    for config in CONFIGS:
        out += [(config, r) for r in RANKS]
        if spec.paired:
            out += [(config + "+packed", r) for r in RANKS]
    return out


def kind_of(name: str) -> str:
    n = name.lower()
    if any(s in n for s in ("gemm", "cutlass", "nvjet", "xmma", "sm90_", "sm100_", "sm120_", "cublas", "matmul")):
        return "gemm"
    if "qk_norm_rope_forward" in n:
        return "rope_fwd"
    if "backward" in n and ("split" in n or "pack_fp8" in n):
        return "norm_rope_bwd"
    if "quant_into" in n:
        return "quantize"
    if "glue_fp8_t" in n or "transpose" in n:
        return "transpose"
    if n.startswith("triton_"):
        return "fused_elementwise"
    if "memcpy" in n or "memset" in n or "copy" in n:
        return "copy"
    return "elementwise/other"


def gemm_is_fp8(variant, step):
    """Whether a step's GEMM runs in fp8 (orig and fp8: all; hybrid: all but the Z->QK ones; bf16: none)."""
    config = variant.partition("+")[0]
    if config == "bf16":
        return False
    return not (config == "hybrid" and step in ("gemm2", "gemm_dz", "gemm_dw2"))


def spread(values):
    values = sorted(values)
    q = statistics.quantiles(values, n=4) if len(values) >= 4 else [values[0], statistics.median(values), values[-1]]
    return {"median": statistics.median(values), "min": values[0], "max": values[-1], "q1": q[0], "q3": q[-1],
            "cv": statistics.pstdev(values) / statistics.mean(values) if len(values) > 1 else 0.0, "n": len(values)}


# ---------------------------------------------------------------------------------------------------------------
# GPU

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--quick", action="store_true", help="one size, two rounds, few repeats (the smoke)")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--replays", type=int, default=40)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    os.environ.setdefault("PORTABLE", "1")
    names = check_specs()
    counts, steps_per_run = schedule()
    tokens = (TOKENS[0],) if args.quick else TOKENS
    rounds, replays, iters = (2, 8, 5) if args.quick else (args.rounds, args.replays, args.iters)

    import torch
    import torch._dynamo
    from torch.profiler import ProfilerActivity, profile

    from track_1_short.model.attention import Yarn
    from track_1_short.perf.kernels.fp8_attention_quant import AMAX_PARTS, quantize_dual_layout_packed_batched
    from track_1_short.perf.kernels.qkv_rope import compute_ssmax_log_n
    from track_1_short.portable import shared_qk as sq

    for attr, value in (("recompile_limit", 4096), ("cache_size_limit", 4096), ("accumulated_recompile_limit", 65536),
                        ("accumulated_cache_size_limit", 65536)):
        if hasattr(torch._dynamo.config, attr):
            setattr(torch._dynamo.config, attr, value)
    dev = torch.device("cuda")
    assert torch.cuda.get_device_capability(dev) >= (8, 9), "fp8 GEMMs need sm_89+ (the 5090 is sm_120)"
    K = sq.RealKernels()
    rng = random.Random(args.seed)

    def capture(fn):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        return graph

    def time_graph(graph, n):
        graph.replay()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            graph.replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) / n

    def time_launch(fn, n):
        fn()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        t1 = time.perf_counter()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) / n, 1000 * (t1 - t0) / n

    def kernel_profile(fn, n):
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
        by_kind, count, total = {}, 0, 0.0
        for e in prof.events():
            if getattr(e, "device_type", None) != torch.autograd.DeviceType.CUDA:
                continue
            us = e.time_range.elapsed_us()
            kind = kind_of(e.name)
            slot = by_kind.setdefault(kind, {"count": 0, "us": 0.0})
            slot["count"] += 1
            slot["us"] += us
            count += 1
            total += us
        for slot in by_kind.values():
            slot["count"] /= n
            slot["us"] /= n
        return {"kernels_per_iter": count / n, "kernel_ms_per_iter": total / n / 1000, "by_kind": by_kind}

    # ---- this GPU's ceilings (for the bound classification) ----
    def peaks():
        n = 1 << 27
        a = torch.empty(n, dtype=torch.bfloat16, device=dev)
        b = torch.empty_like(a)
        copy_ms = time_graph(capture(lambda: b.copy_(a)), 20)
        m = 8192
        xa = (torch.randn(m, m, device=dev) * 0.5).to(torch.float8_e4m3fn)
        xb = (torch.randn(m, m, device=dev) * 0.5).to(torch.float8_e4m3fn)
        one = torch.ones((), device=dev)
        f8_ms = time_graph(capture(lambda: torch._scaled_mm(xa, xb.T, scale_a=one, scale_b=one, out_dtype=torch.bfloat16,
                                                              use_fast_accum=True)), 10)
        ya, yb = torch.randn(m, m, device=dev, dtype=torch.bfloat16), torch.randn(m, m, device=dev, dtype=torch.bfloat16)
        bf_ms = time_graph(capture(lambda: ya @ yb), 10)
        tiny = torch.zeros(1, device=dev)

        def twenty():
            for _ in range(20):
                tiny.add_(1)
        launch_us = 1000 * time_graph(capture(twenty), 20) / 20
        out = {"copy_gbps": 2 * n * 2 / copy_ms / 1e6, "fp8_tflops": 2 * m ** 3 / f8_ms / 1e9,
               "bf16_tflops": 2 * m ** 3 / bf_ms / 1e9, "graph_kernel_floor_us": launch_us}
        del a, b, xa, xb, ya, yb
        torch.cuda.empty_cache()
        return out

    ceilings = peaks()
    print(f"SHARED_QK_BENCH gpu={torch.cuda.get_device_name(dev)} torch={torch.__version__} peaks "
          + " ".join(f"{k}={v:.1f}" for k, v in ceilings.items()), flush=True)
    print(f"SHARED_QK_BENCH microbatches per run {dict(sorted(counts.items()))}, optimizer steps {steps_per_run}, "
          f"shapes {names}, sizes {list(tokens)}, rounds {rounds}", flush=True)

    # ---- inputs at the real shapes ----
    max_t = max(TOKENS)
    yarns = {s.name: Yarn(s.qk_dim, max_t, paired=s.paired, attn_scale=ATTN_SCALE[s.name], device=dev) for s in specs()}
    gen = torch.Generator().manual_seed(args.seed)

    def log_n_for(spec, T):
        lengths, total = [], 0
        while total < T:
            n = int(torch.randint(64, 2048, (1,), generator=gen))
            lengths.append(min(n, T - total))
            total += lengths[-1]
        cu = torch.full((len(lengths) + 64,), T, dtype=torch.int32)
        cu[0] = 0
        cu[1:len(lengths) + 1] = torch.tensor(lengths).cumsum(0).to(torch.int32)
        short, paired, long = compute_ssmax_log_n(cu.to(dev), T, torch.full((3,), 1e9, device=dev))
        return paired if spec.paired else (long if spec.key_offset else short)

    def case_inputs(variant, spec, T, rank):
        yarn = yarns[spec.name]
        inp = sq.make_inputs(variant, spec, T, rank, device=dev, seed=args.seed,
                             factors=(yarn.factor1[:T], yarn.factor2[:T]))
        inp.log_n = log_n_for(spec, T)
        return inp

    results, refresh = [], []
    for spec in specs():
        for T in tokens:
            cases = []
            for variant, rank in variants_for(spec):
                inp = case_inputs(variant, spec, T, rank)
                steps = sq.steps_for(variant, inp, K)
                fn = (lambda s=steps: sq.run_steps(s))
                case = {"spec": spec.name, "layers": list(spec.layers), "tokens": T, "variant": variant, "rank": rank,
                        "macs_per_token": sq.projection_macs(variant, spec, rank), "graph": [], "eager": [], "host": [],
                        "compiled": [], "_fn": fn, "_steps": steps, "_inp": inp}
                case["_graph"] = capture(fn)
                if not args.no_compile:
                    try:
                        def body(s=steps, v=variant, sp=spec):
                            # Every output and gradient is returned: an unused custom-op result would be removed.
                            st = sq.run_steps(s)
                            return (*sq.outputs(st, sp), st["dx"], *sq.weight_grads(v, st).values())
                        cfn = torch.compile(body, dynamic=False, fullgraph=True)
                        cfn()
                        cfn()
                        case["_cfn"] = cfn
                    except Exception as error:  # noqa: BLE001
                        case["compile_error"] = repr(error)[:500]
                        print(f"SHARED_QK_BENCH compile failed {spec.name} T={T} {variant} r={rank}: {error!r}"[:400],
                              flush=True)
                cases.append(case)
            for _ in range(rounds):
                order = list(range(len(cases)))
                rng.shuffle(order)
                for i in order:
                    c = cases[i]
                    c["graph"].append(time_graph(c["_graph"], replays))
                    e, h = time_launch(c["_fn"], iters)
                    c["eager"].append(e)
                    c["host"].append(h)
                    if "_cfn" in c:
                        c["compiled"].append(time_launch(c["_cfn"], iters)[0])
            for c in cases:
                # per-step GPU time, each step captured alone, over a state one full pass filled
                st = sq.run_steps(c["_steps"])
                model = sq.step_model(c["variant"], spec, T, c["rank"])
                comps = {}
                graphs = []
                for name, step in c["_steps"]:
                    g = capture(lambda step=step: step(st))
                    graphs.append(g)
                    ms = statistics.median(time_graph(g, replays) for _ in range(3))
                    nbytes, flops = model[name]
                    gbps = nbytes / ms / 1e6
                    peak_tf = ceilings["fp8_tflops" if gemm_is_fp8(c["variant"], name) else "bf16_tflops"]
                    tflops = flops / ms / 1e9
                    bw_frac, tf_frac = gbps / ceilings["copy_gbps"], (tflops / peak_tf if flops else 0.0)
                    bound = ("memory" if bw_frac >= tf_frac else "compute") if max(bw_frac, tf_frac) >= 0.5 else "overhead"
                    comps[name] = {"ms": ms, "bytes": nbytes, "flops": flops, "gbps": gbps, "tflops": tflops,
                                   "bw_frac": bw_frac, "flop_frac": tf_frac, "bound": bound}
                del graphs, st
                c["components"] = comps
                c["profile"] = {"eager": kernel_profile(c["_fn"], 5)}
                if "_cfn" in c:
                    c["profile"]["compiled"] = kernel_profile(c["_cfn"], 5)
                for key in ("graph", "eager", "host", "compiled"):
                    c[key] = spread(c[key]) if c[key] else None
                for key in ("_fn", "_steps", "_inp", "_graph", "_cfn"):
                    c.pop(key, None)
                results.append(c)
                g, e = c["graph"]["median"], c["eager"]["median"]
                comp = "" if c["compiled"] is None else f" compiled {c['compiled']['median']:.3f}"
                print(f"SHARED_QK_BENCH {spec.name} T={T} {c['variant']:<12} r={c['rank']} graph {g:.3f} ms "
                      f"(cv {c['graph']['cv']:.3f}) eager {e:.3f}{comp} host {c['host']['median']:.3f} "
                      f"kernels {c['profile']['eager']['kernels_per_iter']:.0f}", flush=True)
            del cases
            torch._dynamo.reset()
            torch.cuda.empty_cache()
        # ---- per optimizer step: the weight caches, for all layers of the shape at once (as the model batches) ----
        L = len(spec.layers)
        w = {"qk": torch.randn(L, spec.qk_rows, spec.dim, device=dev, dtype=torch.bfloat16),
             "v": torch.randn(L, spec.v_rows, spec.dim, device=dev, dtype=torch.bfloat16)}

        def cache_fn(first, second):
            rows = first.shape[1] + second.shape[1]
            row = torch.empty(L, rows, first.shape[2], dtype=torch.float8_e4m3fn, device=dev)
            tr = torch.empty(L, first.shape[2], rows, dtype=torch.float8_e4m3fn, device=dev)
            scales, partial = torch.ones(L, device=dev), torch.zeros(L, AMAX_PARTS, device=dev)
            return lambda: quantize_dual_layout_packed_batched(first, second, scales, partial, row, tr)

        plans = {("orig", None): [cache_fn(w["qk"], w["v"])]}
        for r in RANKS:
            p = torch.randn(L, r, spec.dim, device=dev, dtype=torch.bfloat16)
            a = torch.randn(L, spec.qk_rows // 2, r, device=dev, dtype=torch.bfloat16)
            b = torch.randn(L, spec.qk_rows // 2, r, device=dev, dtype=torch.bfloat16)
            w1 = torch.cat((w["v"], p), dim=1)
            s = torch.ones((), device=dev)
            plans[("fp8", r)] = [cache_fn(w["v"], p), cache_fn(a, b)]
            plans[("hybrid", r)] = [cache_fn(w["v"], p)]
            plans[("bf16", r)] = [lambda w1=w1, s=s: (w1.float() * s).to(torch.bfloat16)]
        for (variant, r), fns in plans.items():
            ms = statistics.median(time_graph(capture(lambda fns=fns: [f() for f in fns]), replays) for _ in range(3))
            refresh.append({"spec": spec.name, "variant": variant, "rank": r, "layers": L, "ms_per_step": ms,
                            "s_per_run": ms * steps_per_run / 1000})
        del w, plans
        torch.cuda.empty_cache()

    failures = [f"compile {c['spec']} T={c['tokens']} {c['variant']} r={c['rank']}: {c['compile_error']}"
                for c in results if "compile_error" in c]
    if len(results) != expected_cases(args.quick):
        failures.append(f"{len(results)} cases measured, expected {expected_cases(args.quick)}")
    failures += [f"incomplete rounds {c['spec']} T={c['tokens']} {c['variant']} r={c['rank']}" for c in results
                 if c["graph"] is None or c["graph"]["n"] != rounds
                 or (not args.no_compile and (c["compiled"] is None or c["compiled"]["n"] != rounds))]
    out = {"gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__, "quick": args.quick, "failures": failures,
           "x_reusers": list(x_reusers()), "peaks": ceilings,
           "microbatches": {str(k): v for k, v in counts.items()}, "steps_per_run": steps_per_run,
           "rounds": rounds, "replays": replays, "iters": iters, "cases": results, "cache_refresh": refresh}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for f in failures:
        print(f"SHARED_QK_BENCH failure: {f}"[:600], flush=True)
    if failures:
        print(f"SHARED_QK_BENCH status=fail failures={len(failures)} out={args.out}", flush=True)
        sys.exit(1)
    print(f"SHARED_QK_BENCH done cases={len(results)} out={args.out}", flush=True)


if __name__ == "__main__":
    main()
