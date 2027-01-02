"""Investigation 2 of docs/fp8-overhead-466.md: the ORIGINAL dense Q/K/V projection of #466 executed four ways, on the RTX
5090 port, at its real layer shapes and microbatch sizes, plus the isolated GEMM dispatch comparison.

    python tools/fp8_overhead_bench.py --out <dir>/bench.json [--quick]

Implementations (portable/qkv_impl.py): orig (#466 unchanged), direct (torch._scaled_mm), cached (plan-cached cuBLASLt
where selected_lt plans, else torch._scaled_mm), bf16 (dense bf16 forward and backward). Dims, layer groups, rotary
tables (gpt.py's Yarn arguments), fp8 scales and the schedule are read from the repo (MODEL_KW, gpt.py's constants,
run_rtx.sh); weights are at the init scale with exact per-tensor fp8 caches, SSMax slopes ~0.05, log N over packed
documents of 64-2048 tokens; one layer per shape: narrow paired (0, 2, 5), half-V (1, 8), wide with the key offset
(3, 10). One case =
one microbatch's forward and backward of one layer's projection, from the normed attention input (x quantize
included for the fp8 paths, as gpt.py does it) to dX, dW, d sa_lambda and d SSMax slope.

Per case, in interleaved rounds (a new random order of the four implementations per round, one shape and size at a
time): GPU time (CUDA-graph replays of the compiled forward+backward, of the compiled forward alone, and of the eager
forward+backward), torch.compile(fullgraph=True) launched normally and eager (wall time from CUDA events and the
host's issue time per iteration, pipelined), and forward and backward apart (synchronized before and after each).
Once per case: peak memory and memory held for the backward, kernels per iteration and GPU busy/idle from the profiler
(portable/trace_stats.py: device activities only, interval union, idle in [0, 1]), and for orig which selected_lt
path each GEMM takes (portable/lt_audit.py). Per size: the x quantize alone (layer 10 reuses layer 8's). Isolated GEMMs: every QKV GEMM shape through torch._scaled_mm,
the same behind a pass-through custom op, selected_mm and the cached op: host us per call (eager; compiled, marginal
per extra call), GPU us per call (graph), and selected_lt's planning time. A compile failure or an unfinished case
fails the run (exit 1).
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
IMPLS = ("orig", "direct", "cached", "bf16")
GEMM_OPS = ("direct", "passthrough", "selected", "cached", "bf16")


# ---------------------------------------------------------------------------------------------------------------
# Shapes and the schedule, from the repo (CPU)

def model_kw(path=ROOT / "train_gpt_rtx.py"):
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "MODEL_KW" for t in node.targets):
            return {kw.arg: ast.literal_eval(kw.value) for kw in node.value.keywords}
    raise SystemExit("MODEL_KW not found")


def _constant(node):
    """A literal, or arithmetic on literals (e.g. 8.0 / 448.0); ValueError otherwise."""
    ops = {ast.Add: float.__add__, ast.Sub: float.__sub__, ast.Mult: float.__mul__, ast.Div: float.__truediv__}
    if isinstance(node, ast.BinOp) and type(node.op) in ops:
        return ops[type(node.op)](float(_constant(node.left)), float(_constant(node.right)))
    return ast.literal_eval(node)


def gpt_constants(path=ROOT / "track_1_short/model/gpt.py"):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = _constant(node.value)
            except (ValueError, TypeError, SyntaxError):
                pass
    num = out["NUM_LAYERS"]
    out["ATTN_LAYERS"] = tuple(i for i in range(num) if i not in out["NO_ATTN_LAYERS"])
    out["WIDE_QK_LAYERS"] = out["LONG_WINDOW_LAYERS"]
    out["NARROW_QK_LAYERS"] = tuple(i for i in out["ATTN_LAYERS"] if i not in out["WIDE_QK_LAYERS"] + out["HALF_V_LAYERS"])
    return out


def layer_groups():
    """#466's three projection shapes: name, layers, qk_dim, v_dim, paired, key offset (gpt.py ATTN_WIDTH_GROUPS)."""
    kw, c = model_kw(), gpt_constants()
    narrow, head = c["NARROW_HEAD_DIM"], kw["head_dim"]
    paired, wide = set(c["PAIRED_HEAD_LAYERS"]), set(c["LONG_WINDOW_LAYERS"])
    out = []
    for name, layers, qk, v in (("narrow", c["NARROW_QK_LAYERS"], narrow, head),
                                ("half_v", c["HALF_V_LAYERS"], narrow, narrow),
                                ("wide", c["WIDE_QK_LAYERS"], head, head)):
        p = {i in paired for i in layers}
        o = {i in wide for i in layers}
        assert len(p) == 1 and len(o) == 1, f"{name}: layers {layers} mix pairing or key offset"
        out.append({"name": name, "layers": tuple(layers), "qk_dim": qk, "v_dim": v, "paired": p.pop(),
                    "key_offset": o.pop(), "heads": kw["num_heads"], "dim": kw["model_dim"]})
    return out


def x_reusers():
    """Attention layers after layer 7 read the same norm(cache[7]) and its one fp8 copy (gpt.py late_attn_in): all but
    the first of them skip the x quantize; (10,) on #466."""
    late = [i for i in gpt_constants()["ATTN_LAYERS"] if i > 7]
    return tuple(late[1:])


def launcher_env(path=ROOT / "run_rtx.sh"):
    return dict(re.findall(r'^export (\w+)="\$\{\1:-([^}]*)\}"', Path(path).read_text(encoding="utf-8"), flags=re.M))


def schedule():
    """({microbatch tokens: microbatches per run}, optimizer steps per run, stage boundaries) at the launcher's settings."""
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
    return counts, sch.total_steps, [tuple(b) for b in sch.boundaries]


def gemm_specs(group, T):
    """The fp8 GEMMs of one layer's projection at T tokens: (label, m, n, k, fast, how many per microbatch)."""
    H, qk, v, dim = group["heads"], group["qk_dim"], group["v_dim"], group["dim"]
    qkf, vf = 2 * H * qk, H * v
    fwd = [("fwd_qk", T, qkf, dim, True, 1), ("fwd_v", T, vf, dim, True, 1)] if group["paired"] else \
        [("fwd", T, qkf + vf, dim, True, 1)]
    return fwd + [("dW", qkf + vf, dim, T, False, 1), ("dX", T, dim, qkf + vf, False, 1)]


def expected_cases(quick):
    return len(layer_groups()) * (1 if quick else len(TOKENS)) * len(IMPLS)


def spread(values):
    med = statistics.median(values)
    return {"median": med, "min": min(values), "max": max(values), "n": len(values),
            "cv": (statistics.pstdev(values) / med) if med else 0.0}


class InputFactory:
    """One layer's projection inputs at the real shapes (GPU): #466's rotary tables (gpt.py's Yarn arguments), weights
    at the init scale with exact per-tensor fp8 caches (what PackedQKVFP8Cache holds), the trainer's x / grad scales,
    SSMax slopes ~0.05 and log N over packed documents of 64-2048 tokens (compute_ssmax_log_n, no window cap)."""

    def __init__(self, dev):
        import torch
        from track_1_short.model.attention import Yarn
        c, kw = gpt_constants(), model_kw()
        self.dev, self.Yarn = dev, Yarn
        self.yarns = {
            "narrow": Yarn(c["NARROW_HEAD_DIM"], max(TOKENS), paired=True, attn_scale=c["NARROW_ATTN_SCALE"], device=dev),
            "half_v": Yarn(c["NARROW_HEAD_DIM"], max(TOKENS), attn_scale=c["NARROW_ATTN_SCALE"], device=dev),
            "wide": Yarn(kw["head_dim"], max(TOKENS), attn_scale=c["WIDE_ATTN_SCALE"], device=dev)}
        self.x_scale = torch.tensor([c["FP8_ATTN_X_SCALE"]], device=dev)
        self.grad_scale = torch.tensor([c["FP8_ATTN_GRAD_SCALE"]], device=dev)

    def log_n(self, group, T, seed):
        import torch
        from track_1_short.perf.kernels.qkv_rope import compute_ssmax_log_n
        g = torch.Generator().manual_seed(seed)
        lengths, total = [], 0
        while total < T:
            n = int(torch.randint(64, 2048, (1,), generator=g))
            lengths.append(min(n, T - total))
            total += lengths[-1]
        cu = torch.full((len(lengths) + 64,), T, dtype=torch.int32)
        cu[0] = 0
        cu[1:len(lengths) + 1] = torch.tensor(lengths).cumsum(0).to(torch.int32)
        short, paired, long = compute_ssmax_log_n(cu.to(self.dev), T, torch.full((3,), 1e9, device=self.dev))
        return paired if group["paired"] else (long if group["key_offset"] else short)

    def layer(self, group, T, seed):
        from track_1_short.portable import qkv_impl
        yarn = self.yarns[group["name"]]
        inp = qkv_impl.make_inputs(group["heads"], group["qk_dim"], group["v_dim"], group["dim"], T, group["paired"],
                                   group["key_offset"], rotary_dim=self.Yarn.ROTARY_DIM, device=self.dev, seed=seed,
                                   factors=(yarn.factor1[:T], yarn.factor2[:T]), log_n=self.log_n(group, T, seed))
        inp.update(x_scale=self.x_scale, grad_scale=self.grad_scale)
        return inp


# ---------------------------------------------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--replays", type=int, default=40)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    os.environ["PORTABLE"] = "1"
    os.environ.pop("RTX_QKV_IMPL", None)
    counts, steps_per_run, boundaries = schedule()
    tokens = (TOKENS[0],) if args.quick else TOKENS
    rounds, replays, iters = (2, 8, 5) if args.quick else (args.rounds, args.replays, args.iters)

    import torch
    import torch._dynamo

    from track_1_short.perf.kernels import selected_lt
    from track_1_short.portable import qkv_impl, qkv_impl_gpu, trace_stats
    from track_1_short.portable.lt_audit import LtAudit

    for attr, value in (("recompile_limit", 4096), ("cache_size_limit", 4096), ("accumulated_recompile_limit", 65536),
                        ("accumulated_cache_size_limit", 65536)):
        if hasattr(torch._dynamo.config, attr):
            setattr(torch._dynamo.config, attr, value)
    dev = torch.device("cuda")
    assert torch.cuda.get_device_capability(dev) >= (8, 9), "fp8 GEMMs need sm_89+ (the 5090 is sm_120)"
    assert qkv_impl.KERNELS is qkv_impl_gpu
    rng = random.Random(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trace_dir = out_path.parent / "bench_traces"
    trace_dir.mkdir(exist_ok=True)

    inputs = InputFactory(dev)
    layer_inputs = inputs.layer
    x_scale = inputs.x_scale

    # ---- timing primitives ----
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
        torch.cuda.synchronize()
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

    def time_split(fwd, bwd, n):
        """Forward and backward apart, synchronized around each: (host fwd, wall fwd, host bwd, wall bwd) ms medians."""
        out = {"host_fwd": [], "wall_fwd": [], "host_bwd": [], "wall_bwd": []}
        for _ in range(n + 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = fwd()
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            bwd(outs)
            t3 = time.perf_counter()
            torch.cuda.synchronize()
            t4 = time.perf_counter()
            for key, value in (("host_fwd", t1 - t0), ("wall_fwd", t2 - t0), ("host_bwd", t3 - t2), ("wall_bwd", t4 - t2)):
                out[key].append(1000 * value)
        return {k: statistics.median(v[1:]) for k, v in out.items()}

    def peaks():
        n = 1 << 27
        a = torch.empty(n, dtype=torch.bfloat16, device=dev)
        b = torch.empty_like(a)
        copy_ms = time_graph(capture(lambda: b.copy_(a)), 20)
        m = 8192
        xa = (torch.randn(m, m, device=dev) * 0.5).to(torch.float8_e4m3fn)
        xb = (torch.randn(m, m, device=dev) * 0.5).to(torch.float8_e4m3fn)
        one = torch.ones((), device=dev)
        f8_ms = time_graph(capture(lambda: torch._scaled_mm(xa, xb.T, scale_a=one, scale_b=one,
                                                              out_dtype=torch.bfloat16, use_fast_accum=True)), 10)
        ya, yb = torch.randn(m, m, device=dev, dtype=torch.bfloat16), torch.randn(m, m, device=dev, dtype=torch.bfloat16)
        bf_ms = time_graph(capture(lambda: ya @ yb), 10)
        del a, b, xa, xb, ya, yb
        torch.cuda.empty_cache()
        return {"copy_gbps": 2 * n * 2 / copy_ms / 1e6, "fp8_tflops": 2 * m ** 3 / f8_ms / 1e9,
                "bf16_tflops": 2 * m ** 3 / bf_ms / 1e9}

    result = {"device": torch.cuda.get_device_name(dev), "torch": torch.__version__, "quick": args.quick,
              "rounds": rounds, "replays": replays, "iters": iters, "microbatches": counts,
              "steps_per_run": steps_per_run, "boundaries": boundaries, "x_reusers": x_reusers(),
              "groups": layer_groups(), "peaks": peaks(), "cases": [], "x_quant": {}, "gemms": [], "failures": []}
    print(f"FP8OVH_BENCH start device={result['device']} quick={args.quick} cases={expected_cases(args.quick)} "
          f"peaks={result['peaks']}", flush=True)
    compiled_fwd = torch.compile(qkv_impl.forward_fn, fullgraph=True, dynamic=False)
    audit = LtAudit(selected_lt)

    # ---- the projection, four ways ----
    for group in result["groups"]:
        for T in tokens:
            inp = layer_inputs(group, T, seed=args.seed + T)
            cases = {}
            for impl in IMPLS:
                case = {"group": group["name"], "layers": group["layers"], "tokens": T, "impl": impl,
                        "graph": [], "graph_fwd": [], "graph_eager": [], "eager": [], "eager_host": [],
                        "compiled": [], "compiled_host": [], "split_eager": [], "split_compiled": []}
                eager_fwd = lambda impl=impl: qkv_impl.forward_fn(impl, inp)  # noqa: E731
                comp_fwd = lambda impl=impl: compiled_fwd(impl, inp)  # noqa: E731
                leaves = [inp[n] for n in qkv_impl.GRAD_NAMES if inp[n] is not None]
                bwd = lambda outs: torch.autograd.grad(outs, leaves, inp["grads"])  # noqa: E731
                eager_run = lambda f=eager_fwd: bwd(f())  # noqa: E731
                comp_run = lambda f=comp_fwd: bwd(f())  # noqa: E731
                try:
                    comp_run()
                    torch.cuda.synchronize()
                except Exception as error:  # noqa: BLE001  (recorded, fails the run)
                    msg = f"compile {group['name']} T={T} {impl}: {error!r}"[:800]
                    print("FP8OVH_BENCH FAIL " + msg, flush=True)
                    result["failures"].append(msg)
                    continue
                if impl == "orig":
                    audit.install()
                    audit.audit = True
                    audit.reset()
                    eager_run()
                    torch.cuda.synchronize()
                    case["lt_paths_eager"] = audit.report()["run"]
                    audit.reset()
                    g = capture(eager_run)
                    case["lt_paths_graph_capture"] = audit.report()["run"]
                    del g
                    audit.audit = False
                    audit.uninstall()
                case["_fns"] = (eager_fwd, comp_fwd, eager_run, comp_run)
                case["_graphs"] = (capture(comp_run), capture(comp_fwd), capture(eager_run))
                cases[impl] = case
            for r in range(rounds):
                order = list(cases)
                rng.shuffle(order)
                for impl in order:
                    c = cases[impl]
                    eager_fwd, comp_fwd, eager_run, comp_run = c["_fns"]
                    g_total, g_fwd, g_eager = c["_graphs"]
                    c["graph"].append(time_graph(g_total, replays))
                    c["graph_fwd"].append(time_graph(g_fwd, replays))
                    c["graph_eager"].append(time_graph(g_eager, replays))
                    wall, host = time_launch(eager_run, iters)
                    c["eager"].append(wall)
                    c["eager_host"].append(host)
                    wall, host = time_launch(comp_run, iters)
                    c["compiled"].append(wall)
                    c["compiled_host"].append(host)
                    c["split_eager"].append(time_split(eager_fwd, bwd, max(3, iters // 4)))
                    c["split_compiled"].append(time_split(comp_fwd, bwd, max(3, iters // 4)))
            for impl, c in cases.items():
                eager_fwd, comp_fwd, eager_run, comp_run = c["_fns"]
                del c["_graphs"]
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                outs = comp_fwd()
                torch.cuda.synchronize()
                c["held_for_backward_mib"] = (torch.cuda.memory_allocated() - base) / 2 ** 20
                grads = bwd(outs)
                torch.cuda.synchronize()
                c["peak_mib"] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
                del outs, grads
                tag = f"{group['name']}-{T}-{impl}"
                c["profile"] = {"eager": trace_stats.profile_fn(eager_run, 5, trace_dir / f"{tag}-eager.json"),
                                "compiled": trace_stats.profile_fn(comp_run, 5, trace_dir / f"{tag}-compiled.json")}
                for mode in ("eager", "compiled"):
                    (trace_dir / f"{tag}-{mode}.json").unlink()
                    c["profile"][mode]["cpu_ops"] = dict(sorted(c["profile"][mode]["cpu_ops"].items(),
                                                                key=lambda kv: -kv[1]["us"])[:25])
                for key in ("graph", "graph_fwd", "graph_eager", "eager", "eager_host", "compiled", "compiled_host"):
                    c[key] = spread(c[key])
                for key in ("split_eager", "split_compiled"):
                    c[key] = {k: statistics.median(s[k] for s in c[key]) for k in c[key][0]}
                del c["_fns"]
                result["cases"].append(c)
                print(f"FP8OVH_BENCH {group['name']} T={T} {impl:<6} graph {c['graph']['median']:.3f} ms "
                      f"(fwd {c['graph_fwd']['median']:.3f}, cv {c['graph']['cv']:.3f}) compiled "
                      f"{c['compiled']['median']:.3f} (host {c['compiled_host']['median']:.3f}) eager "
                      f"{c['eager']['median']:.3f} (host {c['eager_host']['median']:.3f}) peak {c['peak_mib']:.0f} MiB "
                      f"kernels e/c {c['profile']['eager']['kernels']:.0f}/{c['profile']['compiled']['kernels']:.0f} "
                      f"idle e/c {c['profile']['eager']['idle_frac']:.2f}/{c['profile']['compiled']['idle_frac']:.2f}",
                      flush=True)
            del cases, inp
            torch.cuda.empty_cache()

    # ---- the x quantize alone, per size (layer 10 reuses layer 8's; the weight-cache refresh: step_bench.py) ----
    xq_compiled = torch.compile(lambda x2, s: qkv_impl_gpu.x_quant(x2, s), fullgraph=True, dynamic=False)
    for T in tokens:
        x2 = torch.randn(T, model_kw()["model_dim"], device=dev).to(torch.bfloat16)
        s = x_scale
        graph = capture(lambda: qkv_impl_gpu.x_quant(x2, s))
        rows = {"graph": [], "eager": [], "compiled": []}
        for _ in range(rounds):
            rows["graph"].append(time_graph(graph, replays))
            rows["eager"].append(time_launch(lambda: qkv_impl_gpu.x_quant(x2, s), iters)[0])
            rows["compiled"].append(time_launch(lambda: xq_compiled(x2, s), iters)[0])
        result["x_quant"][T] = {k: statistics.median(v) for k, v in rows.items()}
        del graph

    # ---- isolated GEMMs: dispatch against GEMM cost ----
    for group in result["groups"]:
        for T in tokens:
            inp = layer_inputs(group, T, seed=args.seed + T)
            x_f8, x_f8_t = qkv_impl_gpu.x_quant(inp["x"].detach().view(-1, group["dim"]), inp["x_scale"])
            qkvd = inp["weight_f8"].shape[0]
            g = torch.Generator(device="cpu").manual_seed(T)
            grad = (torch.randn(T, qkvd, generator=g) * 20).clamp(-448, 448).to(torch.float8_e4m3fn).to(dev)
            grad_t = grad.T.contiguous()
            sw = inp["weight_scale"] * inp["qkv_scale"].detach()
            qkf = 2 * group["heads"] * group["qk_dim"]
            operands = {"fwd": (x_f8, inp["weight_f8"].T, inp["x_scale"], sw, True),
                        "fwd_qk": (x_f8, inp["weight_f8"][:qkf].T, inp["x_scale"], sw, True),
                        "fwd_v": (x_f8, inp["weight_f8"][qkf:].T, inp["x_scale"], sw, True),
                        "dW": (grad_t, x_f8_t.T, inp["grad_scale"], inp["x_scale"], False),
                        "dX": (grad, inp["weight_f8_t"].T, inp["grad_scale"], sw, False)}
            for label, m, n, k, fast, per in gemm_specs(group, T):
                a, b, sa, sb, fast = operands[label]
                assert (a.size(0), b.size(1), a.size(1)) == (m, n, k), (label, a.shape, b.shape)
                ops = {"direct": lambda a=a, b=b, sa=sa, sb=sb, f=fast: torch._scaled_mm(
                           a, b, scale_a=sa, scale_b=sb, use_fast_accum=f, out_dtype=torch.bfloat16),
                       "passthrough": lambda a=a, b=b, sa=sa, sb=sb, f=fast: torch.ops.fp8ovh.scaled_mm_passthrough(
                           a, b, sa, sb, f, 14),
                       "selected": lambda a=a, b=b, sa=sa, sb=sb, f=fast: selected_lt.selected_mm(
                           a, b, scale_a=sa, scale_b=sb, use_fast_accum=f, out_dtype=torch.bfloat16),
                       "cached": lambda a=a, b=b, sa=sa, sb=sb, f=fast: torch.ops.fp8ovh.cached_lt(a, b, sa, sb, f, 14)}
                # The same product in bf16 (the operands' values, the same layouts): the hardware comparison.
                a16, b16 = a.to(torch.bfloat16), b.to(torch.bfloat16)
                assert a16.stride() == a.stride() and b16.stride() == b.stride()
                ops["bf16"] = lambda a16=a16, b16=b16: torch.mm(a16, b16)
                assert tuple(ops) == GEMM_OPS
                row = {"group": group["name"], "tokens": T, "label": label, "mnk": [m, n, k], "fast": fast,
                       "per_microbatch": per, "lt_tuned": bool(qkv_impl_gpu.lt_tuned(a, b, fast))}
                ref = ops["direct"]()
                for name, fn in ops.items():
                    if name == "bf16":
                        ref16 = (a.float() @ b.float()) * (sa * sb)
                        row["bf16_rel_vs_fp8"] = float((fn().float() * (sa * sb) - ref16).norm() / ref16.norm())
                        continue
                    same = torch.equal(fn().view(torch.uint8), ref.view(torch.uint8))
                    row[f"{name}_bitwise"] = same
                    if not same:
                        result["failures"].append(f"gemm {group['name']} T={T} {label}: {name} differs from direct")
                audit.install()
                audit.audit = True
                audit.reset()
                for _ in range(5):
                    ops["selected"]()
                torch.cuda.synchronize()
                row["selected_audit"] = audit.report(per=5)
                audit.audit = False
                audit.uninstall()
                compiled = {}
                for name, fn in ops.items():
                    for reps in (1, 8):
                        def body(fn=fn, reps=reps):
                            return tuple(fn() for _ in range(reps))
                        compiled[(name, reps)] = torch.compile(body, fullgraph=True, dynamic=False)
                        compiled[(name, reps)]()
                graphs = {name: capture(lambda fn=fn: [fn() for _ in range(20)]) for name, fn in ops.items()}
                stats = {name: {"host_us": [], "wall_us": [], "gpu_us": [], "compiled_marginal_host_us": []}
                         for name in ops}
                for _ in range(rounds):
                    order = list(ops)
                    rng.shuffle(order)
                    for name in order:
                        wall, host = time_launch(ops[name], 50)
                        stats[name]["wall_us"].append(1000 * wall)
                        stats[name]["host_us"].append(1000 * host)
                        stats[name]["gpu_us"].append(1000 * time_graph(graphs[name], max(2, replays // 4)) / 20)
                        h1 = time_launch(compiled[(name, 1)], iters)[1]
                        h8 = time_launch(compiled[(name, 8)], iters)[1]
                        stats[name]["compiled_marginal_host_us"].append(1000 * (h8 - h1) / 7)
                row["ops"] = {name: {k: statistics.median(v) for k, v in s.items()} for name, s in stats.items()}
                result["gemms"].append(row)
                print(f"FP8OVH_BENCH gemm {group['name']} T={T} {label} {m}x{n}x{k} tuned={row['lt_tuned']} " +
                      " ".join(f"{name}: host {row['ops'][name]['host_us']:.1f} gpu {row['ops'][name]['gpu_us']:.1f}"
                               for name in ops), flush=True)
                del graphs, compiled
            del inp
            torch.cuda.empty_cache()
    result["cached_plans"] = qkv_impl_gpu.plan_report()

    done = len(result["cases"])
    unfinished = [f"{c['group']} T={c['tokens']} {c['impl']}" for c in result["cases"] if c["graph"]["n"] != rounds
                  or c["compiled"]["n"] != rounds]
    if done != expected_cases(args.quick):
        result["failures"].append(f"{done} of {expected_cases(args.quick)} cases measured")
    result["failures"] += [f"unfinished {u}" for u in unfinished]
    out_path.write_text(json.dumps(result, indent=1, default=str))
    for f in result["failures"]:
        print("FP8OVH_BENCH FAIL " + f, flush=True)
    print(f"FP8OVH_BENCH done cases={done} status={'pass' if not result['failures'] else 'fail'} out={out_path}",
          flush=True)
    return 0 if not result["failures"] else 1


if __name__ == "__main__":
    sys.exit(main())
