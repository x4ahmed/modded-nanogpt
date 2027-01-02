"""GPU time of the attention Q/K/V projection GEMMs on the #466 port, now and merged (docs/qkv-share-466.md). Run on
the RTX 5090:

    python tools/qkv_gemm_bench.py [--iters 50]

Shapes come from the repo, not from constants here: the model (MODEL_KW in train_gpt_rtx.py: 4 heads of 128, dim
512), the attention width groups and paired layers (gpt.py), and the run's microbatches (the schedule at
run_rtx.sh's settings: 16,384 / 24,576 / 20,480 tokens, 401,342,464 tokens in all). The GEMMs are the port's own
(selected_mm, the cuBLASLt path PackedFP8QKV uses): forward x e4m3 x W e4m3 with fast accumulation (paired layers run
Q/K and V as two GEMMs), backward the e4m3 gradient against the transposed weight and input, bf16 out.

A merged layer drops the target's columns from the packed GEMMs and adds the correction's r inputs to them; then it
pays the map per head (bf16 bmm, forward and both gradients), the correction's up-projection (bf16 GEMM, forward and
both gradients) and their sum. A shared code (stack kv or qkv at rank r) replaces the stack's columns by r and pays
the up-projection r -> the stack's rows. GEMMs only: the real projection also fuses QK-norm and rotary into its
epilogue (a merge keeps that) and the extras would need kernels at least as fast as these, so the saving is an upper
bound. This is the 5090 port's number; the 8xH100 ratios differ.
"""
import argparse
import ast
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH_RANKS = (0, 32, 64, 128)
PAIRS = (("k", "v"), ("v", "k"), ("q", "k"), ("k", "q"), ("q", "v"), ("v", "q"), ("qk", "v"), ("qv", "k"), ("kv", "q"))
STACKS = (("kv", (128, 256)), ("qkv", (128, 256, 384)))


def model_kw(path=ROOT / "train_gpt_rtx.py"):
    """MODEL_KW = dict(...) from the trainer's source."""
    tree = ast.parse(Path(path).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "MODEL_KW" for t in node.targets):
            return {kw.arg: ast.literal_eval(kw.value) for kw in node.value.keywords}
    raise SystemExit("MODEL_KW not found in train_gpt_rtx.py")


def gpt_constants(path=ROOT / "track_1_short/model/gpt.py"):
    """The module-level literal assignments of gpt.py (NUM_LAYERS, NO_ATTN_LAYERS, ... as written there)."""
    out = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def layer_groups():
    """(name -> (layers, qk width, v width, paired), heads, dim), as gpt.py and MODEL_KW set them."""
    kw, c = model_kw(), gpt_constants()
    attn = tuple(i for i in range(c["NUM_LAYERS"]) if i not in c["NO_ATTN_LAYERS"])
    wide, half_v, paired = c["LONG_WINDOW_LAYERS"], c["HALF_V_LAYERS"], set(c["PAIRED_HEAD_LAYERS"])
    narrow = tuple(i for i in attn if i not in wide + half_v)
    hd, nd = kw["head_dim"], c["NARROW_HEAD_DIM"]
    groups = {"narrow": (narrow, nd, hd), "half_v": (half_v, nd, nd), "wide": (wide, hd, hd)}
    out = {}
    for name, (layers, qk, v) in groups.items():
        kinds = {i in paired for i in layers}
        assert len(kinds) == 1, f"group {name} mixes paired and unpaired layers"
        out[name] = (layers, qk, v, kinds.pop())
    return out, kw["num_heads"], kw["model_dim"]


def launcher_env(path=ROOT / "run_rtx.sh"):
    """run_rtx.sh's defaults (export NAME="${NAME:-value}")."""
    return dict(re.findall(r'^export (\w+)="\$\{\1:-([^}]*)\}"', Path(path).read_text(), flags=re.M))


def run_microbatches():
    """{microbatch tokens: microbatches per run} of the port's schedule at the launcher's settings."""
    for key, value in launcher_env().items():
        os.environ.setdefault(key, value)
    sys.path.insert(0, str(ROOT))
    import torch
    from track_1_short.config import LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, WS_POST_YARN_EXT, Hyperparameters
    from track_1_short.portable.config import VIRTUAL_WORLD, microbatches_per_rank
    from track_1_short.schedule import TrainingSchedule
    args = Hyperparameters()
    schedule = TrainingSchedule(TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations,
                                device=torch.device("cpu"), cooldown_frac=LR_COOLDOWN_FRAC,
                                split_embed_stage=SPLIT_EMBED_STAGE, ws_post_yarn_ext=WS_POST_YARN_EXT)
    counts = {}
    for stage, (lo, hi) in zip(TRAINING_STAGES, schedule.boundaries):
        rank_tokens = stage.batch_size // VIRTUAL_WORLD
        n = microbatches_per_rank(rank_tokens)
        counts[rank_tokens // n] = counts.get(rank_tokens // n, 0) + (hi - lo) * VIRTUAL_WORLD * n
    return counts


def widths(qk, v, streams):
    return sum(v if c == "v" else qk for c in streams)


def gemm_plan(heads, qk, v, paired, drop=None, rank=0):
    """Forward GEMM widths and the backward's packed width: all of Q, K, V, or without the `drop` streams plus the r
    correction (or code) inputs, which ride in the Q/K GEMM of a paired layer."""
    qk_cols, v_cols = 2 * heads * qk, heads * v
    if drop:
        qk_cols -= heads * qk * sum(c in "qk" for c in drop)
        v_cols -= heads * v * ("v" in drop)
        qk_cols += rank
    forward = [w for w in (qk_cols, v_cols) if w] if paired else [qk_cols + v_cols]
    return forward, qk_cols + v_cols


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args(argv)
    groups, heads, dim = layer_groups()
    counts = run_microbatches()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU")
    dev = torch.device("cuda")
    if torch.cuda.get_device_capability(dev) < (8, 9):
        raise SystemExit("fp8 GEMMs need compute capability 8.9 or newer (the RTX 5090 is 12.0)")
    try:
        from track_1_short.perf.kernels.selected_lt import selected_mm
        gemm, path = selected_mm, "selected_mm (the port's cuBLASLt path)"
    except Exception as error:  # noqa: BLE001
        gemm, path = torch._scaled_mm, f"torch._scaled_mm (selected_mm unavailable: {error!r})"
    e4 = torch.float8_e4m3fn
    one = torch.ones((), device=dev)
    bf = torch.bfloat16

    def timed(fn):
        for _ in range(args.warmup):
            fn()
        times = []
        for _ in range(args.iters):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b))
        return statistics.median(times)

    def f8(*shape):
        return (torch.randn(*shape, device=dev) * 0.5).to(e4)

    def projection(t, forward, packed):
        """ms of the packed projection's GEMMs for one microbatch of t tokens."""
        x, x_t = f8(t, dim), f8(dim, t)
        ws = [f8(n, dim) for n in forward]
        w_t, g, g_t = f8(dim, packed), f8(t, packed), f8(packed, t)

        def run():
            for w in ws:
                gemm(x, w.T, scale_a=one, scale_b=one, use_fast_accum=True, out_dtype=bf)
            gemm(g_t, x_t.T, scale_a=one, scale_b=one, use_fast_accum=False, out_dtype=bf)   # dW
            gemm(g, w_t.T, scale_a=one, scale_b=one, use_fast_accum=False, out_dtype=bf)     # dx
        return timed(run)

    def extras(t, ds, dt, rank, with_map=True):
        """ms of the map per head (d_s -> d_t) and the rank-r up-projection (-> heads * d_t), forward and gradients."""
        if not with_map and not rank:
            return 0.0
        a, m, g = (torch.randn(*s, device=dev, dtype=bf) for s in ((heads, t, ds), (heads, ds, dt), (heads, t, dt)))
        r = max(rank, 1)
        p, u = torch.randn(t, r, device=dev, dtype=bf), torch.randn(r, heads * dt, device=dev, dtype=bf)
        gf = torch.randn(t, heads * dt, device=dev, dtype=bf)

        def run():
            y = None
            if with_map:
                y = torch.bmm(a, m)
                torch.bmm(g, m.mT)
                torch.bmm(a.mT, g)
            if rank:
                z = p @ u
                gf @ u.mT
                p.mT @ gf
                if y is not None:
                    y.transpose(0, 1).reshape(t, heads * dt) + z
        return timed(run)

    per_run = lambda ms_by_t: sum(ms_by_t[t] * n for t, n in counts.items()) / 1000  # noqa: E731
    print(f"GPU {torch.cuda.get_device_name(dev)}; GEMMs via {path}; heads {heads}, dim {dim}; microbatches per run "
          f"{dict(sorted(counts.items()))} ({sum(t * n for t, n in counts.items()):,} tokens); medians of {args.iters}")
    total_now = 0.0
    rows = []
    for name, (layers, qk, v, paired) in groups.items():
        fwd, packed = gemm_plan(heads, qk, v, paired)
        now = per_run({t: projection(t, fwd, packed) for t in counts})
        total_now += now * len(layers)
        print(f"{name:>6} layers {layers} (qk {qk}, v {v}{', paired' if paired else ''}): forward GEMMs {fwd}, packed "
              f"{packed}: {now:.2f} s per run per layer")
        for src, tgt in PAIRS:
            for rank in BENCH_RANKS:
                fwd_m, packed_m = gemm_plan(heads, qk, v, paired, tgt, rank)
                merged = per_run({t: projection(t, fwd_m, packed_m)
                                  + extras(t, widths(qk, v, src), widths(qk, v, tgt), rank) for t in counts})
                rows.append((name, len(layers), f"{src}>{tgt}", rank, now, merged))
        for st, ranks in STACKS:
            for rank in ranks:
                fwd_m, packed_m = gemm_plan(heads, qk, v, paired, st, rank)
                code = per_run({t: projection(t, fwd_m, packed_m) + extras(t, 1, widths(qk, v, st), rank, with_map=False)
                                for t in counts})
                rows.append((name, len(layers), f"shared {st}", rank, now, code))
    print(f"all attention layers' Q/K/V projection GEMMs: {total_now:.2f} s per run")
    print(f"{'group':>6} {'variant':>10} {'rank':>4} {'now s':>7} {'merged s':>8} {'saved s/run (all its layers)':>29}")
    for name, n_layers, variant, rank, now, merged in rows:
        print(f"{name:>6} {variant:>10} {rank:>4} {now:7.2f} {merged:8.2f} {(now - merged) * n_layers:+29.2f}")
    print("QKV_GEMM_BENCH done")


if __name__ == "__main__":
    sys.exit(main())
