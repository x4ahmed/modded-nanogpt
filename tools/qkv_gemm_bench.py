"""GPU time of the attention Q/K/V projection at the #466 port's shapes, now and with one stream merged away
(docs/qkv-share-466.md). Run on the RTX 5090:

    python tools/qkv_gemm_bench.py [--tokens 16384,24576] [--iters 50]

Per width group (narrow layers 0/2/5: q,k 64 and v 128 per head; half-v layers 1/8: 64/64; wide layers 3/10:
128/128; 6 heads, dim 768) it times the packed projection's three fp8 GEMMs (forward; input gradient, e5m2 x e4m3;
weight gradient), as the port runs them, at the current width. A merged layer drops the target's columns from the
packed GEMM and adds the rank-r correction's inputs to it (width N - heads*d_t + r), then pays a map per head (bf16
bmm, forward and both gradients), the correction's up-projection (bf16 GEMM, forward and both gradients) and their
sum. This is an upper bound on what a merge can save: the real projection also fuses QK-norm and rotary into its
epilogue (unchanged by a merge), and the extras would need kernels at least as fast as these. The H100 ratios
differ; this is the 5090 port's number.
"""
import argparse
import statistics
import sys

# The port's per-run training tokens (docs/rtx-466.md: 1,463 steps, 401,342,464 tokens); every attention layer
# projects every one of them.
RUN_TOKENS = 401_342_464
HEADS, DIM = 6, 768
GROUPS = {"narrow": ((0, 2, 5), 64, 128), "half_v": ((1, 8), 64, 64), "wide": ((3, 10), 128, 128)}
DIRECTIONS = (("k", "v"), ("v", "k"), ("q", "k"), ("k", "q"), ("q", "v"), ("v", "q"))
BENCH_RANKS = (0, 32, 64, 128)


def widths(qk, v):
    return {"q": qk, "k": qk, "v": v}


def packed_width(qk, v, target=None, rank=0):
    """Columns of the packed projection GEMM: all three streams, or without the target plus the correction inputs."""
    full = HEADS * (2 * qk + v)
    return full if target is None else full - HEADS * widths(qk, v)[target] + rank


def main(argv=None):
    import torch  # GPU only

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", default="16384,24576", help="microbatch token counts (the port's stages use these)")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--bf16", action="store_true", help="bf16 projection GEMMs (checks the tool off the 5090)")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU")
    dev = torch.device("cuda")
    e4, e5 = torch.float8_e4m3fn, torch.float8_e5m2
    one = torch.ones((), device=dev)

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

    def bf16_gemms(t, n):
        """The same three GEMMs in bf16 (fallback where fp8 GEMMs are unavailable; not the port's numbers)."""
        x, w, dy = (torch.randn(*shape, device=dev, dtype=torch.bfloat16) for shape in ((t, DIM), (n, DIM), (t, n)))

        def run():
            x @ w.t()
            dy @ w
            dy.t() @ x
        return timed(run)

    def fp8_gemms(t, n):
        """Forward, input-gradient and weight-gradient fp8 GEMMs of a [t, DIM] x [n, DIM]^T projection, in ms."""
        if not fp8:
            return bf16_gemms(t, n)
        x = (torch.randn(t, DIM, device=dev) * 0.5).to(e4)
        w = (torch.randn(n, DIM, device=dev) * 0.5).to(e4)
        dy = (torch.randn(t, n, device=dev) * 0.5).to(e5)
        w_t, dy_t, x_t = w.float().t().contiguous().to(e4), dy.float().t().contiguous().to(e5), x.float().t().contiguous().to(e4)

        def run():
            torch._scaled_mm(x, w.t(), one, one, out_dtype=torch.bfloat16)        # y = x W^T
            torch._scaled_mm(dy, w_t.t(), one, one, out_dtype=torch.bfloat16)     # dx = dy W
            torch._scaled_mm(dy_t, x_t.t(), one, one, out_dtype=torch.float32)    # dW = dy^T x
        return timed(run)

    def extras(t, ds, dt, rank):
        """Map per head + rank-r up-projection + their sum, forward and both gradients, bf16, in ms."""
        bf = torch.bfloat16
        a = torch.randn(HEADS, t, ds, device=dev, dtype=bf)
        m = torch.randn(HEADS, ds, dt, device=dev, dtype=bf)
        g = torch.randn(HEADS, t, dt, device=dev, dtype=bf)
        p = torch.randn(t, max(rank, 1), device=dev, dtype=bf)
        u = torch.randn(max(rank, 1), HEADS * dt, device=dev, dtype=bf)
        gf = g.transpose(0, 1).reshape(t, HEADS * dt)

        def run():
            y = torch.bmm(a, m)                       # map per head
            torch.bmm(g, m.mT)                        # d source
            torch.bmm(a.mT, g)                        # d map
            if rank:
                z = p @ u                             # correction
                gf @ u.mT                             # d correction input
                p.mT @ gf                             # d up-projection
                (y.transpose(0, 1).reshape(t, HEADS * dt) + z)
        return timed(run)

    fp8 = torch.cuda.get_device_capability(dev) >= (8, 9) and not args.bf16
    print(f"GPU {torch.cuda.get_device_name(dev)}; per-run tokens {RUN_TOKENS:,}; medians of {args.iters} iterations; "
          f"projection GEMMs in {'fp8 (as the port)' if fp8 else 'bf16 (FALLBACK: not the port numbers)'}")
    for t in (int(s) for s in args.tokens.split(",")):
        per_run = RUN_TOKENS / t
        total_now = 0.0
        rows = []
        for group, (layers, qk, v) in GROUPS.items():
            now = fp8_gemms(t, packed_width(qk, v))
            total_now += now * len(layers)
            print(f"tokens {t} {group:>6} layers {layers}: packed {packed_width(qk, v)} cols, {'fp8' if fp8 else 'bf16'} GEMMs fwd+bwd "
                  f"{now:.3f} ms per microbatch per layer")
            for src, tgt in DIRECTIONS:
                ds, dt = widths(qk, v)[src], widths(qk, v)[tgt]
                for rank in BENCH_RANKS:
                    merged = fp8_gemms(t, packed_width(qk, v, tgt, rank)) + extras(t, ds, dt, rank)
                    saved_run = (now - merged) * len(layers) * per_run / 1000
                    rows.append((group, f"{src}>{tgt}", rank, now, merged, saved_run))
        print(f"tokens {t}: all 7 layers' Q/K/V projection GEMMs {total_now:.3f} ms per microbatch = "
              f"{total_now * per_run / 1000:.1f} s per run")
        print(f"{'group':>6} {'pair':>4} {'rank':>4} {'now ms':>7} {'merged ms':>9} {'saved s/run':>11}")
        for group, pair, rank, now, merged, saved in rows:
            print(f"{group:>6} {pair:>4} {rank:>4} {now:7.3f} {merged:9.3f} {saved:+11.2f}")
    print("QKV_GEMM_BENCH done")


if __name__ == "__main__":
    sys.exit(main())
