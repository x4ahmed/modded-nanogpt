"""Microbenchmark: the column-dependent lm_head work of one stratified-window microbatch (steps 845-969), per config.

A tool only (no training code changes). Run inside a one-RTX-5090 allocation from the checkout root:
    python -u tools/bench_stratified_ce.py [--iters 30]

One 16384-row microbatch at the window's settings (stage 2: next-token CE only, prefix weight 0, the 1-in-4 sampled
lm_head dW on, <copy> a candidate), timed piece by piece with CUDA events (warmup, then the median of --iters), through
the trainer's own kernels and calls:
    gather    candidate rows from the fp8 lm_head cache, their transpose, vocab_pos (PortableSampledSoftmax.prepare)
    upload    the set's host-to-device copies (pageable, as the port does; host wall time)
    fwd_gemm  the logit GEMM (_ce_logit_gemm)
    ce        the fused CPLM CE kernel, forward + logit gradient
    dx_gemm   dX = grad @ W (sampled_head.ce_backward's)
    dw        the sampled dW (nanogpt::sampled_head_wg) + sampled_densify into [D, V]
    host      the host set build per microbatch (CandidateBuilder, or the 8 virtual ranks' stratified builds) / 24;
              the stratified build both with the full class sort and with RTX_STRATIFIED_FAST_ORDER's top-WIDTH prefix
Configs:
    A  P=24576, #414's LUT CPLM kernel (pr-baseline on these steps)
    E  P=24576, #414's plain CPLM kernel (the LUT kernel's own speedup)
    B  P=8192 stratified, plain CPLM kernel + column weights (pr-vocab-prune now)
    C  P=8192, LUT CPLM kernel without weights (option 1's ceiling: the fastest kernel at this width)
    G  P=13184 stratified (RTX_STRATIFIED_EXACT_IDS=11136: 11136 exact + 2048 tail), the weighted plain kernel
       compiled at that width (its last load partial), host build with the full sort (fast-order host printed too)
    D  option 1 ESTIMATE: 6144 exact columns on the LUT kernel + 2048 tail columns on the weighted plain kernel, as two
       launches on two logit blocks (two logit GEMMs, two dX GEMMs + an add), dw as B. A LOWER BOUND: a correct
       option 1 also has to merge the two halves' normalizers (each kernel normalizes over its own columns), which no
       existing kernel does; that merge pass is not timed.
Ends with the A - B check against the measured pair (-37.7 ms/step in steps 850-949 = -1.57 ms per microbatch) and the
option-1 estimate against B.
"""
import argparse
import glob
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS, DIM, VOCAB, PER_STEP, WINDOW_STEPS = 16384, 768, 50304, 24, 125
MEASURED_MS_PER_STEP = 37.7  # pr414-stratified seed 999, steps 850-949, baseline minus candidate


def cuda_ms(fn, iters, warmup=5):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def host_ms(fn, iters, warmup=2):
    import torch
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t0))
    return statistics.median(times)


def format_table(results, configs):
    """results[config][piece] = ms per microbatch -> the table's lines (CPU-testable)."""
    pieces = ["gather", "upload", "fwd_gemm", "ce", "dx_gemm", "dw", "host"]
    lines = [f"{'config':<44}" + "".join(f"{p:>9}" for p in pieces) + f"{'GPU sum':>9}{'+host':>9}{'x24/step':>10}"]
    for key, label in configs:
        r = results[key]
        gpu = sum(r[p] for p in pieces if p not in ("upload", "host"))
        total = gpu + r["upload"] + r["host"]
        lines.append(f"{key + ' ' + label:<44}" + "".join(f"{r[p]:9.3f}" for p in pieces)
                     + f"{gpu:9.3f}{total:9.3f}{total * PER_STEP:10.1f}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()
    os.environ.setdefault("PORTABLE", "1")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch

    from track_1_short.config import COPY_TOKEN_ID, Hyperparameters
    from track_1_short.perf.kernels import cplm, sampled_head
    from track_1_short.perf.kernels.cplm import cplm_source
    from track_1_short.perf.kernels.cross_entropy import (
        CE_KERNEL_BLOCK_SIZE, CE_KERNEL_SOURCE, CE_LUT_ROWS, CE_LUT_SMEM, CUDA_INCLUDE_DIRS, SOFTCAP_A, SOFTCAP_B,
        SOFTCAP_C, _ce_logit_gemm,
    )
    from track_1_short.perf.kernels.sampled_cross_entropy import sampled_densify
    from track_1_short.perf.kernels.transpose import transpose_copy
    from track_1_short.portable import stratified_ce
    from track_1_short.portable.stratified_softmax import PortableStratified, weighted_kernel_source
    from track_1_short.sampled_softmax import CandidateBuilder

    dev = torch.device("cuda")
    print(f"BENCH device={torch.cuda.get_device_name(0)} torch={torch.__version__} iters={args.iters}", flush=True)
    g = torch.Generator(device=dev)
    g.manual_seed(0)

    # ---- the kernels (nvrtc, as the trainer compiles them)
    cplm.cplm_init([24576])
    stratified_ce.init()                                     # weighted plain kernel at 8192
    lut_8192, lut_6144 = cplm._compile_lut(8192), cplm._compile_lut(6144)
    def weighted_kernel(width):
        """stratified_ce.init's kernel (plain CPLM + column weights) at another width."""
        decls = f"\nconstexpr int VOCAB_SIZE = {width};\nconstexpr int BLOCK_SIZE = {CE_KERNEL_BLOCK_SIZE};\n"
        kernel = torch.cuda._compile_kernel(decls + cplm_source(weighted_kernel_source(CE_KERNEL_SOURCE)),
                                            "cplm_ce_fwd_bwd_kernel", compute_capability="90",
                                            cuda_include_dirs=CUDA_INCLUDE_DIRS,
                                            nvcc_options=["-lineinfo", "--use_fast_math"])
        kernel.set_shared_memory_config(width * 2)
        return kernel
    weighted_2048, weighted_13184 = weighted_kernel(2048), weighted_kernel(13184)
    sampled_head.init(dev, 0)

    # ---- targets: the first training shard's tokens (24 microbatches of one step), else a long-tailed draw
    files = [Path(f) for f in sorted(glob.glob(Hyperparameters().train_files))]
    if files:
        from track_1_short.data import _read_shard
        tokens = _read_shard(files[0]).wait().numpy()[: PER_STEP * ROWS + 1].astype(np.int64)
        source = f"tokens of {files[0].name}"
    else:
        rng = np.random.default_rng(0)
        tokens = np.minimum(rng.zipf(1.3, size=PER_STEP * ROWS + 1) - 1, 50256).astype(np.int64)
        source = "zipf(1.3) draw (no training shard found)"
    step_targets = [tokens[1 + m * ROWS:1 + (m + 1) * ROWS] for m in range(PER_STEP)]
    print(f"BENCH targets: {source}; distinct per microbatch ~{int(np.mean([np.unique(t).size for t in step_targets]))}",
          flush=True)

    # ---- the model side, at the trainer's shapes (values only need to be realistic in range)
    lm_head_f8_col = (torch.randn(VOCAB, DIM, device=dev, generator=g) * 4).to(torch.float8_e4m3fn).T  # (D, V) col-major
    x = torch.randn(ROWS, DIM, device=dev, generator=g).bfloat16()
    x_s, w_s, grad_s = 100 / 448, 2 / 448, (0.75 / 8) / 448
    x_f8 = x.div(x_s).to(torch.float8_e4m3fn)
    mtp, pw = torch.tensor([1.0], device=dev), torch.zeros(1, device=dev)   # stage 2: next-token only, prefix weight 0
    p_copy = torch.rand(ROWS, device=dev, generator=g) * 0.5
    a_sink = torch.rand(ROWS, device=dev, generator=g)
    x_scale = torch.tensor(x_s, device=dev)
    grad_scale, w_scale = torch.tensor(grad_s, device=dev), torch.tensor(w_s, device=dev)

    # ---- host sets: the record's builder (A, E) and the 8 virtual ranks' stratified build (B, C, D)
    builder = CandidateBuilder(VOCAB, 24576, ROWS)
    builder.reset(rank=0, world_size=1)
    record_counts = [24576] * 2
    stratified = PortableStratified(record_counts, [ROWS * 3, ROWS * 3], VOCAB, ROWS, fast_order=False)
    stratified_fast = PortableStratified(record_counts, [ROWS * 3, ROWS * 3], VOCAB, ROWS, fast_order=True)
    wide = PortableStratified(record_counts, [ROWS * 3, ROWS * 3], VOCAB, ROWS, fast_order=False, exact_ids=11136)
    wide_fast = PortableStratified(record_counts, [ROWS * 3, ROWS * 3], VOCAB, ROWS, fast_order=True, exact_ids=11136)
    for mapped in (stratified, stratified_fast, wide, wide_fast):
        for rank_builder in mapped.builders:
            rank_builder.observe(np.concatenate(step_targets))  # a warm ranking, as mid-run
    sets = {}

    def build_record():
        for t in step_targets:
            builder.build(24576, t, None)

    def build_stratified(mapped=stratified, key="stratified"):
        mapped.start_step(0, step_targets, None, sampled=True)
        sets[key] = [tuple(np.copy(a) if a is not None else None for a in mapped.next_set(0, t)) for t in step_targets]
    rounds = max(3, args.iters // 6)
    host = {"record": host_ms(build_record, rounds) / PER_STEP,
            "stratified": host_ms(build_stratified, rounds) / PER_STEP,
            "fast": host_ms(lambda: build_stratified(stratified_fast, "fast"), rounds) / PER_STEP,
            "wide": host_ms(lambda: build_stratified(wide, "wide"), rounds) / PER_STEP,
            "wide_fast": host_ms(lambda: build_stratified(wide_fast, "wide_fast"), rounds) / PER_STEP}
    # Both builders saw the same targets the same number of times: their last step's sets must be byte-identical.
    same = all(np.array_equal(a, b) for x, y in zip(sets["stratified"], sets["fast"]) for a, b in zip(x, y)
               if a is not None)
    print(f"BENCH host set build per microbatch: record {host['record']:.3f} ms, stratified full sort "
          f"{host['stratified']:.3f} ms, stratified fast order {host['fast']:.3f} ms "
          f"({host['fast'] / host['stratified']:.2f}x); fast-order sets identical: {same}", flush=True)
    print(f"BENCH host set build per microbatch at P=13184 (EXACT_IDS=11136): full sort {host['wide']:.3f} ms, "
          f"fast order {host['wide_fast']:.3f} ms", flush=True)
    record_set = tuple(np.copy(a) for a in builder.build(24576, step_targets[0], None)[:2])
    strat_set = sets["stratified"][0]

    def device_set(cand, tpos, logw=None):
        P = cand.shape[0]
        cand_d = torch.from_numpy(np.ascontiguousarray(cand)).to(dev)
        rows = torch.empty(P, DIM, dtype=torch.float8_e4m3fn, device=dev)
        rows_t = torch.empty(DIM, P, dtype=torch.float8_e4m3fn, device=dev)
        vocab_pos = torch.empty(VOCAB, dtype=torch.int32, device=dev)
        arange = torch.arange(P, dtype=torch.int32, device=dev)

        def gather():
            torch.index_select(lm_head_f8_col.T.view(torch.uint8), 0, cand_d, out=rows.view(torch.uint8))
            transpose_copy(rows.view(torch.uint8), rows_t.view(torch.uint8))
            vocab_pos.fill_(-1)
            vocab_pos.index_copy_(0, cand_d, arange)
        gather()
        tpos_d = torch.from_numpy(np.ascontiguousarray(tpos)).to(dev)
        bufs = dict(cand=torch.empty_like(cand_d), tpos=torch.empty_like(tpos_d))

        def upload():
            bufs["cand"].copy_(torch.from_numpy(cand))
            bufs["tpos"].copy_(torch.from_numpy(tpos))
            if logw is not None:
                bufs.setdefault("logw", torch.empty(P, device=dev)).copy_(torch.from_numpy(logw))
        copy_col = vocab_pos[COPY_TOKEN_ID:COPY_TOKEN_ID + 1].clone()
        assert int(copy_col) >= 0, "<copy> is not in the set"
        return dict(P=P, rows=rows, rows_t=rows_t, vocab_pos=vocab_pos, gather=gather, upload=upload, tpos=tpos_d,
                    copy_col=copy_col, logw=None if logw is None else torch.from_numpy(logw).to(dev))

    def ce_launch(kernel, lut, logits, tpos, width, copy_col, logw=None):
        losses = torch.empty(ROWS, device=dev)
        d_pc, d_as = torch.empty_like(losses), torch.empty_like(losses)
        grad = torch.empty(ROWS, width, dtype=torch.float8_e5m2, device=dev)
        prefix = torch.full((ROWS,), -1, dtype=torch.int64, device=dev)
        weights = () if logw is None else (logw,)
        args_ = (logits, tpos, mtp, prefix, pw, *weights, losses, grad, ROWS, 1, SOFTCAP_A, SOFTCAP_B, SOFTCAP_C,
                 grad_s, p_copy, a_sink, d_pc, d_as, copy_col)
        grid, smem = ((ROWS // CE_LUT_ROWS, CE_LUT_SMEM) if lut else (ROWS, width * 2))
        return lambda: kernel((grid, 1, 1), (CE_KERNEL_BLOCK_SIZE, 1, 1), args_, shared_mem=smem), grad

    def dx_dw(s, grad):
        def dx():
            return torch._scaled_mm(grad, s["rows_t"].T, out_dtype=torch.bfloat16, scale_a=grad_scale, scale_b=w_scale,
                                    use_fast_accum=False)
        dense = torch.empty(DIM, VOCAB, dtype=torch.bfloat16, device=dev)

        def dw():
            wc = torch.ops.nanogpt.sampled_head_wg(grad, x_f8, s["tpos"], torch.full_like(s["tpos"], -1), s["copy_col"],
                                                   x_scale, grad_scale, sampled_head.COUNTER, 1, sampled_head.GROUP)
            sampled_densify(wc.contiguous(), s["vocab_pos"], dense)
        return dx, dw

    results = {}

    def bench(key, s, kernel, lut, logw=None, host_key="record"):
        logits = _ce_logit_gemm(x_f8, s["rows"].T, x_s, w_s)
        ce, grad = ce_launch(kernel, lut, logits, s["tpos"], s["P"], s["copy_col"], logw)
        ce()
        dx, dw = dx_dw(s, grad)
        results[key] = dict(gather=cuda_ms(s["gather"], args.iters), upload=host_ms(s["upload"], args.iters),
                            fwd_gemm=cuda_ms(lambda: _ce_logit_gemm(x_f8, s["rows"].T, x_s, w_s), args.iters),
                            ce=cuda_ms(ce, args.iters), dx_gemm=cuda_ms(dx, args.iters), dw=cuda_ms(dw, args.iters),
                            host=host[host_key])
        print(f"BENCH done {key}", flush=True)

    rec = device_set(*record_set)
    strat = device_set(strat_set[0], strat_set[1], strat_set[3])
    bench("A", rec, cplm.CPLM_LUT_KERNELS[24576], True)
    bench("E", rec, cplm.CPLM_CE_KERNELS[24576], False)
    bench("B", strat, stratified_ce.KERNEL, False, strat["logw"], "stratified")
    bench("C", strat, lut_8192, True, None, "stratified")
    wide_set = sets["wide"][0]
    assert wide_set[0].shape == (13184,) and int((wide_set[3] == 0).sum()) == 11136
    sg = device_set(wide_set[0], wide_set[1], wide_set[3])
    bench("G", sg, weighted_13184, False, sg["logw"], "wide")

    # D: the exact 6144 columns and the 2048 tail columns as two blocks (an estimate, see the docstring)
    logw_np = strat_set[3]
    exact_cols, tail_cols = np.flatnonzero(logw_np == 0), np.flatnonzero(logw_np != 0)
    assert exact_cols.size == 6144 and tail_cols.size == 2048, (exact_cols.size, tail_cols.size)
    halves = []
    for cols, width in ((exact_cols, 6144), (tail_cols, 2048)):
        rows_h = strat["rows"].view(torch.uint8)[torch.from_numpy(cols).to(dev)].view(torch.float8_e4m3fn).contiguous()
        rows_t_h = rows_h.view(torch.uint8).T.contiguous().view(torch.float8_e4m3fn)
        halves.append((rows_h, rows_t_h, width))
    tpos_h = strat["tpos"]  # targets are exact columns; positions within the exact block are not needed for timing
    copy_h = torch.zeros(1, dtype=torch.int32, device=dev)
    logits_e = _ce_logit_gemm(x_f8, halves[0][0].T, x_s, w_s)
    logits_t = _ce_logit_gemm(x_f8, halves[1][0].T, x_s, w_s)
    tpos_e = tpos_h.clamp(max=6143)
    ce_e, grad_e = ce_launch(lut_6144, True, logits_e, tpos_e, 6144, copy_h)
    ce_t, grad_t = ce_launch(weighted_2048, False, logits_t, torch.zeros_like(tpos_h), 2048, copy_h,
                             torch.full((2048,), float(logw_np[tail_cols[0]]), device=dev))
    ce_e(), ce_t()

    def two_gemms():
        _ce_logit_gemm(x_f8, halves[0][0].T, x_s, w_s)
        _ce_logit_gemm(x_f8, halves[1][0].T, x_s, w_s)

    def two_dx():
        a = torch._scaled_mm(grad_e, halves[0][1].T, out_dtype=torch.bfloat16, scale_a=grad_scale, scale_b=w_scale)
        b = torch._scaled_mm(grad_t, halves[1][1].T, out_dtype=torch.bfloat16, scale_a=grad_scale, scale_b=w_scale)
        return a + b
    results["D"] = dict(gather=results["B"]["gather"], upload=results["B"]["upload"],
                        fwd_gemm=cuda_ms(two_gemms, args.iters), ce=cuda_ms(lambda: (ce_e(), ce_t()), args.iters),
                        dx_gemm=cuda_ms(two_dx, args.iters), dw=results["B"]["dw"], host=results["B"]["host"])
    ce_parts = (cuda_ms(ce_e, args.iters), cuda_ms(ce_t, args.iters))

    results["F"] = dict(results["B"], host=host["fast"])
    configs = [("A", "P=24576 LUT CPLM (#414, pr-baseline)"), ("E", "P=24576 plain CPLM"),
               ("B", "P=8192 plain weighted (pr-vocab-prune)"), ("F", "B with RTX_STRATIFIED_FAST_ORDER=1 host"),
               ("C", "P=8192 LUT unweighted (ceiling)"), ("D", "6144 LUT + 2048 weighted (estimate)"),
               ("G", "P=13184 plain weighted (EXACT_IDS=11136)")]
    print("\nBENCH ms per 16384-row microbatch (x24 = per step of the window)", flush=True)
    for line in format_table(results, configs):
        print("BENCH " + line, flush=True)
    total = {k: sum(v.values()) for k, v in results.items()}
    gpu = {k: total[k] - results[k]["upload"] - results[k]["host"] for k in results}
    print(f"BENCH D's CE: LUT 6144 {ce_parts[0]:.3f} ms + weighted 2048 {ce_parts[1]:.3f} ms (no normalizer merge timed)")
    print(f"BENCH LUT speedup at 24576: plain {results['E']['ce']:.3f} ms -> LUT {results['A']['ce']:.3f} ms")
    for name, t in (("GPU only", gpu), ("GPU + upload + host", total)):
        saving = (t["A"] - t["B"]) * PER_STEP
        print(f"BENCH sanity ({name}): A - B = {t['A'] - t['B']:.3f} ms/microbatch = {saving:.1f} ms/step; measured pair "
              f"{MEASURED_MS_PER_STEP:.1f} ms/step ({saving / MEASURED_MS_PER_STEP:.2f}x)")
    for name, key in (("option 1 expected saving vs current candidate", "D"),
                      ("option 1 ceiling (LUT at 8192, no tail kernel)", "C")):
        per_step = (total["B"] - total[key]) * PER_STEP
        print(f"BENCH {name}: {per_step:.1f} ms/step, {per_step * WINDOW_STEPS / 1000:.2f} s over {WINDOW_STEPS} steps")
    per_step = (total["B"] - total["F"]) * PER_STEP
    print(f"BENCH fast order saving vs current candidate (host only, if the host is on the critical path): "
          f"{per_step:.1f} ms/step, {per_step * WINDOW_STEPS / 1000:.2f} s over {WINDOW_STEPS} steps", flush=True)
    for name, t in (("GPU only", gpu), ("GPU + upload + host (full sort)", total)):
        print(f"BENCH A - G ({name}): {t['A'] - t['G']:.3f} ms/microbatch = {(t['A'] - t['G']) * PER_STEP:.1f} ms/step, "
              f"{(t['A'] - t['G']) * PER_STEP * WINDOW_STEPS / 1000:.2f} s over {WINDOW_STEPS} steps", flush=True)
    g_fast = total["G"] - host["wide"] + host["wide_fast"]
    print(f"BENCH A - G (GPU + upload + host, fast order): {(total['A'] - g_fast) * PER_STEP:.1f} ms/step", flush=True)
    a_minus_g = (gpu["A"] - gpu["G"]) * PER_STEP
    ok = 2.6 <= gpu["G"] <= 3.2 and a_minus_g >= 45
    print(f"BENCH G gate: gpu={gpu['G']:.3f} ms/microbatch (2.6-3.2) A-G gpu-only={a_minus_g:.1f} ms/step (>= 45) -> "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
