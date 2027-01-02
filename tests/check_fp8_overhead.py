"""GPU correctness of RTX_QKV_IMPL (analysis/fp8-overhead-466, docs/fp8-overhead-466.md). Run on the 5090:

    python tests/check_fp8_overhead.py --out logs/.../check.json [--quick]

Every shape (narrow paired, half-V, wide with the key offset) at every microbatch size (16384, 20480, 24576; --quick:
16384), forward and backward from the same inputs:

1. direct and cached give orig's bytes: q, k, v, dX, dWqk, dWv, d sa_lambda and d SSMax slope, eager and compiled
   (torch.compile fullgraph=True; compiled is compared with compiled orig); compiled against eager is reported.
2. the bf16 fused backward kernel is the original's arithmetic: its bf16 gradient, cast to e4m3 by the same Triton
   expression the original uses ((g.to(fp32) / scale).to(e4m3)), is the original kernel's e4m3 bytes in both layouts.
   Its SSMax slope gradient (a reduction whose order the compiler may change) passes bit equality with the original's,
   or else both of analysis/shared-qk-466's bounds: within two fp32 summation orders of the original's and within the
   fp64 accuracy bound (qkv_impl.ssmax_grad_verdict); the ratios to both bounds are reported.
3. accuracy against fp64 (qkv_impl.reference_grads): every value finite; bf16 within 4 bf16 roundings (4 * 2^-8
   relative L2) on q, k, v, dX, dW (the inputs are bf16; each path rounds the scaled weight, the GEMM output, the norm
   output or the gradient, and the weight gradient's scale product once each), and bf16 no less accurate than orig on
   every output and gradient. orig's own errors are reported (the e4m3 baseline).
4. the GEMM spellings on every QKV GEMM shape: torch._scaled_mm behind the pass-through op and the cached op give
   torch._scaled_mm's bytes; every cached plan's choice either matched byte for byte or falls back (reported).

A compile failure or any failed check fails the run (exit 1). Prints FP8OVH_CHECK status=pass|fail.
"""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
os.environ["PORTABLE"] = "1"
os.environ.pop("RTX_QKV_IMPL", None)

BF16_U = 2.0 ** -8
BF16_BOUND = 4 * BF16_U
OUTS = ("q", "k", "v", "dx", "d_qk_weight", "d_v_weight")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    import torch
    import torch._dynamo

    import fp8_overhead_bench as bench
    from track_1_short.portable import qkv_impl, qkv_impl_gpu
    for attr, value in (("recompile_limit", 4096), ("cache_size_limit", 4096), ("accumulated_recompile_limit", 65536),
                        ("accumulated_cache_size_limit", 65536)):
        if hasattr(torch._dynamo.config, attr):
            setattr(torch._dynamo.config, attr, value)
    assert qkv_impl.KERNELS is qkv_impl_gpu
    dev = torch.device("cuda")
    factory = bench.InputFactory(dev)
    tokens = (bench.TOKENS[0],) if args.quick else bench.TOKENS
    compiled_fwd = torch.compile(qkv_impl.forward_fn, fullgraph=True, dynamic=False)
    failures, report = [], {"cases": [], "kernel": [], "gemms": [], "quick": args.quick}

    quant = qkv_impl_gpu.quantize_like_backward

    def flat(outs, grads):
        named = dict(zip(("q", "k", "v"), outs))
        named.update(dx=grads["x"], d_qk_weight=grads["qk_weight"], d_v_weight=grads["v_weight"],
                     d_qkv_scale=grads["qkv_scale"], d_ssmax_s=grads["ssmax_s"])
        return named

    def same(a, b):
        """Bit equality (same dtype, shape and bytes); None only equals None."""
        if a is None or b is None:
            return a is None and b is None
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
            a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))

    def fail(msg):
        print("FP8OVH_CHECK FAIL " + msg, flush=True)
        failures.append(msg)

    for group in bench.layer_groups():
        for T in tokens:
            tag = f"{group['name']} T={T}"
            inp = factory.layer(group, T, seed=T + 7)
            case = {"group": group["name"], "tokens": T}
            runs = {}
            for impl in qkv_impl.IMPLS:
                outs, grads = qkv_impl.run_projection(impl, inp)
                runs[("eager", impl)] = flat(outs, grads)
                try:
                    outs, grads = qkv_impl.run_projection(impl, inp, compiled_fwd)
                    torch.cuda.synchronize()
                except Exception:  # noqa: BLE001  (a compile failure fails the run)
                    fail(f"{tag} compile {impl}: {traceback.format_exc(limit=3)[-600:]}")
                    continue
                runs[("compiled", impl)] = flat(outs, grads)
            # 1. bitwise equivalence of the fp8 spellings
            for mode in ("eager", "compiled"):
                ref = runs.get((mode, "orig"))
                for impl in ("direct", "cached"):
                    got = runs.get((mode, impl))
                    if ref is None or got is None:
                        fail(f"{tag} {mode} {impl}: not run")
                        continue
                    bad = [n for n in ref if not same(ref[n], got[n])]
                    case[f"{mode}_{impl}_bitwise"] = not bad
                    if bad:
                        fail(f"{tag} {mode} {impl} differs from {mode} orig in {bad}")
            case["compiled_vs_eager"] = {
                impl: {n: (qkv_impl.rel(runs[("compiled", impl)][n], runs[("eager", impl)][n])
                           if runs[("eager", impl)][n] is not None else None) for n in runs[("eager", impl)]}
                for impl in qkv_impl.IMPLS if ("compiled", impl) in runs}
            # 3. accuracy against fp64
            errs = {}
            for impl in ("orig", "bf16"):
                named = runs[("eager", impl)]
                grads = {"x": named["dx"], "qk_weight": named["d_qk_weight"], "v_weight": named["d_v_weight"],
                         "qkv_scale": named["d_qkv_scale"], "ssmax_s": named["d_ssmax_s"]}
                errs[impl] = qkv_impl.accuracy(inp, (named["q"], named["k"], named["v"]), grads)
                finite = [n for n, t in named.items() if t is not None and not bool(torch.isfinite(t.float()).all())]
                if finite:
                    fail(f"{tag} {impl}: non-finite {finite}")
            case["errors"] = errs
            for n in OUTS:
                if not errs["bf16"][n] <= BF16_BOUND:
                    fail(f"{tag} bf16 {n} error {errs['bf16'][n]:.3e} > 4 bf16 roundings {BF16_BOUND:.3e}")
            for n, e in errs["bf16"].items():
                if not e <= errs["orig"][n]:
                    fail(f"{tag} bf16 {n} error {e:.3e} above orig's {errs['orig'][n]:.3e}")
            print(f"FP8OVH_CHECK {tag} bitwise eager/compiled direct "
                  f"{case.get('eager_direct_bitwise')}/{case.get('compiled_direct_bitwise')} cached "
                  f"{case.get('eager_cached_bitwise')}/{case.get('compiled_cached_bitwise')} errors orig "
                  + " ".join(f"{n}={e:.2e}" for n, e in errs["orig"].items()) + " | bf16 "
                  + " ".join(f"{n}={e:.2e}" for n, e in errs["bf16"].items()), flush=True)
            report["cases"].append(case)

            # 2. the bf16 fused backward against the original kernel, same inputs
            with torch.no_grad():
                x2 = inp["x"].detach().view(-1, group["dim"])
                qk = (x2 @ inp["qk_weight"].detach().T * inp["qkv_scale"].detach()).to(torch.bfloat16)
                qk = qk.view(T, 2 * group["heads"], group["qk_dim"])
                gq, gk, gv = inp["grads"]
                f1, f2 = inp["factor1"], inp["factor2"]
                args_common = (gq, gk, gv, qk, f1, f2)
                tail = (group["heads"], group["v_dim"], group["paired"], group["key_offset"], inp["rotary_dim"],
                        inp["log_n"], inp["ssmax_s"].detach())
                row, col, dss = qkv_impl_gpu.fused_backward_fp8(*args_common, inp["grad_scale"], *tail)
                g16, dss16 = qkv_impl_gpu.fused_backward_bf16(*args_common, *tail)
                mine = quant(g16, inp["grad_scale"])
                # The SSMax slope gradient is a reduction over T tokens and d: the recompiled kernel may sum in another
                # order (offline SM120 builds of both kernels lay the reduction out differently), so it is judged by
                # the shared-QK study's bounds against #466's kernel and against fp64, not bit for bit.
                if dss is None or dss16 is None:   # no SSMax on this layer: both kernels must agree on that
                    dss_ok, dss_stats, dss_finite = dss is None and dss16 is None, {"ssmax": False}, True
                else:
                    exact, magnitude = qkv_impl.ssmax_grad_reference(qk, gq, f1, f2, group["heads"], inp["rotary_dim"],
                                                                     group["paired"], group["key_offset"],
                                                                     inp["log_n"], inp["ssmax_s"])
                    dss_ok, dss_stats = qkv_impl.ssmax_grad_verdict(dss16, dss, exact, magnitude, T, group["qk_dim"])
                    dss_finite = bool(torch.isfinite(dss16).all())
                k = {"group": group["name"], "tokens": T, "row": same(mine, row),
                     "transposed": same(mine.T.contiguous(), col), "dss": dss_ok, "dss_stats": dss_stats,
                     "dss_finite": dss_finite}
                report["kernel"].append(k)
                if not (k["row"] and k["transposed"]):
                    mism = int((mine.view(torch.uint8) != row.view(torch.uint8)).sum())
                    fail(f"{tag} bf16 fused backward gradient != original kernel's bytes: {k}, {mism} of "
                         f"{row.numel()} bytes differ")
                if not (dss_ok and k["dss_finite"]):
                    fail(f"{tag} bf16 fused backward SSMax gradient outside the order/fp64 bounds: {dss_stats}")

            # 4. GEMM spellings
            x_f8, x_f8_t = qkv_impl_gpu.x_quant(inp["x"].detach().view(-1, group["dim"]), inp["x_scale"])
            sw = inp["weight_scale"] * inp["qkv_scale"].detach()
            qkf = 2 * group["heads"] * group["qk_dim"]
            row_t = row.T.contiguous()
            operands = {"fwd": (x_f8, inp["weight_f8"].T, inp["x_scale"], sw, True),
                        "fwd_qk": (x_f8, inp["weight_f8"][:qkf].T, inp["x_scale"], sw, True),
                        "fwd_v": (x_f8, inp["weight_f8"][qkf:].T, inp["x_scale"], sw, True),
                        "dW": (row_t, x_f8_t.T, inp["grad_scale"], inp["x_scale"], False),
                        "dX": (row, inp["weight_f8_t"].T, inp["grad_scale"], sw, False)}
            for label, m, n, kk, fast, _ in bench.gemm_specs(group, T):
                a, b, sa, sb, fast = operands[label]
                ref = torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, use_fast_accum=fast, out_dtype=torch.bfloat16)
                got = {"passthrough": torch.ops.fp8ovh.scaled_mm_passthrough(a, b, sa, sb, fast, 14),
                       "cached": torch.ops.fp8ovh.cached_lt(a, b, sa, sb, fast, 14),
                       "cached_again": torch.ops.fp8ovh.cached_lt(a, b, sa, sb, fast, 14)}
                g = {"group": group["name"], "tokens": T, "label": label, "mnk": [m, n, kk],
                     "lt_tuned": bool(qkv_impl_gpu.lt_tuned(a, b, fast)),
                     **{name: same(t, ref) for name, t in got.items()}}
                report["gemms"].append(g)
                if not all(g[name] for name in got):
                    fail(f"{tag} gemm {label}: {g}")
            del inp, runs
            torch.cuda.empty_cache()

    report["cached_plans"] = qkv_impl_gpu.plan_report()
    tuned = [g for g in report["gemms"] if g["lt_tuned"]]
    print(f"FP8OVH_CHECK cuBLASLt-tuned QKV GEMMs {len(tuned)} of {len(report['gemms'])}; cached plans "
          + json.dumps(report["cached_plans"]), flush=True)
    worst = {impl: {n: max(c["errors"][impl][n] for c in report["cases"]) for n in report["cases"][0]["errors"][impl]}
             for impl in ("orig", "bf16")} if report["cases"] else {}
    report["errors"] = {"orig": "fp8 baseline: " + ", ".join(f"{n} {e:.1e}" for n, e in worst.get("orig", {}).items()),
                        "direct": "bitwise = orig" if all(c.get("eager_direct_bitwise") and
                                                          c.get("compiled_direct_bitwise") for c in report["cases"])
                        else "NOT bitwise", "cached": "bitwise = orig" if all(
                            c.get("eager_cached_bitwise") and c.get("compiled_cached_bitwise") for c in report["cases"])
                        else "NOT bitwise",
                        "bf16": "vs fp64: " + ", ".join(f"{n} {e:.1e}" for n, e in worst.get("bf16", {}).items()),
                        "noplan": "bitwise = orig (step bench)"}
    report["failures"] = failures
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    status = "pass" if not failures else "fail"
    print(f"FP8OVH_CHECK status={status} cases={len(report['cases'])} failures={len(failures)} out={args.out}",
          flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
