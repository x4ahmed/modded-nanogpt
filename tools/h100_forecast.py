"""Forecast a Chorus variant's 8xH100 time cost from its 5090 kernel profile (docs/chorus.md, "Speed variants").

Usage: python tools/h100_forecast.py logs/profile-speed-off.json logs/profile-speed-proj.json \
           logs/profile-speed-fp8.json logs/profile-speed-<variant>.json ... [--gain fused-static=-4.5]

Each profile's kernel time per microbatch (16,384 tokens) over the off profile is split into three groups, which the
H100 speeds up by different factors: bf16 GEMMs (about 3.8x), fp8 GEMMs and everything else (memory-bound elementwise
work, reductions, copies: about 2x). The factors are calibrated on what proj and fp8 cost on the 8xH100 node
(2026-12-29, docs/chorus-h100.md):
  bf16 GEMM: proj's 5090 GEMM delta over the H100 bench's proj GEMMs, 0.151 ms per 16k tokens (chorus_bench.py)
  fp8 GEMM:  fp8's 5090 fp8-GEMM delta over the bench's fp8 GEMMs, 0.123 ms per 16k
  other:     least squares, so proj and fp8 land on their in-model costs, 0.358 and 0.326 ms per 16k (stage_time.py)
H100 seconds = per-16k forecast x 2202.5 (the run's tokens per rank, in 16k units) + a fixed part per run (fp8's
0.082 s; proj's 0.265 s for proj-based variants). The two calibration rows are printed with their residuals: a
forecast is only as good as they are. A variant pays on 8xH100 when its gain, at 120 ms per mnat (the step-cut price),
buys more than its cost; the pool-1 fp8 gain was 4.90 mnat. Reads only the files given.
"""
import argparse
import json
import re
from pathlib import Path

H100_UNITS = 2202.5                        # 16k-token units per rank over the 1049 steps (stage_time.py)
H100_BENCH_MS = {"bf16": 0.151, "fp8": 0.123}   # read alone, per 16k tokens, 1 H100 (chorus_bench.py, 48k tokens)
H100_IN_MODEL_MS = {"proj": 0.358, "fp8": 0.326}  # per 16k tokens, in the 8xH100 run (stage_time.py)
H100_FIXED_S = {"proj": 0.265, "fp8": 0.082}      # per-step part x 1049 steps
MS_PER_MNAT = 120.0
POOL1_GAIN_MNAT = 4.90

_GEMM = re.compile(r"gemm|nvjet|cutlass|xmma|cublas|wgmma|tensorop|splitk", re.I)  # triton_tem_* is FlexAttention, not a GEMM
_FP8 = re.compile(r"e4m3|e5m2|fp8|f8f8|_f8_|nvjet_q|qqt|float8", re.I)


def kernel_class(name):
    """bf16 (dense GEMM), fp8 (fp8 GEMM) or other."""
    if not _GEMM.search(name):
        return "other"
    return "fp8" if _FP8.search(name) and not name.startswith("triton_poi") else "bf16"


def groups(report):
    """{bf16, fp8, other}: kernel ms per microbatch."""
    n = report["microbatches"]
    out = dict(bf16=0.0, fp8=0.0, other=0.0)
    for name, k in report["kernels"].items():
        out[kernel_class(name)] += k["us"] / n / 1000
    return out


def delta(off, report):
    a, b = groups(off), groups(report)
    return {k: b[k] - a[k] for k in a}


def calibrate(d_proj, d_fp8):
    """5090 -> H100 speed-up per group (5090 ms / H100 ms)."""
    if d_proj["bf16"] <= 0 or d_fp8["fp8"] <= 0:
        raise SystemExit("calibration needs proj with a bf16 GEMM delta and fp8 with an fp8 GEMM delta over off")
    r = dict(bf16=d_proj["bf16"] / H100_BENCH_MS["bf16"], fp8=d_fp8["fp8"] / H100_BENCH_MS["fp8"])
    rest = []
    for d, mode in ((d_proj, "proj"), (d_fp8, "fp8")):
        rest.append((d["other"], H100_IN_MODEL_MS[mode] - d["bf16"] / r["bf16"] - d["fp8"] / r["fp8"]))
    num, den = sum(x * y for x, y in rest), sum(x * x for x, _ in rest)
    if den <= 0 or num <= 0:
        raise SystemExit(f"cannot fit the other-kernel factor from {rest}")
    r["other"] = den / num
    return r


def forecast(d, r, fixed_s):
    per16k = sum(d[k] / r[k] for k in d)
    return per16k, per16k * H100_UNITS / 1000 + fixed_s


def label(path, report):
    return report.get("chorus") or path.stem


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("off", type=Path)
    parser.add_argument("proj", type=Path)
    parser.add_argument("fp8", type=Path)
    parser.add_argument("variants", type=Path, nargs="*")
    parser.add_argument("--gain", action="append", default=[], metavar="FILE_STEM=MNAT",
                        help="a variant's measured loss change in mnat (negative = better), by its profile file stem")
    args = parser.parse_args(argv)
    gains = {k: float(v) for k, v in (g.split("=", 1) for g in args.gain)}
    reports = {p: json.loads(p.read_text()) for p in [args.off, args.proj, args.fp8, *args.variants]}
    off = reports[args.off]
    for p, rep in reports.items():
        if rep["steps"] != off["steps"]:
            raise SystemExit(f"{p}: window {rep['steps']} differs from off's {off['steps']}")
    d_proj, d_fp8 = delta(off, reports[args.proj]), delta(off, reports[args.fp8])
    r = calibrate(d_proj, d_fp8)
    print(f"H100_FORECAST speed-up 5090/H100: bf16 GEMM {r['bf16']:.2f}x, fp8 GEMM {r['fp8']:.2f}x, other {r['other']:.2f}x")
    print("| Profile | 5090 delta ms/mb: bf16 GEMM / fp8 GEMM / other = total | H100 ms/16k | H100 s | Break-even mnat "
          "| Net at gain |")
    print("| --- | --- | --- | --- | --- | --- |")
    for p in [args.proj, args.fp8, *args.variants]:
        rep = reports[p]
        d = delta(off, rep)
        name = label(p, rep)
        fixed = H100_FIXED_S["proj" if name.startswith("proj") else "fp8"]
        per16k, seconds = forecast(d, r, fixed)
        check = ""
        if p in (args.proj, args.fp8):
            mode = "proj" if p == args.proj else "fp8"
            check = f" (measured {H100_IN_MODEL_MS[mode]:.3f}, residual {per16k - H100_IN_MODEL_MS[mode]:+.3f})"
        gain = gains.get(p.stem, -POOL1_GAIN_MNAT if p == args.fp8 else None)
        net = "" if gain is None else f"{-gain:.2f} mnat buys {-gain * MS_PER_MNAT / 1000:.3f} s: net {-gain * MS_PER_MNAT / 1000 - seconds:+.3f} s"
        print(f"| {name} | {d['bf16']:+.3f} / {d['fp8']:+.3f} / {d['other']:+.3f} = {sum(d.values()):+.3f} | "
              f"{per16k:.3f}{check} | {seconds:.3f} | {seconds * 1000 / MS_PER_MNAT:.2f} | {net} |")


if __name__ == "__main__":
    main()
