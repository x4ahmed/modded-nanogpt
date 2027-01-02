"""Tables of the shared-QK study (docs/shared-qk-466.md) from the GPU check, the GPU benchmark and the offline quality
analysis:

    python tools/shared_qk_summary.py --bench <dir>/bench.json --check <dir>/check.json \
        [--quality docs/shared-qk-466-quality.json] [--s-per-mnat 4.8]

Seconds per run are the per-microbatch medians times the run's microbatch counts (16,384 / 20,480 / 24,576 tokens),
per layer of the shape. "graph" is GPU time without host launch cost (a CUDA-graphed run, as on 8xH100); "compiled" is
what the compiled port pays with its host launch cost. Loss figures are reconstruction proxies and an extrapolation
from an earlier frozen-model test: no validation loss of a shared-QK model has been measured. --s-per-mnat prices
them: #466 loses ~0.12 mnat per step removed at ~579 ms per step on the port, ~4.8 s per mnat (an estimate).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.shared_qk_bench import per_run_seconds  # noqa: E402

MODES = ("graph", "compiled", "eager")


def load(path):
    return json.loads(Path(path).read_text()) if path and Path(path).exists() else None


def per_run(bench, spec, variant, rank, mode, layer=None):
    """Seconds per run for one layer of the shape, or None if a size or the mode is missing. A layer that reuses
    another's quantized input (bench x_reusers: layer 10 reads layer 8's) does not pay the x quantize: its measured
    x_quant step (graph time of the step alone, also taken off the compiled time) is subtracted."""
    counts = {int(k): v for k, v in bench["microbatches"].items()}
    reuse = layer is not None and layer in bench.get("x_reusers", [])
    ms = {}
    for c in bench["cases"]:
        if c["spec"] == spec and c["variant"] == variant and c["rank"] == rank and c.get(mode):
            x_quant = c["components"]["x_quant"]["ms"] if reuse and "x_quant" in c["components"] else 0.0
            ms[c["tokens"]] = c[mode]["median"] - x_quant
    if set(ms) != set(counts):
        return None
    return per_run_seconds(ms, counts)


def fmt(x, spec=".2f", width=7):
    """x in a column of `width`; spec like '.2f' or '+.2f' (sign flag first)."""
    if x is None:
        return " " * (width - 1) + "-"
    sign, rest = ("+", spec[1:]) if spec.startswith("+") else ("", spec)
    return f"{x:{sign}{width}{rest}}"


def deliverable(bench, quality, price, out):
    out.append("== 1. Per layer and rank: reconstruction (proxies), measured projection time, savings, break-even loss")
    out.append(f"   price {price} s per mnat (estimate); times are the layer's projection forward+backward per run")
    out.append(f"{'layer':>5} {'r':>4} {'config':>13} | {'Q err%':>6} {'K err%':>6} {'cos q':>6} {'cos k':>6} {'est mnat':>8} | "
               f"{'orig g':>7} {'new g':>7} {'save g':>7} {'save%':>6} | {'orig c':>7} {'new c':>7} {'save c':>7} | "
               f"{'even g':>7} {'even c':>7} | flag")
    shapes = {}
    for c in bench["cases"]:
        for layer in c["layers"]:
            shapes[layer] = c["spec"]
    variants = sorted({(c["variant"], c["rank"]) for c in bench["cases"] if c["variant"] != "orig"},
                      key=lambda v: (v[1], v[0]))
    for row in quality["layers"] if quality else []:
        layer, r = row["layer"], row["rank"]
        spec = shapes.get(layer)
        if spec is None:
            continue
        og = per_run(bench, spec, "orig", None, "graph", layer)
        oc = per_run(bench, spec, "orig", None, "compiled", layer)
        est = row["loss_extrapolation_mnat"]
        for variant, rank in variants:
            if rank != r or not any(c["spec"] == spec and c["variant"] == variant for c in bench["cases"]):
                continue
            ng = per_run(bench, spec, variant, rank, "graph", layer)
            nc = per_run(bench, spec, variant, rank, "compiled", layer)
            sg = None if og is None or ng is None else og - ng
            sc = None if oc is None or nc is None else oc - nc
            eg = None if sg is None else sg / price
            ec = None if sc is None else sc / price
            flag = "candidate" if (sg is not None and sc is not None and est is not None and eg > est and ec > est) else "-"
            out.append(f"{layer:>5} {r:>4} {variant:>13} | {100 * row['q_error']:6.3f} {100 * row['k_error']:6.3f} "
                       f"{row['q_cos_mean']:6.4f} {row['k_cos_mean']:6.4f} {fmt(est, '+.3f', 8)} | {fmt(og)} {fmt(ng)} "
                       f"{fmt(sg, '+.2f')} {fmt(None if sg is None else 100 * sg / og, '+.1f', 6)} | {fmt(oc)} {fmt(nc)} "
                       f"{fmt(sc, '+.2f')} | {fmt(eg, '+.3f')} {fmt(ec, '+.3f')} | {flag}")
    out.append("save = orig - new (positive = faster); even = the loss in mnat the saving would pay for at the price; "
               "est mnat = extrapolated loss of the shared code (not measured); flag 'candidate' = faster in both modes "
               "and the saving pays for the estimate in both (a screening rule, not a decision).")


def timing_table(bench, out):
    out.append("")
    out.append("== 2. Per microbatch (ms, medians over interleaved rounds; cv = spread), kernels per iteration")
    out.append(f"{'shape':>6} {'T':>6} {'variant':>13} {'r':>4} | {'graph':>7} {'cv':>5} {'eager':>7} {'compiled':>8} "
               f"{'host':>6} | {'kern e':>6} {'kern c':>6} | {'d graph':>7} {'d comp':>7}")
    base = {(c["spec"], c["tokens"]): c for c in bench["cases"] if c["variant"] == "orig"}
    for c in bench["cases"]:
        o = base[(c["spec"], c["tokens"])]
        comp = c["compiled"]["median"] if c.get("compiled") else None
        ocomp = o["compiled"]["median"] if o.get("compiled") else None
        kc = c["profile"].get("compiled", {}).get("kernels_per_iter")
        out.append(f"{c['spec']:>6} {c['tokens']:>6} {c['variant']:>13} {str(c['rank']):>4} | {c['graph']['median']:7.3f} "
                   f"{c['graph']['cv']:5.3f} {c['eager']['median']:7.3f} {fmt(comp, '.3f', 8)} {c['host']['median']:6.3f} | "
                   f"{c['profile']['eager']['kernels_per_iter']:6.0f} {fmt(kc, '.0f', 6)} | "
                   f"{c['graph']['median'] - o['graph']['median']:+7.3f} "
                   f"{fmt(None if comp is None or ocomp is None else comp - ocomp, '+.3f')}")


def breakdown_table(bench, out, tokens=16384):
    out.append("")
    out.append(f"== 3. Steps at T={tokens}: GPU ms (graph of the step alone), achieved GB/s and TFLOP/s, bound; and the "
               "ideal-fusion bound")
    peaks = bench["peaks"]
    out.append(f"   this GPU: copy {peaks['copy_gbps']:.0f} GB/s, fp8 GEMM {peaks['fp8_tflops']:.0f} TFLOP/s, bf16 GEMM "
               f"{peaks['bf16_tflops']:.0f} TFLOP/s, kernel floor in a graph {peaks['graph_kernel_floor_us']:.1f} us")
    from tools.shared_qk_bench import gemm_is_fp8
    for c in bench["cases"]:
        if c["tokens"] != tokens:
            continue
        comps = c["components"]
        total = sum(v["ms"] for v in comps.values())
        line = " ".join(f"{name}={v['ms']:.3f}({v['bound'][0]}:{v['gbps']:.0f}GB/s" +
                        (f",{v['tflops']:.0f}TF" if v["flops"] else "") + ")" for name, v in comps.items())
        extra = ""
        if c["variant"] != "orig":
            fused_away = ("z_quant", "dz_into_g1", "gemm2", "gemm_dz")
            flops_time = sum(comps[n]["flops"] / (peaks["fp8_tflops" if gemm_is_fp8(c["variant"], n) else "bf16_tflops"] * 1e9)
                             for n in ("gemm2", "gemm_dz") if n in comps)
            ideal = total - sum(comps[n]["ms"] for n in fused_away if n in comps) + flops_time
            extra = f" | ideal fused {ideal:.3f}"
        out.append(f"{c['spec']:>6} {c['variant']:>13} r={str(c['rank']):>4} sum {total:.3f} graph {c['graph']['median']:.3f}"
                   f"{extra}\n        {line}")
    out.append("bound: m = memory (>= 50% of copy bandwidth), c = compute (>= 50% of the GEMM peak), o = overhead (neither: "
               "fixed per-kernel costs). ideal fused = the sum with Z quantize, dZ-into-G1, Z->QK and dZ GEMMs fused away "
               "into neighbours, only their tensor-core time at the peak kept (optimistic: an upper bound on any fusion).")


def profile_table(bench, out, tokens=16384):
    out.append("")
    out.append(f"== 4. torch.profiler at T={tokens}: device time by kernel kind (us per iteration) and the launch gap")
    for c in bench["cases"]:
        if c["tokens"] != tokens:
            continue
        for mode in ("eager", "compiled"):
            p = c["profile"].get(mode)
            if not p:
                continue
            e2e = c[mode]["median"] if c.get(mode) else None
            gap = None if e2e is None else 1 - p["kernel_ms_per_iter"] / e2e
            kinds = " ".join(f"{k}={v['us']:.0f}({v['count']:.0f})" for k, v in sorted(p["by_kind"].items()))
            out.append(f"{c['spec']:>6} {c['variant']:>13} r={str(c['rank']):>4} {mode:>8}: kernels {p['kernels_per_iter']:.0f}, "
                       f"kernel time {p['kernel_ms_per_iter']:.3f} ms of {fmt(e2e, '.3f', 6)} ms "
                       f"(idle {fmt(None if gap is None else 100 * gap, '.0f', 3)}%) | {kinds}")


def refresh_table(bench, out):
    out.append("")
    out.append("== 5. Per optimizer step: weight caches the path refreshes, all layers of the shape (s per run)")
    for e in bench["cache_refresh"]:
        out.append(f"{e['spec']:>6} {e['variant']:>7} r={str(e['rank']):>4} {e['ms_per_step'] * 1000:8.1f} us per step "
                   f"= {e['s_per_run']:.3f} s per run ({e['layers']} layers)")
    out.append("The optimizer's own cost for P, A and B (ANVIL on new matrix shapes) is not measured here.")


def accuracy_table(check, out):
    out.append("")
    out.append("== 6. Numerical accuracy on the 5090 (relative L2 against fp64 autograd of the same architecture; the "
               "shared weights chosen so orig computes the same function)")
    for e in check["accuracy"]:
        out.append(f"{e['spec']:>6} {e['variant']:>13} r={str(e['rank']):>4} "
                   + " ".join(f"{n}={v:.4f}" for n, v in e["errors"].items()) + ("" if e["ok"] else "  FAIL"))
    out.append("d_qkv_scale is measured against the magnitude of its summed terms (a cancelling scalar).")
    out.append("")
    out.append(f"== 7. Checks: split backward {sum(e['ok'] for e in check['split'])}/{len(check['split'])} byte-exact; "
               f"quant_into {sum(e['ok'] for e in check['quant_into'])}/{len(check['quant_into'])}; orig steps = "
               f"PackedFP8QKVFunction {sum(all(v for k, v in e.items() if k != 'spec') for e in check['orig'])}/"
               f"{len(check['orig'])}; compile {sum(e['ok'] for e in check['compile'])}/{len(check['compile'])}; "
               f"failures {len(check['failures'])}")


def totals(bench, out):
    out.append("")
    out.append("== 8. All seven attention layers, each with one variant everywhere (s per run of the projection path; "
               f"layers {bench.get('x_reusers', [])} reuse an earlier layer's quantized input)")
    layers = {}
    for c in bench["cases"]:
        for layer in c["layers"]:
            layers[layer] = c["spec"]
    variants = sorted({(c["variant"], c["rank"]) for c in bench["cases"] if c["variant"] != "orig"}, key=str)

    def total(variant, rank, mode):
        vals = [per_run(bench, s, variant, rank, mode, layer) for layer, s in layers.items()]
        return None if any(v is None for v in vals) else sum(vals)
    for mode in ("graph", "compiled"):
        o = total("orig", None, mode)
        if o is None:
            continue
        out.append(f"{mode:>8}: orig {o:.2f} s")
        for variant, rank in variants:
            n = None if "+packed" in variant else total(variant, rank, mode)
            if n is not None:
                out.append(f"          {variant:>6} r={rank}: {n:.2f} s ({o - n:+.2f} s saved)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", required=True)
    parser.add_argument("--check", required=True)
    parser.add_argument("--quality", default=str(ROOT / "docs/shared-qk-466-quality.json"))
    parser.add_argument("--s-per-mnat", type=float, default=4.8)
    args = parser.parse_args(argv)
    bench, check, quality = load(args.bench), load(args.check), load(args.quality)
    out = [f"GPU {bench['gpu']}, torch {bench['torch']}; rounds {bench['rounds']}, replays {bench['replays']}, "
           f"iterations {bench['iters']}{' (QUICK)' if bench['quick'] else ''}"]
    deliverable(bench, quality, args.s_per_mnat, out)
    timing_table(bench, out)
    breakdown_table(bench, out, 16384)
    profile_table(bench, out, 16384)
    refresh_table(bench, out)
    if check:
        accuracy_table(check, out)
    totals(bench, out)
    text = "\n".join(out)
    print(text)
    return text


if __name__ == "__main__":
    main()
