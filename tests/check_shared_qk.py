"""GPU correctness checks of the shared-QK study, on the RTX 5090, before tools/shared_qk_bench.py:

    python tests/check_shared_qk.py --out <dir>/check.json

1. split backward: the new kernels (portable/shared_qk_kernels.py) against #466's fused backward on every shape, with
   SSMax, at a token count that is and one that is not a multiple of the kernels' 32-token block. fp8 QK and V gradients
   byte for byte (row and transposed), bf16 outputs against the same rounding, and the destination columns the kernel
   must not touch left as they were. The SSMax slope gradient must match bit for bit, or else (measured 2027-01-02:
   the bf16-output variants compile to a different kernel and can sum in another fp32 order) it must be measured
   against fp64: no less accurate than #466's kernel, and within an fp32 summation-order bound of it,
   2 (ceil(log2 T) + ceil(log2 d) + 2) 2^-24 sum|terms| per head (portable/shared_qk.ssmax_grad_reference).
2. quant_into against torch (strided source and destinations): bytes, allowing the rare one-code difference a
   different fp32 division rounding can make.
3. orig: the step list against PackedFP8QKVFunction, the trainer's own autograd Function, bit for bit (q, k, v, dX,
   both weight gradients, the scale and SSMax gradients).
4. accuracy: every variant against fp64 autograd of its own architecture (portable/shared_qk.accuracy), the shared
   weights chosen so orig computes the same function ([Wq; Wk] = W2 P). A variant fails only on a non-finite value or
   an error far beyond its precision (a wiring bug); the table is the deliverable.
5. compile: torch.compile(fullgraph=True) of each path against its eager run (inductor rounds the x quantization once instead of
   twice, so a small tolerance).
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PORTABLE", "1")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    import torch
    import torch._dynamo

    from tools.shared_qk_bench import ATTN_SCALE, RANKS, specs, variants_for
    from track_1_short.model.attention import Yarn
    from track_1_short.perf.kernels.qkv_rope import PackedFP8QKV, compute_ssmax_log_n
    from track_1_short.portable import shared_qk as sq
    from track_1_short.portable import shared_qk_kernels as sk

    dev = torch.device("cuda")
    name = torch.cuda.get_device_name(dev)
    print(f"SHARED_QK_CHECK device {name} torch {torch.__version__}", flush=True)
    K = sq.RealKernels()
    report = {"device": name, "torch": torch.__version__, "split": [], "quant_into": [], "orig": [], "accuracy": [],
              "compile": []}
    failures = []
    u8 = lambda t: t.contiguous().view(torch.uint8)  # noqa: E731

    def tables(spec, T):
        yarn = Yarn(spec.qk_dim, T, paired=spec.paired, attn_scale=ATTN_SCALE[spec.name], device=dev)
        cu = torch.full((T // 64 + 2,), T, dtype=torch.int32)
        cu[0] = 0
        cu[1:T // 512 + 1] = torch.arange(1, T // 512 + 1, dtype=torch.int32) * 512 - 37
        short, paired, long = compute_ssmax_log_n(cu.to(dev), T, torch.full((3,), 1e9, device=dev))
        log_n = paired if spec.paired else (long if spec.key_offset else short)
        return (yarn.factor1[:T], yarn.factor2[:T]), log_n

    # ---- 1. split backward vs the #466 fused backward ----
    for spec in specs():
        for T in (4096, 4112):
            factors, log_n = tables(spec, T)
            inp = sq.make_inputs("orig", spec, T, device=dev, factors=factors, seed=1)
            inp.log_n = log_n
            gq, gk, gv = inp.grads
            qk = (torch.randn(T, 2 * spec.heads, spec.qk_dim, device=dev) * 0.3).to(torch.bfloat16)
            qkf, hv, r = spec.qk_rows, spec.v_rows, 128
            row = torch.empty(T, qkf + hv, dtype=torch.float8_e4m3fn, device=dev)
            tr = torch.empty(qkf + hv, T, dtype=torch.float8_e4m3fn, device=dev)
            dss_ref = sk.norm_rope_backward(gq, gk, gv, qk, *factors, spec, log_n, inp.ssmax_s, inp.grad_scale,
                                            (row, tr, True), None)
            sentinel = torch.full((T, hv + r), 0x55, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            for qk_fp8, v_fp8 in ((True, True), (False, True), (False, False)):
                g2 = torch.empty(T, qkf, dtype=torch.float8_e4m3fn if qk_fp8 else torch.bfloat16, device=dev)
                g2_t = torch.empty(qkf, T, dtype=torch.float8_e4m3fn, device=dev) if qk_fp8 else None
                if v_fp8:
                    g1 = sentinel.clone()
                    g1_t = torch.full((hv + r, T), 0x55, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
                else:
                    g1 = torch.full((T, hv + r), 7.0, dtype=torch.bfloat16, device=dev)
                    g1_t = None
                dss = sk.norm_rope_backward(gq, gk, gv, qk, *factors, spec, log_n, inp.ssmax_s, inp.grad_scale,
                                            (g2, g2_t, qk_fp8), (g1, g1_t, v_fp8, 0))
                parts = {"dss_bitwise": bool(torch.equal(dss, dss_ref))}
                if not parts["dss_bitwise"]:
                    g64, magnitude = sq.ssmax_grad_reference(qk, gq, *factors, spec, log_n, inp.ssmax_s)
                    bound = 2 * (math.ceil(math.log2(T)) + math.ceil(math.log2(spec.qk_dim)) + 2) * 2.0 ** -24 * magnitude
                    gap = (dss.double() - dss_ref.double()).abs()
                    err_new, err_orig = (dss.double() - g64).abs(), (dss_ref.double() - g64).abs()
                    parts["dss"] = bool((gap <= bound).all() and (err_new <= err_orig + bound).all())
                    parts["dss_stats"] = {"gap_over_bound": float((gap / bound).max()),
                                          "gap_over_magnitude": float((gap / magnitude).max()),
                                          "err_new_over_magnitude": float((err_new / magnitude).max()),
                                          "err_orig_over_magnitude": float((err_orig / magnitude).max())}

                def codes(a, b):
                    d = (u8(a).int() - u8(b).int()).abs()
                    return {"mismatch_share": float((d != 0).float().mean()), "max_code_diff": int(d.max())}
                if qk_fp8:
                    parts["qk_row"] = bool(torch.equal(u8(g2), u8(row[:, :qkf])))
                    parts["qk_t"] = bool(torch.equal(u8(g2_t), u8(tr[:qkf])))
                else:
                    # bf16 QK gradient: the original rounds the same bf16 value to e4m3 (torch and Triton fp32
                    # divisions may round one element in 1e4 to the neighbouring code)
                    requant = (g2.float() / inp.grad_scale).to(torch.float8_e4m3fn)
                    st_q = codes(requant, row[:, :qkf])
                    parts["qk_bf16"] = st_q["mismatch_share"] < 1e-4 and st_q["max_code_diff"] <= 1
                    parts["qk_bf16_stats"] = st_q
                if v_fp8:
                    parts["v_row"] = bool(torch.equal(u8(g1[:, :hv]), u8(row[:, qkf:])))
                    parts["v_t"] = bool(torch.equal(u8(g1_t[:hv]), u8(tr[qkf:])))
                    parts["untouched"] = bool((u8(g1[:, hv:]) == 0x55).all()) and bool((u8(g1_t[hv:]) == 0x55).all())
                else:
                    want = gv.reshape(T, -1)
                    parts["v_bf16"] = bool(torch.equal(g1[:, :hv], want))
                    parts["v_bf16_max_abs_diff"] = float((g1[:, :hv].float() - want.float()).abs().max())
                    parts["v_bf16_mismatch_share"] = float((g1[:, :hv] != want).float().mean())
                    parts["untouched"] = bool((g1[:, hv:] == 7.0).all())
                ok = all(v for k, v in parts.items() if isinstance(v, bool))
                entry = {"spec": spec.name, "tokens": T, "qk_fp8": qk_fp8, "v_fp8": v_fp8, "ok": bool(ok), "parts": parts}
                report["split"].append(entry)
                if not ok:
                    failures.append(f"split {entry}")
    print(f"SHARED_QK_CHECK split_backward {'ok' if not any('split' in f for f in failures) else 'FAIL'} "
          f"({len(report['split'])} cases)", flush=True)

    # ---- 2. quant_into ----
    for T, n in ((4096, 128), (4112, 192)):
        big = (torch.randn(T, 448, device=dev) * 3).to(torch.bfloat16)
        src = big[:, 448 - n:]
        scale = torch.tensor([0.02], device=dev)
        dst = torch.zeros(T, 256 + n, dtype=torch.float8_e4m3fn, device=dev)
        dst_t = torch.zeros(256 + n, T, dtype=torch.float8_e4m3fn, device=dev)
        sk.quant_into(big, scale, dst, dst_t, n=n, src_col=448 - n, dst_col=256)   # whole buffers, offsets
        ref = torch.clamp(src.float() / scale, -448, 448).to(torch.float8_e4m3fn)
        diff = (u8(dst[:, 256:]).int() - u8(ref).int()).abs()
        mism = float((diff != 0).float().mean())
        ok = mism < 1e-4 and int(diff.max()) <= 1 and torch.equal(u8(dst_t[256:]), u8(dst[:, 256:]).T.contiguous())
        ok &= bool((u8(dst[:, :256]) == 0).all())
        report["quant_into"].append({"tokens": T, "n": n, "mismatch_share": mism, "ok": bool(ok)})
        if not ok:
            failures.append(f"quant_into T={T} n={n} mismatch {mism}")
    print(f"SHARED_QK_CHECK quant_into {'ok' if all(e['ok'] for e in report['quant_into']) else 'FAIL'}", flush=True)

    # ---- 3. orig steps vs PackedFP8QKVFunction ----
    for spec in specs():
        T = 4096
        factors, log_n = tables(spec, T)
        inp = sq.make_inputs("orig", spec, T, device=dev, factors=factors, seed=2)
        inp.log_n = log_n
        st = sq.run_steps(sq.steps_for("orig", inp, K))
        w = inp.weights
        x = inp.x.clone().requires_grad_(True)
        qk_w, v_w = w["qk_w"].clone().requires_grad_(True), w["v_w"].clone().requires_grad_(True)
        s = inp.qkv_scale.reshape(()).clone().requires_grad_(True)
        ss = inp.ssmax_s.clone().requires_grad_(True)
        c = inp.caches
        q, k, v = PackedFP8QKV(x, qk_w, v_w, c["w_f8"], c["w_f8_t"], c["w_scale"], s, inp.x_scale, inp.grad_scale,
                               *factors, spec.heads, spec.paired, spec.key_offset, spec.rotary_dim, st["x_f8"], st["x_f8_t"],
                               log_n, ss)
        torch.autograd.backward((q, k, v), inp.grads)
        mine_q, mine_k, mine_v = sq.outputs(st, spec)
        checks = {"q": torch.equal(q, mine_q), "k": torch.equal(k, mine_k), "v": torch.equal(v, mine_v),
                  "dx": torch.equal(x.grad, st["dx"].view_as(x)), "d_qk_w": torch.equal(qk_w.grad, st["d_qk_w"]),
                  "d_v_w": torch.equal(v_w.grad, st["d_v_w"]),
                  "d_qkv_scale": torch.equal(s.grad.reshape(()), st["d_qkv_scale"].reshape(())),
                  "d_ssmax_s": torch.equal(ss.grad, st["dss"])}
        report["orig"].append({"spec": spec.name, **{k2: bool(v2) for k2, v2 in checks.items()}})
        if not all(checks.values()):
            failures.append(f"orig {spec.name} {checks}")
    print(f"SHARED_QK_CHECK orig_vs_PackedFP8QKV {'ok' if not any(f.startswith('orig') for f in failures) else 'FAIL'}",
          flush=True)

    # ---- 4. accuracy against fp64, equivalent weights ----
    bounds = {"orig": 0.15, "fp8": 0.2, "hybrid": 0.15, "bf16": 0.03}
    for spec in specs():
        T = 4096
        factors, log_n = tables(spec, T)
        for r in RANKS:
            gen = torch.Generator(device="cpu").manual_seed(10 + r)
            std = 0.5 * spec.dim ** -0.5
            p = (torch.randn(r, spec.dim, generator=gen) * std)
            w2 = torch.randn(spec.qk_rows, r, generator=gen) * r ** -0.5
            wv = torch.randn(spec.v_rows, spec.dim, generator=gen) * std
            shared_w = {"w1": torch.cat((wv, p)).to(torch.bfloat16).to(dev), "w2": w2.to(torch.bfloat16).to(dev)}
            wqk = shared_w["w2"].double() @ shared_w["w1"][spec.v_rows:].double()
            orig_w = {"qk_w": wqk.to(torch.bfloat16), "v_w": shared_w["w1"][:spec.v_rows].clone()}
            for variant, rank in variants_for(spec):
                if rank not in (None, r) or (variant == "orig" and r != RANKS[0]):
                    continue
                inp = sq.make_inputs(variant, spec, T, rank, device=dev, factors=factors, seed=3,
                                     weights=orig_w if variant == "orig" else shared_w)
                inp.log_n = log_n
                st = sq.run_steps(sq.steps_for(variant, inp, K))
                errs = sq.accuracy(variant, inp, st)
                bound = bounds[variant.partition("+")[0]]
                bad = [n for n, e in errs.items() if not (e == e and e < (0.01 if n == "d_qkv_scale" else bound))]
                report["accuracy"].append({"spec": spec.name, "variant": variant, "rank": rank, "errors": errs,
                                           "ok": not bad})
                if bad:
                    failures.append(f"accuracy {spec.name} {variant} r={rank} {bad} {errs}")
                print(f"SHARED_QK_CHECK accuracy {spec.name} {variant:<12} r={rank} "
                      + " ".join(f"{n}={e:.4f}" for n, e in errs.items()), flush=True)

    # ---- 5. compiled vs eager ----
    spec = specs()[1]
    T = 4096
    factors, log_n = tables(spec, T)
    for variant, rank in variants_for(spec):
        inp = sq.make_inputs(variant, spec, T, rank, device=dev, factors=factors, seed=4)
        inp.log_n = log_n
        steps = sq.steps_for(variant, inp, K)
        eager = sq.run_steps(steps)

        def body(s=steps, v=variant):
            st = sq.run_steps(s)
            return (*sq.outputs(st, spec), st["dx"], *sq.weight_grads(v, st).values())
        try:
            torch._dynamo.reset()
            got = torch.compile(body, dynamic=False, fullgraph=True)()
            want = (*sq.outputs(eager, spec), eager["dx"], *sq.weight_grads(variant, eager).values())
            errs = [float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)) for a, b in zip(got, want)]
            ok = max(errs) < 0.05
            report["compile"].append({"variant": variant, "rank": rank, "max_rel_diff": max(errs), "ok": ok})
        except Exception as error:  # noqa: BLE001
            ok = False
            import traceback
            report["compile"].append({"variant": variant, "rank": rank, "error": repr(error)[:800],
                                      "traceback_tail": traceback.format_exc()[-2000:], "ok": False})
        if not ok:
            failures.append(f"compile {variant} r={rank} {report['compile'][-1].get('error', report['compile'][-1])}")
    print(f"SHARED_QK_CHECK compile {'ok' if all(e['ok'] for e in report['compile']) else 'FAIL'} "
          f"{[(e['variant'], e['rank'], round(e.get('max_rel_diff', -1), 5)) for e in report['compile']]}", flush=True)

    report["failures"] = failures
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    status = "pass" if not failures else "fail"
    for f in failures:
        print(f"SHARED_QK_CHECK failure: {f}"[:1500], flush=True)
    print(f"SHARED_QK_CHECK status={status} out={args.out}", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
