"""CPU checks of the shared-QK study (portable/shared_qk.py, tools/shared_qk_quality.py, tools/shared_qk_bench.py's
bookkeeping). The GPU kernels are checked by tests/check_shared_qk.py on the 5090; here the same step lists run on
torch stand-ins with the kernels' rounding points, against fp64 autograd of the architecture itself."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short.portable import shared_qk as sq  # noqa: E402

F64 = torch.float64
SPECS = {s.name: s for s in sq.specs_466()}


def rel(a, b):
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


class TestReference(unittest.TestCase):
    def test_norm_rope_semantics(self):
        sp = SPECS["wide"]
        T, H, d = 6, sp.heads, sp.qk_dim
        g = torch.Generator().manual_seed(0)
        qk = torch.randn(T, 2 * H, d, generator=g, dtype=F64)
        ones, zeros = torch.ones(T, d, dtype=F64), torch.zeros(T, d, dtype=F64)
        q, k = sq.reference_norm_rope(qk, ones, zeros, H, 64, False, True)
        n = qk * torch.rsqrt(qk.pow(2).mean(-1, keepdim=True) + sq.EPS)
        torch.testing.assert_close(q, n[:, :H])
        torch.testing.assert_close(k[1:, :, 64:], n[:-1, H:, 64:])         # key offset: stationary dims shift
        torch.testing.assert_close(k[:, :, :64], n[:, H:, :64])
        torch.testing.assert_close(k[0], n[0, H:])
        q2, _ = sq.reference_norm_rope(3.0 * qk, ones, zeros, H, 64, False, True)
        torch.testing.assert_close(q2, q)                                  # scale-free
        log_n = torch.linspace(-2, 2, T, dtype=F64)
        s = torch.tensor([0.5, -0.5, 1.0, 0.0], dtype=F64)
        q3, k3 = sq.reference_norm_rope(qk, ones, zeros, H, 64, False, True, log_n, s)
        tau = torch.clamp(1 + s[None] * log_n[:, None], min=0.25)
        torch.testing.assert_close(q3, q * tau[..., None])
        torch.testing.assert_close(k3, k)
        # Paired: head h of token t lands at token 2t + h // (H/2), head h % (H/2); odd heads read the second half.
        sp = SPECS["narrow"]
        d = sp.qk_dim
        qk = torch.randn(T, 2 * H, d, generator=g, dtype=F64)
        f1 = torch.cat((torch.ones(T, d), 2 * torch.ones(T, d)), dim=1).double()
        q, k = sq.reference_norm_rope(qk, f1, torch.zeros(T, 2 * d, dtype=F64), H, 64, True, False)
        n = qk * torch.rsqrt(qk.pow(2).mean(-1, keepdim=True) + sq.EPS)
        self.assertEqual(q.shape, (2 * T, H // 2, d))
        for t in range(T):
            for h in range(H):
                torch.testing.assert_close(q[2 * t + h // (H // 2), h % (H // 2)], n[t, h] * (1 + h % 2))

    def test_ssmax_grad_reference_matches_autograd(self):
        for sp in SPECS.values():
            g = torch.Generator().manual_seed(5)
            T, H, d = 40, sp.heads, sp.qk_dim
            qk = torch.randn(T, 2 * H, d, generator=g, dtype=F64)
            width = d * (2 if sp.paired else 1)
            f1, f2 = torch.randn(T, width, generator=g, dtype=F64), torch.randn(T, width, generator=g, dtype=F64)
            log_n = torch.linspace(-3, 3, T, dtype=F64)
            s = torch.tensor([0.5, -0.4, 0.2, 0.0], dtype=F64, requires_grad=True)
            q, _ = sq.reference_norm_rope(qk, f1, f2, H, 64, sp.paired, sp.key_offset, log_n, s)
            gq = torch.randn(q.shape, generator=g, dtype=F64)
            (q * gq).sum().backward()
            grad, magnitude = sq.ssmax_grad_reference(qk, gq, f1, f2, sp, log_n, s.detach())
            torch.testing.assert_close(grad, s.grad)
            self.assertTrue(bool((magnitude >= grad.abs()).all()))

    def test_ssmax_verdict_accepts_rounding_and_rejects_errors(self):
        T, d = 4096, 64
        magnitude = torch.full((4,), 10.0, dtype=F64)
        exact = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=F64)
        depth = 12 + 6
        u = sq.U32
        orig = (exact + 3 * u * magnitude).float()                  # #466's kernel, a few roundings off
        self.assertEqual(sq.ssmax_grad_verdict(orig.clone(), orig, exact, magnitude, T, d), (True, {"bitwise": True}))
        reordered = orig.double() + depth * u * magnitude * torch.tensor([1, -1, 0.5, 0], dtype=F64)   # each sum stays within its own error bound
        ok, stats = sq.ssmax_grad_verdict(reordered.float(), orig, exact, magnitude, T, d)
        self.assertTrue(ok)                                        # an accepted rounding difference
        self.assertFalse(stats["bitwise"])
        self.assertLessEqual(stats["gap_over_order_bound"], 1.0)
        far = orig.double() + 4 * (depth + 2) * u * magnitude     # beyond any reordering
        self.assertFalse(sq.ssmax_grad_verdict(far.float(), orig, exact, magnitude, T, d)[0])
        # both kernels equally wrong: the order bound alone would pass, the fp64 accuracy bound must not
        wrong = exact + 100 * (depth + 16) * u * magnitude
        ok, stats = sq.ssmax_grad_verdict((wrong + u * magnitude).float(), wrong.float(), exact, magnitude, T, d)
        self.assertFalse(ok)
        self.assertLessEqual(stats["gap_over_order_bound"], 1.0)
        self.assertGreater(stats["err_new_over_accuracy_bound"], 1.0)

    def test_split_case_verdict_ignores_statistics(self):
        sys.path.insert(0, str(ROOT / "tests"))
        import check_shared_qk as chk
        accepted = {"dss": True, "dss_stats": {"bitwise": False, "gap_over_order_bound": 0.3}, "qk_bf16": True,
                    "qk_bf16_stats": {"mismatch_share": 2e-6}, "v_bf16": True, "v_bf16_max_abs_diff": 0.0,
                    "untouched": True}
        self.assertTrue(chk.split_case_ok(accepted))
        self.assertFalse(chk.split_case_ok({**accepted, "dss": False}))
        self.assertFalse(chk.split_case_ok({**accepted, "untouched": False}))
        self.assertFalse(chk.split_case_ok({"qk_row": True}))     # no SSMax verdict: not a complete case

    def test_shared_is_the_projection_with_low_rank_qk(self):
        sp = SPECS["half_v"]
        g = torch.Generator().manual_seed(1)
        T, r = 8, 16
        x = torch.randn(T, sp.dim, generator=g, dtype=F64)
        p = torch.randn(r, sp.dim, generator=g, dtype=F64)
        w2 = torch.randn(sp.qk_rows, r, generator=g, dtype=F64)
        wv = torch.randn(sp.v_rows, sp.dim, generator=g, dtype=F64)
        f1, f2 = torch.randn(T, sp.qk_dim, generator=g, dtype=F64), torch.randn(T, sp.qk_dim, generator=g, dtype=F64)
        s = torch.tensor([1.3], dtype=F64)
        a = sq.reference_shared(x, torch.cat((wv, p)), w2, s, sp, f1, f2)
        wqk = w2 @ p
        b = sq.reference_projection(x, wqk[:sp.qk_rows // 2], wqk[sp.qk_rows // 2:], wv, s, sp, f1, f2)
        for u, v in zip(a, b):
            torch.testing.assert_close(u, v)


class TestPathsAgainstFp64(unittest.TestCase):
    """Each path's steps on the emulated kernels against fp64 autograd of the same architecture. Tensors: fp8-level
    error (e4m3 has 3 mantissa bits) for orig and hybrid, a bit more for fp8 (Z is quantized too), bf16-level for bf16.
    The scale gradient is one scalar summed over a weight-sized product with heavy cancellation, so its error is
    measured against the summed terms' magnitude (accuracy()), where all paths are accurate."""
    TENSOR_TOL = {"orig": 0.06, "hybrid": 0.06, "fp8": 0.08, "bf16": 0.01}
    SSMAX_TOL = {"orig": 0.12, "hybrid": 0.12, "fp8": 0.12, "bf16": 0.01}

    def check(self, variant, spec_name, rank=None, tokens=256):
        sp = SPECS[spec_name]
        inp = sq.make_inputs(variant, sp, tokens, rank, seed=3)
        st = sq.run_steps(sq.steps_for(variant, inp, sq.EmulatedKernels()))
        config = variant.partition("+")[0]
        errs = sq.accuracy(variant, inp, st)
        self.assertEqual(set(errs), {"q", "k", "v", "dx", "d_qkv_scale", "d_ssmax_s"}
                         | ({"d_qk_w", "d_v_w"} if variant == "orig" else {"d_w1", "d_w2"}))
        for name, e in errs.items():
            self.assertTrue(e == e and e < float("inf"), f"{variant} {spec_name}: {name} not finite")
            if name == "d_qkv_scale":
                tol = 0.001 if config == "bf16" else 0.005
            elif name == "d_ssmax_s":
                tol = self.SSMAX_TOL[config]
            else:
                tol = self.TENSOR_TOL[config]
            if tol is not None:
                self.assertLess(e, tol, f"{variant} {spec_name} r{rank}: {name} rel err {e:.3g}")
        return errs

    def test_orig(self):
        for name in SPECS:
            self.check("orig", name)

    def test_shared_configs(self):
        for variant in sq.CONFIGS:
            for name in SPECS:
                for r in (128, 192):
                    self.check(variant, name, r)
            self.check(variant + "+packed", "narrow", 128)   # V and Z from one GEMM on the paired shape

    def test_bf16_is_tighter_than_fp8(self):
        a = self.check("bf16", "wide", 128)
        b = self.check("fp8", "wide", 128)
        self.assertLess(a["dx"], b["dx"])
        self.assertLess(a["q"], b["q"])


class TestStepsAndCosts(unittest.TestCase):
    def test_step_lists(self):
        K = sq.EmulatedKernels()
        names = lambda v, r=None: [n for n, _ in sq.steps_for(v, sq.make_inputs(v, SPECS["half_v"], 16, r), K)]  # noqa: E731
        self.assertEqual(names("orig"), ["x_quant", "gemm_fwd", "rope_fwd", "fused_bwd", "gemm_dw", "gemm_dx",
                                         "grad_epilogue"])
        self.assertEqual(names("fp8", 128), ["x_quant", "gemm1", "z_quant", "gemm2", "rope_fwd", "split_bwd", "gemm_dz",
                                             "gemm_dw2", "dz_into_g1", "gemm_dx", "gemm_dw1", "grad_epilogue"])
        self.assertEqual(names("hybrid", 128), ["x_quant", "gemm1", "gemm2", "rope_fwd", "split_bwd", "gemm_dz",
                                                "gemm_dw2", "dz_into_g1", "gemm_dx", "gemm_dw1", "grad_epilogue"])
        self.assertEqual(names("bf16", 128), ["gemm1", "gemm2", "rope_fwd", "split_bwd", "gemm_dz", "gemm_dw2",
                                              "dz_into_g1", "gemm_dx", "gemm_dw1", "grad_epilogue"])
        for v in ("orig", "fp8", "hybrid", "bf16"):
            steps = sq.steps_for(v, sq.make_inputs(v, SPECS["half_v"], 16, 128), K)
            self.assertEqual(set(sq.step_model(v, SPECS["half_v"], 16, 128)), {n for n, _ in steps})

    def test_gradient_dtypes_match_the_trainer(self):
        """sa_lambdas[0] is 0-dim in the trainer: bf16 weight gradients (a [1] scale would promote them to fp32)."""
        K = sq.EmulatedKernels()
        for variant, rank in (("orig", None), ("fp8", 128), ("hybrid", 128), ("bf16", 128)):
            inp = sq.make_inputs(variant, SPECS["half_v"], 32, rank)
            self.assertEqual(inp.qkv_scale.dim(), 0)
            st = sq.run_steps(sq.steps_for(variant, inp, K))
            for name, t in sq.weight_grads(variant, st).items():
                if name in ("qk_w", "v_w", "w1", "w2"):
                    self.assertEqual(t.dtype, torch.bfloat16, f"{variant} {name}")
            self.assertEqual(st["dx"].dtype, torch.bfloat16)
            self.assertEqual(st["d_qkv_scale"].dtype, torch.float32)
            self.assertTrue(all(v.dtype == torch.float32 for k, v in inp.caches.items() if k.startswith("acc_")))

    def test_macs(self):
        half, wide, narrow = SPECS["half_v"], SPECS["wide"], SPECS["narrow"]
        self.assertEqual(sq.projection_macs("orig", half), (512 + 256) * 512)
        self.assertEqual(sq.projection_macs("fp8", half, 128), (256 + 128) * 512 + 512 * 128)
        self.assertEqual(sq.projection_macs("fp8", wide, 192), (512 + 192) * 512 + 1024 * 192)
        self.assertEqual(sq.projection_macs("orig", narrow), (512 + 512) * 512)
        m = sq.step_model("fp8", half, 16384, 128)
        self.assertEqual(m["gemm2"][1], 2 * 16384 * 128 * 512)
        self.assertEqual(m["gemm1"][1], 2 * 16384 * 512 * 384)
        self.assertLess(sq.step_model("fp8", half, 16384, 128)["gemm1"][0], sq.step_model("orig", half, 16384)["gemm_fwd"][0])

    def test_specs_match_the_model(self):
        from tools import shared_qk_bench as bench
        self.assertEqual(bench.check_specs(), [s.name for s in sq.specs_466()])
        self.assertEqual((bench.expected_cases(True), bench.expected_cases(False)), (27, 81))
        self.assertEqual(bench.x_reusers(), (10,))


class TestQuality(unittest.TestCase):
    def test_split_ranks_and_projection(self):
        from tools import shared_qk_quality as qual
        self.assertEqual(qual.split_ranks(torch.tensor([5.0, 3.0, 1.0]), torch.tensor([4.0, 2.0]), 3), (2, 1))
        g = torch.Generator().manual_seed(0)
        w = torch.randn(6, 10, generator=g, dtype=F64) @ torch.randn(10, 10, generator=g, dtype=F64)
        s = torch.eye(10, dtype=F64)
        vals, vecs = qual.top_directions(w, s)
        self.assertAlmostEqual(qual.energy(w - qual.project(w, vecs, 6), s), 0.0, places=8)
        self.assertAlmostEqual(qual.energy(w - qual.project(w, vecs, 2), s), float(vals[2:].sum()), places=8)

    def test_committed_results_are_sane(self):
        data = json.loads((ROOT / "docs/shared-qk-466-quality.json").read_text())
        self.assertEqual({(r["layer"], r["rank"]) for r in data["layers"]},
                         {(layer, r) for layer in (0, 2, 5, 1, 8, 3, 10) for r in (128, 192)})
        for row in data["layers"]:
            self.assertLess(row["q_error"], row["independent"]["q_error"] + 1e-9)   # shared beats separate (all)
            self.assertLess(row["k_error"], row["independent"]["k_error"] + 1e-9)
            # the control never gets more multiply-adds than the shared code (its rank budget rounds down)
            self.assertLessEqual(row["independent"]["macs"], row["macs"]["shared"])
            self.assertGreater(row["independent"]["macs"], row["macs"]["shared"] - (row["dim"] + row["heads"] * row["qk_dim"]))


class TestBenchBookkeeping(unittest.TestCase):
    def test_microbatches_and_projection(self):
        env = {k: v for k, v in os.environ.items() if k not in ("NUM_SCHEDULED_ITERATIONS", "TAPER_BATCH_UNITS")}
        code = "from tools import shared_qk_bench as b; c = b.run_microbatches(); print(sorted(c.items()))"
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "[(16384, 10720), (20480, 576), (24576, 8704)]")
        from tools import shared_qk_bench as b
        counts = {16384: 10720, 20480: 576, 24576: 8704}
        self.assertAlmostEqual(b.per_run_seconds({16384: 1.0, 20480: 1.0, 24576: 1.0}, counts, layers=2), 40.0)


if __name__ == "__main__":
    unittest.main()


def fake_bench():
    """A bench.json shaped like tools/shared_qk_bench.py's output (synthetic numbers)."""
    from tools import shared_qk_bench as b
    counts = {16384: 10720, 20480: 576, 24576: 8704}
    cases = []
    for spec in sq.specs_466():
        for T in counts:
            for variant, rank in b.variants_for(spec):
                base = 0.2 * T / 16384 * (1.0 if variant == "orig" else 1.3)
                sp = lambda m: {"median": m, "min": m, "max": m, "q1": m, "q3": m, "cv": 0.01, "n": 3}  # noqa: E731
                steps = sq.step_model(variant, spec, T, rank)
                comps = {n: {"ms": 0.01, "bytes": by, "flops": fl, "gbps": 1.0, "tflops": 1.0, "bw_frac": 0.1,
                             "flop_frac": 0.1, "bound": "overhead"} for n, (by, fl) in steps.items()}
                prof = {"kernels_per_iter": 9, "kernel_ms_per_iter": base * 0.8,
                        "by_kind": {"gemm": {"count": 3, "us": 50.0}}}
                cases.append({"spec": spec.name, "layers": list(spec.layers), "tokens": T, "variant": variant,
                              "rank": rank, "graph": sp(base), "eager": sp(base * 2), "host": sp(0.1),
                              "compiled": sp(base * 1.5), "components": comps,
                              "profile": {"eager": prof, "compiled": prof}})
    return {"gpu": "fake", "torch": "x", "quick": False, "rounds": 3, "replays": 5, "iters": 5,
            "peaks": {"copy_gbps": 1500.0, "fp8_tflops": 400.0, "bf16_tflops": 200.0, "graph_kernel_floor_us": 2.0},
            "microbatches": {str(k): v for k, v in counts.items()}, "steps_per_run": 1463, "cases": cases,
            "x_reusers": [10], "failures": [],
            "cache_refresh": [{"spec": "wide", "variant": "orig", "rank": None, "layers": 2, "ms_per_step": 0.01,
                               "s_per_run": 0.0146}]}


class TestSummary(unittest.TestCase):
    def test_summary_runs_on_a_bench_file(self):
        import io
        import tempfile
        from contextlib import redirect_stdout
        from tools import shared_qk_summary
        check = {"accuracy": [{"spec": "wide", "variant": "fp8", "rank": 128, "errors": {"q": 0.05}, "ok": True}],
                 "split": [{"ok": True}], "quant_into": [{"ok": True}], "orig": [{"spec": "wide", "q": True}],
                 "compile": [{"ok": True}], "failures": []}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "bench.json").write_text(json.dumps(fake_bench()))
            (Path(tmp) / "check.json").write_text(json.dumps(check))
            with redirect_stdout(io.StringIO()):
                text = shared_qk_summary.main(["--bench", f"{tmp}/bench.json", "--check", f"{tmp}/check.json"])
        for header in ("== 1.", "== 2.", "== 3.", "== 4.", "== 5.", "== 6.", "== 7.", "== 8."):
            self.assertIn(header, text)
        # layer 1 (half_v) at rank 128: orig 0.2 ms per 16k microbatch, the variants 30% slower -> negative saving
        line = next(s for s in text.splitlines() if s.strip().startswith("1  128") and " fp8 " in s)
        self.assertIn("-", line.split("|")[2])
        self.assertNotIn("candidate", line)
        counts = {16384: 10720, 20480: 576, 24576: 8704}
        orig = sum(0.2 * t / 16384 * n for t, n in counts.items()) / 1000
        self.assertIn(f"{orig:7.2f}", line)
        # layer 10 reuses layer 8's quantized x: its orig time is the wide case minus the x_quant step (0.01 ms)
        line10 = next(s for s in text.splitlines() if s.strip().startswith("10  128") and " fp8 " in s)
        line3 = next(s for s in text.splitlines() if s.strip().startswith("3  128") and " fp8 " in s)
        saved_x = 0.01 * sum(counts.values()) / 1000
        g10, g3 = float(line10.split("|")[2].split()[0]), float(line3.split("|")[2].split()[0])
        self.assertAlmostEqual(g3 - g10, saved_x, places=2)
