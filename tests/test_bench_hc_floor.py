"""CPU tests of tools/bench_hc_floor.py (stage 0 of fast P2): the projection, the pre-registered verdict,
the benchmarked ops against the plain expressions, and the tiny eager wiring check. Timing needs the GPU."""
import contextlib
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bench_hc_floor", ROOT / "tools/bench_hc_floor.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
F64 = torch.float64
NORM_EPS = torch.finfo(F64).eps  # F.rms_norm's default eps for fp64 input (coefficients use fp32's, RMS_NORM_EPS)


class Projection(unittest.TestCase):
    def test_constants_match_the_port(self):
        self.assertEqual((bench.TOKENS, bench.DIM, bench.STREAMS, bench.SUBLAYERS), (16384, 768, 4, 17))
        self.assertEqual((bench.MICROBATCHES, bench.BASE_MS, bench.THRESHOLD_PCT), (20060, 41.9, 2.6))

    def test_project(self):
        pct, seconds = bench.project(100.0)
        self.assertAlmostEqual(seconds, 100e-6 * 17 * 20060)
        self.assertAlmostEqual(pct, 100 * 17 * 100 / 41900)  # per microbatch: 17 x 100 us of 41.9 ms

    def test_verdict_threshold(self):
        self.assertEqual(bench.verdict(2.6), "BUILD_STAGE_A")  # <= 2.6% builds stage A
        self.assertEqual(bench.verdict(2.61), "PARK")
        self.assertEqual(bench.verdict(7.5), "PARK")


class Ops(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(1)
        self.n, d = 4, 16
        self.X = torch.randn(self.n, 1, 5, d, generator=gen, dtype=F64)
        self.x, self.y = self.X[0], torch.randn(1, 5, d, generator=gen, dtype=F64)
        self.r = torch.tensor(1.05, dtype=F64)
        self.phi = 0.1 * torch.randn(self.n, d, 2 * self.n, generator=gen, dtype=F64)
        self.alpha = torch.tensor([0.3, -0.2], dtype=F64)
        self.bias = bench.hs.initial_bias(17, self.n)[0].to(F64)

    def test_record_ops(self):
        h, x_new = bench.record_ops(self.x, self.r, self.y)
        rms = self.x.square().mean(-1, keepdim=True).add(NORM_EPS).rsqrt()
        torch.testing.assert_close(h, self.x * rms, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(x_new, 1.05 * self.x + self.y, rtol=1e-12, atol=1e-12)

    def test_p2_ops_against_flattened_reference(self):
        h, X_new = bench.p2_ops(self.X, self.r, self.y, self.phi, self.alpha, self.bias)
        n = self.n
        flat = self.X.permute(1, 2, 0, 3).flatten(-2)                                   # (1, T, n*d)
        rstd = flat.square().mean(-1, keepdim=True).add(bench.hs.RMS_NORM_EPS).rsqrt()
        coef = (flat * rstd) @ self.phi.flatten(0, 1)                                   # (1, T, 2n)
        pre = torch.sigmoid(self.alpha[0] * coef[..., :n] + self.bias[:n])
        post = 2 * torch.sigmoid(self.alpha[1] * coef[..., n:] + self.bias[n:])
        u = sum(pre[..., j:j + 1] * self.X[j] for j in range(n))
        u_rms = u.square().mean(-1, keepdim=True).add(NORM_EPS).rsqrt()
        torch.testing.assert_close(h, u * u_rms, rtol=1e-12, atol=1e-12)
        for j in range(n):
            torch.testing.assert_close(X_new[j], 1.05 * self.X[j] + post[..., j:j + 1] * self.y, rtol=1e-12, atol=1e-12)

    def test_cases_shapes_and_gradients(self):
        cases = bench.make_cases(8, 16, 4, "cpu", F64)
        self.assertEqual(list(cases), ["record", "p2", "touch1", "touch4"])
        self.assertEqual(cases["p2"][1][0].shape, (4, 1, 8, 16))
        self.assertEqual(cases["touch1"][1][0].shape, (1, 1, 8, 16))
        self.assertIs(cases["p2"][1][0], cases["touch4"][1][0])  # the same n-stream state
        for name, (fn, inputs, grad_outputs) in cases.items():
            self.assertTrue(all(t.requires_grad for t in inputs), name)
            grads = bench.fwd_bwd(fn, inputs, grad_outputs)
            self.assertTrue(all(g is not None and g.shape == t.shape for t, g in zip(inputs, grads)), name)
            self.assertTrue(all(t.grad is None for t in inputs), name)  # autograd.grad, no accumulation


class Main(unittest.TestCase):
    def test_cpu_tiny(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertIsNone(bench.main(["--cpu-tiny"]))
        self.assertIn("HC_FLOOR cpu_tiny=pass cases=record,p2,touch1,touch4", out.getvalue())

    def test_refuses_without_gpu(self):
        with patch.object(bench.torch.cuda, "is_available", return_value=False):
            with self.assertRaises(SystemExit):
                bench.main([])


if __name__ == "__main__":
    unittest.main()
