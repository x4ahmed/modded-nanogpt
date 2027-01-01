"""CPU checks for the RTX_GEO_STATS diagnostics (portable/geo_stats.py, tools/geo_stats_summary.py)."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import geo_stats_summary  # noqa: E402
from track_1_short.portable.geo_stats import BANKS, GeoStats, halves_stats, master_fp32, matrix_stats  # noqa: E402


def split(w):
    bits = w.numpy().view(np.uint32)
    hi = torch.from_numpy((bits >> 16).astype(np.uint16).view(np.int16)).view(torch.bfloat16)
    lo = torch.from_numpy((bits & 0xFFFF).astype(np.uint16).view(np.int16))
    return hi, lo


class TestMath(unittest.TestCase):
    def test_master_roundtrip(self):
        w = torch.randn(3, 5, 7) * 0.02
        hi, lo = split(w)
        self.assertTrue(torch.equal(master_fp32(hi, lo), w))

    def test_rotation_and_radius(self):
        g = torch.Generator().manual_seed(0)
        w = torch.randn(2, 16, 8, generator=g, dtype=torch.float64)
        t = torch.randn(2, 16, 8, generator=g, dtype=torch.float64)
        t -= (t * w).sum((1, 2), keepdim=True) / (w * w).sum((1, 2), keepdim=True) * w  # tangent to w
        unit_w = w / w.flatten(1).norm(dim=1)[:, None, None]
        unit_t = t / t.flatten(1).norm(dim=1)[:, None, None]
        r = w.flatten(1).norm(dim=1)
        theta, scale = torch.tensor([0.01, 0.2], dtype=torch.float64), torch.tensor([1.05, 0.9], dtype=torch.float64)
        new = (r * scale)[:, None, None] * (torch.cos(theta)[:, None, None] * unit_w + torch.sin(theta)[:, None, None] * unit_t)
        r0, dlogr, got = matrix_stats(w, new)
        torch.testing.assert_close(r0, r)
        torch.testing.assert_close(dlogr, torch.log(scale))
        torch.testing.assert_close(got, theta)
        r0, dlogr, got = matrix_stats(torch.zeros(1, 4, 4), torch.zeros(1, 4, 4))  # a padded matrix
        self.assertEqual((float(r0), float(dlogr), float(got)), (0.0, 0.0, 0.0))

    def test_halves(self):
        a = torch.tensor([[[1.0, 0.0]]])
        b = torch.tensor([[[1.0, 1.0]]])
        cos, n1, n2 = halves_stats(a, a + b)
        self.assertAlmostEqual(float(cos), 1 / math.sqrt(2), places=9)
        self.assertEqual((float(n1), round(float(n2), 9)), (1.0, round(math.sqrt(2), 9)))


class FakeOptimizer:
    def __init__(self, shapes):
        self.hi, self.lo, self._param_by_label = {}, {}, {}
        for label, shape in shapes.items():
            self._param_by_label[label] = torch.zeros(shape)
            self.hi[label], self.lo[label] = split(torch.randn(shape) * 0.02)

    def live_bank_state(self, label):
        return dict(p_slice=self.hi[label], mantissa=self.lo[label])

    def set_master(self, label, w):
        self.hi[label].copy_(split(w)[0])
        self.lo[label].copy_(split(w)[1])


class TestHooks(unittest.TestCase):
    SHAPES = dict(qk_bank=(3, 256, 4), vo_bank=(2, 4, 4), mlp_bank=(8, 4, 4), moe_bank=(80, 4, 4))

    def test_logged_and_skipped_steps(self):
        opt = FakeOptimizer(self.SHAPES)
        grads = types.SimpleNamespace(acc={opt._param_by_label[k]: torch.zeros(s) for k, s in self.SHAPES.items()})
        model = types.SimpleNamespace(moe_stat_counts=torch.ones(5, 8))
        printed = []
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "geo-stats.jsonl"
            stats = GeoStats(25, out, lambda s, console=False: printed.append(s), model, opt, grads)
            for step in (0, 1):
                stats.begin_step(step)
                if step == 0:
                    self.assertEqual(float(model.moe_stat_counts.sum()), 0.0)  # zeroed for the logged step
                    model.moe_stat_counts[0, 3] += 7
                for p in grads.acc.values():
                    p += 1.0
                stats.after_half()
                for p in grads.acc.values():
                    p += torch.randn(p.shape)
                stats.before_release()
                stats.before_update()
                for label in BANKS:
                    w = master_fp32(opt.hi[label], opt.lo[label])
                    opt.set_master(label, w * 1.01)  # a pure radial step: no rotation
                stats.after_update()
            records = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual([r["step"] for r in records], [0])  # step 1 is not a multiple of 25
        rec = records[0]
        self.assertEqual(rec["experts"][0][3], 7.0)
        self.assertEqual(set(rec["banks"]), set(BANKS) | {"qk_q", "qk_k"})
        self.assertEqual(len(rec["banks"]["moe_bank"]["theta"]), 80)
        self.assertEqual(len(rec["banks"]["qk_q"]["r"]), 3)
        self.assertTrue(all(abs(x - math.log(1.01)) < 1e-6 for x in rec["banks"]["mlp_bank"]["dlogr"]))
        self.assertTrue(all(t < 1e-3 for t in rec["banks"]["moe_bank"]["theta"]))
        self.assertEqual(len(rec["grads"]["moe_bank"]["cos"]), 80)
        self.assertTrue(printed and printed[0].startswith("GEO_STATS step 0; expert share"))

    def test_disabled(self):
        off = GeoStats.disabled()
        for hook in (lambda: off.begin_step(0), off.after_half, off.before_release, off.before_update,
                     off.after_update):
            hook()  # no attribute access on the missing model or optimizer


class TestSummary(unittest.TestCase):
    def test_numbers(self):
        records = []
        for step in (0, 75, 100):
            counts = [[10.0 * (e + 1) for e in range(8)] for _ in range(5)]
            theta = [0.0] * 80
            cos = [0.0] * 80
            dlogr = [0.0] * 80
            for k in range(5):
                for proj in (0, 1):
                    for e in range(8):
                        m = (2 * k + proj) * 8 + e
                        theta[m] = 0.001 * (8 - e)  # busier experts turn less
                        cos[m] = 0.1 * e  # and have cleaner gradients
                        dlogr[m] = G * (0.01 * (e + 1) if proj == 0 else 0.02 * (e + 1))
            heads = dict(r=[1.0, 1.0 + step / 1000, 0.0], dlogr=[0.0] * 3, theta=[0.001, 0.002, 0.0])
            records.append(dict(step=step, experts=counts,
                                banks=dict(moe_bank=dict(theta=theta, dlogr=dlogr, r=[1.0] * 80),
                                           mlp_bank=dict(theta=[0.0] * 8, dlogr=[0.0] * 8, r=[1.0] * 8),
                                           qk_bank=dict(theta=[0.0] * 3, dlogr=[0.0] * 3, r=[1.0] * 3),
                                           vo_bank=dict(theta=[0.0] * 2, dlogr=[0.0] * 2, r=[1.0] * 2),
                                           qk_q=heads, qk_k=heads),
                                grads=dict(moe_bank=dict(cos=cos))))
        text = geo_stats_summary.summarize(records)
        self.assertIn("layer 0: min 0.028 max 0.222; below 5% in 100% of steps", text)
        self.assertIn("share vs rotation angle (steps >= 64): median rank correlation up -1.00 down -1.00; "
                      "least-used / most-used up 8.00 down 8.00", text)
        self.assertIn("share vs gradient halves cosine (steps >= 64): median rank correlation up +1.00 down +1.00", text)
        self.assertIn("Q heads: rotation spread across heads, median CV 0.33, max/min 2.0", text)
        self.assertIn("correlation +1.00", text)  # down = 2 x up in every pair


G = 0.25


class TestWiring(unittest.TestCase):
    def test_sources(self):
        trainer = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        order = [trainer.index(s) for s in ("stats.begin_step(step)", "stats.after_half()", "stats.before_release()",
                                            "self.grads.release(do_adam)", "stats.before_update()",
                                            "deferred = tm.step_optimizers(step, tables, frozenset())",
                                            "stats.after_update()")]
        self.assertEqual(order, sorted(order))
        self.assertIn("if i == len(slices) // 2 - 1:", trainer)
        self.assertLess(trainer.index("Compiling model and warming up kernels"),
                        trainer.index("trainer.stats = GeoStats(rtx.GEO_STATS_EVERY"))
        moe = (ROOT / "track_1_short/model/moe.py").read_text(encoding="utf-8")
        self.assertIn('MOE_COUNT_STATS = os.environ.get("RTX_GEO_STATS", "0") == "1"', moe)
        self.assertIn("self.moe_stat_counts[k].add_(counts.to(torch.float32))", moe)

    def test_knob(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("RTX_")}
        code = "import track_1_short.portable.config as c; print(c.GEO_STATS, c.GEO_STATS_EVERY)"
        for extra, passes, text in (({}, True, "False 25"), ({"RTX_GEO_STATS": "1"}, True, "True 25"),
                                    ({"RTX_GEO_STATS": "yes"}, False, "RTX_GEO_STATS must be 0 or 1")):
            run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=dict(env, **extra), capture_output=True,
                                 text=True)
            with self.subTest(**extra):
                self.assertIn(text, run.stdout + run.stderr)
                self.assertEqual(run.returncode == 0, passes)


if __name__ == "__main__":
    unittest.main()
