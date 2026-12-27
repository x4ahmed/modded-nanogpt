"""Kernel profile hook (portable/profile_window.py) and tools/profile_compare.py, on CPU without a GPU."""
import contextlib
import importlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from track_1_short.portable import profile_window as pw  # noqa: E402
import profile_compare  # noqa: E402


class ProfileWindowTest(unittest.TestCase):
    def test_parse_steps(self):
        self.assertIsNone(pw.parse_steps(""))
        self.assertEqual(pw.parse_steps("200:210"), (200, 210))
        for bad in ("210:200", "5:5", "-1:3"):
            with self.assertRaises(ValueError):
                pw.parse_steps(bad)

    def test_inductor_numbers_are_stripped(self):
        self.assertEqual(pw.kernel_group("triton_poi_fused_add_mul_17"), "triton_poi_fused_add_mul")
        self.assertEqual(pw.kernel_group("triton_red_fused_sum_3"), "triton_red_fused_sum")
        self.assertEqual(pw.kernel_group("sm90_xmma_gemm_bf16_128x128"), "sm90_xmma_gemm_bf16_128x128")
        s = pw.summarize([("triton_poi_fused_add_1", 2.0), ("triton_poi_fused_add_4", 3.0), ("gemm", 10.0)])
        self.assertEqual(s, {"triton_poi_fused_add": {"calls": 2, "us": 5.0}, "gemm": {"calls": 1, "us": 10.0}})

    def test_off_by_default_and_short_runs_only(self):
        w = pw.ProfileWindow("", "", None, print)
        w.before_step(0)
        w.after_step(0, 8)          # off: no profiler, nothing touches CUDA
        self.assertIsNone(w.prof)
        with self.assertRaises(ValueError):
            pw.ProfileWindow("200:210", "", None, print)   # a full timed run
        with self.assertRaises(ValueError):
            pw.ProfileWindow("200:210", "", 205, print)    # window past the run's end

    def test_config_and_trainer_wiring(self):
        with mock.patch.dict(os.environ, {"RTX_PROFILE_STEPS": "200:210", "RTX_PROFILE_OUT": "logs/p.json"}):
            from track_1_short.portable import config
            cfg = importlib.reload(config)
            self.assertEqual((cfg.PROFILE_STEPS, cfg.PROFILE_OUT), ("200:210", "logs/p.json"))
        importlib.reload(config)
        src = (ROOT / "train_gpt_rtx.py").read_text()
        self.assertIn("ProfileWindow(rtx.PROFILE_STEPS, rtx.PROFILE_OUT, rtx.MAX_STEPS, print0)", src)
        loop = src[src.index("profile_window = ProfileWindow("):]   # the timed loop, not the warmup
        self.assertLess(loop.index("profile_window.before_step(step)"), loop.index("trainer.train_step("))
        self.assertLess(loop.index("trainer.train_step("), loop.index("profile_window.after_step(step"))


class ProfileCompareTest(unittest.TestCase):
    def test_compare(self):
        control = dict(steps=[200, 210], microbatches=80, wall_ms=3200.0, chorus="off",
                       kernels={"gemm": {"calls": 800, "us": 80000.0},
                                "triton_poi_fused_mul": {"calls": 160, "us": 8000.0}})
        candidate = dict(steps=[200, 210], microbatches=80, wall_ms=3328.0, chorus="proj",
                         kernels={"gemm": {"calls": 960, "us": 96000.0},
                                  "triton_poi_fused_add_cat_mul_sigmoid": {"calls": 160, "us": 4000.0}})
        rows = {r["name"]: r for r in profile_compare.compare(control, candidate)}
        self.assertEqual(rows["gemm"]["kind"], "both")
        self.assertAlmostEqual(rows["gemm"]["delta_ms"], 0.2)
        self.assertEqual(rows["triton_poi_fused_mul"]["kind"], "gone")
        self.assertEqual(rows["triton_poi_fused_add_cat_mul_sigmoid"]["kind"], "new")
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp, "c.json"), Path(tmp, "d.json")
            a.write_text(json.dumps(control)); b.write_text(json.dumps(candidate))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                profile_compare.main([str(a), str(b)])
        text = out.getvalue()
        self.assertIn("kernel ms/microbatch: control 1.100, candidate 1.250, delta +0.150", text)
        self.assertIn("wall ms/microbatch:   control 40.000, candidate 41.600, delta +1.600", text)
        self.assertRegex(text, re.compile(r"^\| gemm \| both \| 1\.0000 \| 1\.2000 \| \+0\.2000 \| 10\.0 -> 12\.0 \|$", re.M))


if __name__ == "__main__":
    unittest.main()
