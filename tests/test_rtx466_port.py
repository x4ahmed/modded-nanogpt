"""CPU checks for the #466 port (upstream PR #466, Geo in ANVIL, on the #464 port): the fp64 Geo reference, #466's
gain schedule, the 1,463-step schedule and the port's wiring. The Triton kernels run on the GPU: tests/check_geo.py."""
import ast
import math
import os
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key, value in dict(PORTABLE="1", TAPER_BATCH_UNITS="20", SPEC_LARGE="1", SPEC_SMALL="1", FILTER_POWER="1024",
                       FILTER_BANKS="vo_bank").items():
    os.environ.setdefault(key, value)

from track_1_short.portable.geo_reference import geo_reference, writer_slot  # noqa: E402

TRAINING = (ROOT / "track_1_short/training.py").read_text(encoding="utf-8")


def function(source, name, **globals_):
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(globals_)
    exec(compile(ast.Module([fn], []), name, "exec"), namespace)
    return namespace[name]


def angle(x, y):
    return math.acos(float((x * y).sum() / (x.norm() * y.norm())))


class TestReference(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(4, 64, 32, generator=g, dtype=torch.float64)
        self.p = self.w * 1.1 + 0.05 * torch.randn(4, 64, 32, generator=g, dtype=torch.float64)

    def test_unit_gains_keep_the_proposal(self):
        torch.testing.assert_close(geo_reference(self.w, self.p, (1, 1, 1, 1), 1), self.p)

    def test_radius_angle_and_direction(self):
        out = geo_reference(self.w, self.p, (0.0, 0.5, 0.25, 0.7), 1)
        for m in range(4):
            W, P, O = self.w[m], self.p[m], out[m]
            g, a = ((0.0, 0.5), (0.25, 0.7))[m % 2]
            r, z = W.norm(), P.norm()
            self.assertAlmostEqual(float(O.norm()), float(r ** (1 - g) * z ** g), places=9)
            self.assertAlmostEqual(angle(W, O), a * angle(W, P), places=9)
            # The new tangent keeps the proposal's tangent direction.
            tangent = lambda X: X - (X * W).sum() / (W * W).sum() * W
            self.assertAlmostEqual(angle(tangent(O), tangent(P)), 0.0, places=6)

    def test_writer_slots(self):
        self.assertEqual([writer_slot(m, 8, 1) for m in range(8)], [0, 1] * 4)  # dense up/down alternate
        self.assertEqual([writer_slot(m, 80, 8) for m in (0, 7, 8, 15, 16)], [0, 0, 1, 1, 0])  # MoE [layer, proj, expert]
        # The record's shard of rank 3 (10 MoE matrices) continues the same pattern.
        self.assertEqual([writer_slot(m, 10, 8, rank=3) for m in range(10)],
                         [writer_slot(30 + m, 80, 8) for m in range(10)])


class TestSchedule(unittest.TestCase):
    def test_gains_as_in_466(self):
        geo_schedule = function(TRAINING, "geo_schedule", GEO_RADIAL=(0.25, 0.25))  # #466's pair (knob off)
        total = 1463
        self.assertEqual(round(0.61 * total), 892)
        expected = {0: ((0.25, 0.7, 1.0, 1.0), 1.15), 63: ((0.25, 0.7, 1.0, 1.0), 1.15),
                    64: ((0.25, 0.7, 0.25, 0.7), 1.15), 891: ((0.25, 0.7, 0.25, 0.7), 1.15),
                    892: ((0.25, 0.625, 0.25, 0.625), 1.075), 1462: ((0.25, 0.625, 0.25, 0.625), 1.075)}
        for step, value in expected.items():
            self.assertEqual(geo_schedule(step, total), value, step)

    def test_1463_steps(self):
        # 1,423 scheduled (run_rtx.sh's default here) + growth + extension; passed in, since other test modules fix
        # NUM_SCHEDULED_ITERATIONS before the config is imported.
        from track_1_short.config import (LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, WS_POST_YARN_EXT,
                                          Hyperparameters)
        from track_1_short.schedule import TrainingSchedule
        hp = Hyperparameters()
        s = TrainingSchedule(TRAINING_STAGES, 1423, hp.num_extension_iterations, device="cpu",
                             cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE,
                             ws_post_yarn_ext=WS_POST_YARN_EXT)
        self.assertEqual(s.total_steps, 1463)


class TestWiring(unittest.TestCase):
    def test_sources(self):
        self.assertIn("self.optimizer.geo_gains, matrix_lr_gain = geo_schedule(step, self.schedule.total_steps)",
                      TRAINING)
        self.assertIn("GEO_RADIAL = (0.25, 0.25)\n", TRAINING)  # #466's radial gains unless RTX_GEO_RADIUS is set
        geo = (ROOT / "track_1_short/optim/geo.py").read_text(encoding="utf-8")
        self.assertIn("assert count in ((10, 80) if experts == 8 else (1, 8)), count", geo)
        self.assertIn('NUM_SCHEDULED_ITERATIONS="${NUM_SCHEDULED_ITERATIONS:-1423}"',
                      (ROOT / "run_rtx.sh").read_text(encoding="utf-8"))
        self.assertIn('NUM_SCHEDULED_ITERATIONS="1423"', (ROOT / "tests/check_rtx5090.py").read_text(encoding="utf-8"))
        trainer = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        self.assertIn('print0(f"GEO run (#466) gains [reader r, reader a, writer r, writer a]', trainer)


if __name__ == "__main__":
    unittest.main()
