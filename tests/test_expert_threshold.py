"""Independent dense oracle and experiment controls for the layer-8 threshold variant."""
import os
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

import torch

from track_1_short.portable import expert_threshold as et

ROOT = Path(__file__).resolve().parents[1]


class ExpertThresholdTests(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Module()
        et.init_state(self.model)
        self.scores = torch.randn(128, 8, generator=torch.Generator().manual_seed(7), dtype=torch.double)

    def test_capacity_and_gradients(self):
        for warm in (True, False):
            with self.subTest(warm=warm):
                scores = self.scores.clone().requires_grad_()
                cutoff = torch.linspace(-5, 5, 8)
                src, dest, gate, obs, count, raw = et.training_routes(scores, cutoff, torch.tensor(warm))
                ref = torch.zeros_like(scores, dtype=torch.bool)
                for e in range(8):
                    order = sorted(range(128), key=lambda t: -self.scores[t, e].item())
                    n = sum(self.scores[t, e].item() > cutoff[e].item() for t in order)
                    self.assertEqual(raw[e], n)
                    selected = 16 if warm else min(24, max(8, n))
                    ref[order[:selected], e] = True
                    self.assertEqual(obs[e], scores[order[15], e])
                self.assertFalse(obs.requires_grad)
                torch.testing.assert_close(dest.T >= 0, ref)
                torch.testing.assert_close(count, ref.sum(0))
                valid = src < 128
                self.assertFalse(gate[~valid].any())
                self.assertEqual(valid.sum(), ref.sum())
                torch.testing.assert_close(src[dest[dest >= 0].long()], ref.T.nonzero()[:, 1].int())
                # Nontrivial input, expert slope and post gradients, including repeated tokens.
                x = torch.linspace(-1., 1., 128, dtype=torch.double, requires_grad=True)
                w = torch.arange(1., 9., dtype=torch.double, requires_grad=True)
                post = torch.tensor(.7, dtype=torch.double, requires_grad=True)
                packed = x[src[valid].long()] * w.repeat_interleave(24)[valid] * gate[valid] * post
                y = x.new_zeros(128).index_add(0, src[valid].long(), packed)
                expected = x * post * (ref * scores.sigmoid() * w).sum(1)
                torch.testing.assert_close(y, expected)
                inputs = (scores, x, w, post)
                torch.testing.assert_close(torch.autograd.grad(y.square().sum(), inputs),
                                           torch.autograd.grad(expected.square().sum(), inputs))

    def test_validation_is_strict_uncapped_and_prefix_invariant(self):
        x = torch.ones(128, 8)
        x[0] = 0
        cutoff = torch.zeros(8)
        mask = et.eval_routes(x, cutoff)
        self.assertFalse(mask[0].any())
        self.assertTrue(mask[1:].all())
        x[32:] *= -100
        torch.testing.assert_close(et.eval_routes(x, cutoff)[:32], mask[:32])
        torch.testing.assert_close(et.eval_routes(x[:32], cutoff), mask[:32])

    def test_ema_and_reset(self):
        m = self.model
        snapshot = {k: v.clone() for k, v in m.state_dict().items()}
        means = []
        for step in (0, 1):
            m.et_warm.fill_(step == 0)
            for i in range(2):
                _, dest, _, obs, count, raw = et.training_routes(
                    self.scores.float() + step + i, m.et_cutoff, m.et_warm)
                et.record(m, dest, obs, count, raw)
                if i == 0:
                    means.append(obs + .5)
            et.finish_step(m, 2)
            self.assertFalse(m.et_sum.any())
            expected = means[0] if not step else (et.DECAY * means[0] + means[1]) / (1 + et.DECAY)
            torch.testing.assert_close(m.et_cutoff, expected)
        lines = []
        et.report(m, lambda s, **kw: lines.append(s))
        self.assertIn("phase=warmup tokens=256 avg_experts=1.00000", lines[1])
        self.assertIn("phase=threshold tokens=256", lines[2])
        m.load_state_dict(snapshot)
        self.assertFalse(m.et_stats.any() or m.et_cutoff.any() or m.et_mass.any())

    def test_opt_in_and_control_isolation(self):
        pair = runpy.run_path(str(ROOT / "tools/run_pair.py"))
        with patch.dict(os.environ, {"RTX_ET": "1", "PORTABLE": "1"}):
            self.assertTrue(runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))["ET"])
            clean = pair["run_env"](999)
            self.assertNotIn("RTX_ET", clean)
            proof = pair["proof_lines"](clean | {"RTX_ET": "1"})
            self.assertIn(f"RTX_ET layer=8 target=1 warm={et.WARM_STEPS} beta={et.DECAY} capacity=0.5 gate=sigmoid", proof)
            del os.environ["RTX_ET"]
            self.assertFalse(runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))["ET"])
