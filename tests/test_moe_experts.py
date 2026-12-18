"""CPU checks for Phase 4: 10 routed experts of width 896 (RTX_MOE_EXPERTS=10, RTX_MOE_HIDDEN=896).

Triton is not on the laptop: the fused router kernels are checked by source here and on the card at start-up
(check_moe_kernels at the run's expert count, plus the routefront / gate / routed-dx self-checks on first call);
their padded-lane arithmetic is checked here in torch.
"""
import os
from pathlib import Path
import re
import runpy
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.test_expert_reduction import ExpertReduction  # noqa: E402  (its init_moe harness)
from track_1_short.portable.expert_reduction import EXTRA_EXPERT_SEED_OFFSET  # noqa: E402

PACKAGE = ROOT / "track_1_short"
KERNELS = (PACKAGE / "perf/kernels/moe_mlp.py").read_text()


def config(**env):
    with patch.dict(os.environ, env, clear=True):
        ns = runpy.run_path(str(PACKAGE / "portable/config.py"))
        return ns["MOE_EXPERTS"], ns["MOE_HIDDEN"]


def fn_source(name):
    start = KERNELS.index(f"def {name}(")
    end = KERNELS.find("\n@", start)
    nxt = KERNELS.find("\ndef ", start + 1)
    return KERNELS[start:min([e for e in (end, nxt) if e > 0] or [len(KERNELS)])]


class MoeExperts(unittest.TestCase):
    def test_knob(self):
        self.assertEqual(config(PORTABLE="1"), (8, 1024))
        self.assertEqual(config(PORTABLE="1", RTX_MOE_EXPERTS="10", RTX_MOE_HIDDEN="896"), (10, 896))
        self.assertEqual(config(PORTABLE="0", RTX_MOE_EXPERTS="10"), (8, 1024))
        for bad in ("16", "4"):
            with self.assertRaises(ValueError):
                config(PORTABLE="1", RTX_MOE_EXPERTS=bad)

    def test_tile_sizes_and_sharding(self):
        for hidden, tile in [(1024, 256), (896, 128)]:
            with patch.dict(os.environ, PORTABLE="1", RTX_MOE_HIDDEN=str(hidden)):
                cfg = runpy.run_path(str(PACKAGE / "portable/config.py"))
            self.assertEqual(cfg["MOE_LRS_BLOCK_N"], tile)
            self.assertEqual(hidden % tile, 0)
        self.assertIn("BLOCK_M, BLOCK_N, BLOCK_K = 128, MOE_LRS_BLOCK_N, 128", KERNELS)
        harness = ExpertReduction()
        model = harness.make_layer(896, experts=10)
        self.assertEqual((model._moe_lo, model._moe_hi), (0, 100))
        with self.assertRaisesRegex(ValueError, "100 expert matrices"):
            harness.make_layer(896, experts=10, world_size=8)
        self.assertEqual(harness.make_layer(1024, world_size=8)._moe_hi, 10)

    def test_ten_experts_keep_the_control_draws(self):
        harness = ExpertReduction()
        torch.manual_seed(999)
        control = harness.make_layer(896)              # the 896 reduction: 8 experts
        after_control = torch.randn(10)
        torch.manual_seed(999)
        wide = harness.make_layer(896, experts=10)
        after_wide = torch.randn(10)
        self.assertTrue(torch.equal(after_control, after_wide))      # every later draw is unchanged
        c = control.moe_bank.view(5, 2, 8, 896, 16)
        w = wide.moe_bank.view(5, 2, 10, 896, 16)
        self.assertTrue(torch.equal(w[:, 0, :8], c[:, 0]))           # the control's eight up projections
        self.assertTrue(torch.equal(wide.moe_router[:, :8], control.moe_router))
        self.assertTrue(bool((w[:, 1] == 0).all()))                    # every down projection starts at zero
        extra = w[:, 0, 8:]
        self.assertTrue(bool((extra.abs() <= 0.03).all()) and float(extra.std()) > 0.01)
        self.assertFalse(torch.equal(extra, w[:, 0, :2]))
        self.assertEqual(wide.moe_router.shape, (5, 10, 16))
        self.assertEqual(wide.moe_bank.reshape, (100, 896, 16))
        self.assertEqual(wide.moe_bank_grad.shape, (100, 896, 16))
        self.assertEqual(wide.moe_bank.c_proj_matrices,
                         frozenset(k * 20 + 10 + e for k in range(5) for e in range(10)))
        # the side stream follows the run's seed
        torch.manual_seed(1000)
        other = harness.make_layer(896, experts=10).moe_bank.view(5, 2, 10, 896, 16)[:, 0, 8:]
        self.assertFalse(torch.equal(other, extra))
        self.assertEqual(EXTRA_EXPERT_SEED_OFFSET, 0x4D6F45)

    def test_fused_router_kernels_have_no_eight_left(self):
        for name in ("_finish", "_scores", "_decide", "_front_fused", "_routefront", "_dot_dx_kernel", "dot_dx"):
            body = fn_source(name)
            self.assertIsNone(re.search(r"[*%(,] 8\b|\b8 \*|, 8\)", body), (name, re.findall(r".*\b8\b.*", body)))
        self.assertIn("E = w.size(0)", fn_source("_routefront"))
        self.assertIn("route = _moe_dispatch_impl(ri, E)", KERNELS)
        self.assertIn("2 <= E <= 16", fn_source("_front_fused"))
        self.assertIn("E_PAD=EP", fn_source("_front_fused"))
        self.assertIn("p.size(1),\n        _lanes(p.size(1)),", KERNELS)
        checks = (PACKAGE / "portable/kernel_checks.py").read_text()
        self.assertIn("experts = MOE_EXPERTS", checks)

    def test_padded_lane_arithmetic_matches_the_reference(self):
        """_decide / _finish in torch: E=10 in 16 lanes, -inf / zero padding, against softmax and the router VJP."""
        g = torch.Generator().manual_seed(3)
        n, E, EP = 256, 10, 16
        scores = torch.randn(n, E, generator=g)
        a = torch.full((n, EP), float("-inf"))
        a[:, :E] = scores
        e = torch.exp(a - a.max(1, keepdim=True).values)
        p = e / e.sum(1, keepdim=True)
        gate = p.max(1).values
        j = torch.arange(EP)
        idx = torch.where(p == gate[:, None], j, EP).min(1).values
        ref = torch.softmax(scores, -1)
        torch.testing.assert_close(p[:, :E], ref)
        self.assertTrue(bool((p[:, E:] == 0).all()))
        self.assertTrue(torch.equal(idx, ref.max(-1).indices))
        counts = (idx[:, None] == j).sum(0)
        self.assertEqual(int(counts[E:].sum()), 0)
        # _finish: dl = p * (g - sum(p * g)), g = dprobs + one-hot(ds * post); padded lanes are 0 and stay out
        dp = torch.randn(n, E, generator=g)
        ds, post = torch.randn(n, generator=g), 0.7
        gpad = torch.zeros(n, EP)
        gpad[:, :E] = dp
        gpad = gpad + torch.where(idx[:, None] == j, (ds * post)[:, None], 0.0)
        dl = p * (gpad - (p * gpad).sum(1, keepdim=True))
        a2 = dp.scatter_add(1, idx[:, None], (ds * post)[:, None])        # moe_mlp.router(), the reference
        torch.testing.assert_close(dl[:, :E], ref * (a2 - (ref * a2).sum(-1, keepdim=True)))
        self.assertTrue(bool((dl[:, E:] == 0).all()))


if __name__ == "__main__":
    unittest.main()
