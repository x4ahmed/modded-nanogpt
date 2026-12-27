"""CPU tests of the progressive residual warmup schedule and its wiring."""
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from track_1_short.portable import prores

NO_ATTN, NO_MLP, N = (4, 6, 7, 9), (7, 9), 11
ACTIVE = (0, 1, 2, 3, 4, 5, 6, 8, 10)


def table(steps, shape="linear", branches="both"):
    return prores.alpha_table(steps, shape, branches, NO_ATTN, NO_MLP, N)


class ProResTests(unittest.TestCase):
    def test_config_knobs(self):
        def cfg(**env):
            with patch.dict(os.environ, env, clear=True):
                return runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))
        self.assertFalse(cfg(PORTABLE="1")["PRORES"])
        self.assertFalse(cfg(RTX_PRORES_STEPS="126")["PRORES"])
        c = cfg(PORTABLE="1", RTX_PRORES_STEPS="126", RTX_PRORES_SHAPE="equal", RTX_PRORES_BRANCHES="attn")
        self.assertTrue(c["PRORES"])
        self.assertEqual((c["PRORES_STEPS"], c["PRORES_SHAPE"], c["PRORES_BRANCHES"]), (126, "equal", "attn"))
        for bad in (dict(RTX_PRORES_STEPS="-1"), dict(RTX_PRORES_STEPS="126", RTX_PRORES_SHAPE="sqrt"),
                    dict(RTX_PRORES_STEPS="126", RTX_PRORES_BRANCHES="all"), dict(RTX_PRORES_SHAPE="equal")):
            with self.assertRaises(ValueError):
                cfg(PORTABLE="1", **bad)

    def test_ranks_skip_empty_layers(self):
        self.assertEqual(prores.ranks(NO_ATTN, NO_MLP, N), {l: r + 1 for r, l in enumerate(ACTIVE)})

    def test_linear_matches_paper_formula(self):
        W = 126
        t = table(W)
        self.assertEqual(t.shape, (W + 1, N, 2))
        for step in (0, 1, 13, 50, 125, 126):
            for layer, rank in zip(ACTIVE, range(1, 10)):
                want = min((step + 1) * 9 / (W * rank), 1.0) if step < W else 1.0
                for branch, absent in ((0, NO_ATTN), (1, NO_MLP)):
                    expect = 1.0 if layer in absent else want
                    self.assertAlmostEqual(t[step, layer, branch].item(), expect, places=6)
        # Depth order: rank r reaches 1 at step ceil(W r / 9) - 1; the deepest exactly at the end.
        self.assertLess(t[W - 2, 10, 1].item(), 1.0)
        self.assertEqual(t[W - 1, 10, 1].item(), 1.0)
        self.assertTrue((t[:, 0, :] [W // 9 - 1:] == 1).all())
        # Monotone in time, decreasing with depth, positive from the first update.
        self.assertTrue((t[1:] >= t[:-1]).all())
        self.assertGreater(t[0].min().item(), 0)
        live = [t[0, l, 1].item() for l in ACTIVE]
        self.assertEqual(live, sorted(live, reverse=True))

    def test_equal_and_branch_selection(self):
        e = table(126, "equal")
        for layer in ACTIVE:
            self.assertAlmostEqual(e[9, layer, 1].item(), 10 / 126, places=6)
        a, m = table(126, branches="attn"), table(126, branches="mlp")
        self.assertTrue((a[:, :, 1] == 1).all() and (a[:5, 0, 0] < 1).all())
        self.assertTrue((m[:, :, 0] == 1).all() and (m[:5, 0, 1] < 1).all())
        for t in (e, a, m, table(32)):
            self.assertTrue((t[-1] == 1).all())
            self.assertTrue((t[:, [7, 9], :] == 1).all())  # empty layers never change

    def test_set_step_is_in_place_and_clamped(self):
        model = torch.nn.Module()
        model.num_layers, model.device = N, "cpu"
        prores.init_schedule(model, 32, "linear", "both", NO_ATTN, NO_MLP)
        buf = model._prores_alpha
        ptr = buf.data_ptr()
        for step in (0, 5, 31, 32, 900):
            prores.set_step(model, step)
            self.assertEqual(model._prores_alpha.data_ptr(), ptr)
            torch.testing.assert_close(buf, table(32)[min(step, 32)], rtol=0, atol=0)
        self.assertNotIn("_prores_alpha", model.state_dict())  # the reset's load_state_dict leaves it alone
        lines = []
        prores.check_final(model, lambda s, console=False: lines.append(s))
        self.assertEqual(lines, ["PRORES_CHECK final_alpha=1 ramp_end_step=32"])
        prores.set_step(model, 3)
        with self.assertRaisesRegex(RuntimeError, "not 1"):
            prores.check_final(model, print)
        self.assertEqual(prores.startup_line(model),
                         "RTX_PRORES steps=32 shape=linear branches=both layers=0,1,2,3,4,5,6,8,10 depth=9")

    def test_effective_post_lambda_is_exact_at_alpha_one(self):
        p = torch.rand(N, 2) + 0.5
        ones = torch.ones(N, 2)
        self.assertTrue(torch.equal((p * ones).bfloat16(), p.bfloat16()))

    def test_wiring(self):
        gpt = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
        self.assertIn("post = self.post_lambdas * self._prores_alpha if portable_config.PRORES else self.post_lambdas", gpt)
        self.assertIn("post_lambdas_attn = post[:, 0].bfloat16().unbind(0)", gpt)
        self.assertIn("post_lambdas_mlp  = post[:, 1].bfloat16().unbind(0)", gpt)
        self.assertEqual(gpt.count("self.post_lambdas[:, 0]"), 0)
        # The fp8 fold of the MLP post-lambda uses the same alpha, and so do the MUDD layer's branches.
        self.assertIn("self.post_lambdas[:, 1] * self._prores_alpha[:, 1] if portable_config.PRORES", gpt)
        self.assertIn("self._prores_alpha[i, 0].bfloat16() if portable_config.PRORES else None", gpt)
        self.assertIn("mlp_out = mlp_out * self._prores_alpha[i, 1].to(mlp_out.dtype)", gpt)
        trainer = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        # alpha for step t + 1 is set before the refresh at the end of step t, and step 0's after the reset.
        set_next = trainer.index("prores.set_step(self.uncompiled, step + 1)")
        self.assertLess(set_next, trainer.index("self.uncompiled.quantize_attn_fp8()"))
        self.assertLess(trainer.index("prores.set_step(uncompiled, 0)"), trainer.index("uncompiled.quantize_mlp_fp8(refresh_lm=True)\n    uncompiled.quantize_moe_full()"))
        self.assertIn("if last_step and full_run and rtx.PRORES:", trainer)


if __name__ == "__main__":
    unittest.main()
