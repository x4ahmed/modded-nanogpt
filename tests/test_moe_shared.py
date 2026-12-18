"""CPU checks for Phase 4 idea 2: a 256-wide shared expert on MoE layers 1/3/5/6 (RTX_MOE_SHARED=256)."""
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.test_expert_reduction import ExpertReduction  # noqa: E402  (its init_moe harness)
from track_1_short.portable.moe_shared import SHARED_LAYERS, init_shared_bank, shared_mlp  # noqa: E402

PACKAGE = ROOT / "track_1_short"


def knob(**env):
    with patch.dict(os.environ, env, clear=True), patch.dict(sys.modules):
        sys.modules.pop("track_1_short.portable.config", None)
        return runpy.run_path(str(PACKAGE / "portable/moe_shared.py"))


class MoeShared(unittest.TestCase):
    def test_knob(self):
        self.assertEqual(knob(PORTABLE="1")["MOE_SHARED"], 0)
        self.assertEqual(knob(PORTABLE="1")["SHARED_INDEX"], {})
        on = knob(PORTABLE="1", RTX_MOE_SHARED="256")
        self.assertEqual(on["MOE_SHARED"], 256)
        self.assertEqual(on["SHARED_INDEX"], {1: 0, 3: 1, 5: 2, 6: 3})
        self.assertEqual(on["proof_line"](), "RTX_MOE_SHARED hidden=256 layers=1,3,5,6")
        self.assertEqual(knob(PORTABLE="0", RTX_MOE_SHARED="256")["MOE_SHARED"], 0)
        with self.assertRaises(ValueError):
            knob(PORTABLE="1", RTX_MOE_SHARED="512")
        self.assertNotIn(8, SHARED_LAYERS)   # layer 8 keeps its own parallel dense MLP

    def test_bank_init_side_stream_and_control_draws(self):
        harness = ExpertReduction()
        torch.manual_seed(999)
        control = harness.make_layer(768)
        after_control = torch.randn(10)
        torch.manual_seed(999)
        model = harness.make_layer(768, shared=256)
        after = torch.randn(10)
        self.assertFalse(hasattr(control, "moe_shared"))
        self.assertTrue(torch.equal(after, after_control))
        self.assertTrue(torch.equal(model.moe_bank, control.moe_bank))
        self.assertTrue(torch.equal(model.moe_router, control.moe_router))
        bank = model.moe_shared.view(4, 2, 256, 16)
        self.assertEqual(model.moe_shared.reshape, (8, 256, 16))
        self.assertTrue(bool((bank[:, 1] == 0).all()))                        # c_proj starts at zero
        self.assertTrue(bool((bank[:, 0].abs() <= 0.03).all()) and float(bank[:, 0].std()) > 0.01)
        torch.manual_seed(999)
        self.assertTrue(torch.equal(init_shared_bank(256, 16, 0.03), model.moe_shared.data))
        torch.manual_seed(1000)
        self.assertFalse(torch.equal(init_shared_bank(256, 16, 0.03), model.moe_shared.data))

    def test_shared_mlp_matches_fp64_reference(self):
        g = torch.Generator().manual_seed(5)
        x = torch.randn(2, 7, 16, generator=g, dtype=torch.float64, requires_grad=True)
        up, down = torch.randn(2, 256, 16, generator=g, dtype=torch.float64, requires_grad=True)
        y = shared_mlp(x, up, down)
        ref = torch.relu(torch.einsum("btd,hd->bth", x, up)) ** 2
        ref = torch.einsum("bth,hd->btd", ref, down)
        torch.testing.assert_close(y, ref)
        for a, b in zip(torch.autograd.grad(y.sum(), (x, up, down)), torch.autograd.grad(ref.sum(), (x, up, down))):
            torch.testing.assert_close(a, b)
        # zero c_proj: the shared expert starts as a no-op on the residual, but c_proj gets a gradient
        zero = torch.zeros_like(down, requires_grad=True)
        out = shared_mlp(x, up, zero)
        self.assertTrue(bool((out == 0).all()))
        self.assertGreater(float(torch.autograd.grad(out.square().sum() + out.sum(), zero)[0].abs().sum()), 0)

    def test_forward_adds_the_shared_expert_under_the_post_lambda(self):
        gpt = (PACKAGE / "model/gpt.py").read_text()
        self.assertIn("if i in SHARED_INDEX:", gpt)
        self.assertIn("mlp_out = mlp_out + (scale(post_lambdas_mlp[i], shared_out) if fold_p is not None else shared_out)",
                      gpt)
        moe_call = gpt.index("mlp_out, aux = self._moe(i, mlp_in, moe_weights, fold_p)")
        shared_add = gpt.index("if i in SHARED_INDEX:")
        residual = gpt.index("if mu is not None:\n                x = mu[12] * x + mu[13] * mlp_out", moe_call)
        self.assertLess(moe_call, shared_add)
        self.assertLess(shared_add, residual)
        self.assertIn("if MOE_SHARED:\n            self.moe_shared.data = self.moe_shared.data.bfloat16()", gpt)

    def test_optimizer_and_tail_treat_it_like_mlp_bank(self):
        training = (PACKAGE / "training.py").read_text()
        self.assertIn('self.param_table[SHARED_LABEL] = {"optim": "anvil", "comms": "sharded", "adam_betas": None}',
                      training)
        self.assertIn('self.scatter_order.insert(self.scatter_order.index("moe_bank") + 1, SHARED_LABEL)', training)
        self.assertIn('self.work_order.insert(self.work_order.index("moe_bank") + 1, SHARED_LABEL)', training)
        anvil = (PACKAGE / "optim/anvil.py").read_text()
        self.assertIn('if label in ("mlp_bank", "moe_bank", "moe_shared"):', anvil)   # c_proj 2x lr (odd slots)
        tail = (PACKAGE / "tail_average.py").read_text()
        self.assertIn('DECONTRACTION_LABELS = ("embed", "lm_head", "mlp_bank", "qk_bank", "vo_bank", "moe_bank") + _SHARED',
                      tail)
        self.assertEqual(tail.count("+ _SHARED"), 3)
        self.assertIn("{s: BANK_BLEND - RICHARDSON_W for s in _SHARED}", tail)
        trainer = (ROOT / "train_gpt_rtx.py").read_text()
        self.assertIn("print0(moe_shared.proof_line(), console=True)", trainer)


if __name__ == "__main__":
    unittest.main()
