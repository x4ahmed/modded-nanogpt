"""CPU checks for Phase 4 idea 3: the decayed MoE load-balancing weight (RTX_MOE_AUX_END)."""
import ast
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACKAGE = ROOT / "track_1_short"
FULL_STEPS = 1049


def knob(**env):
    with patch.dict(os.environ, env, clear=True), patch.dict(sys.modules):
        sys.modules.pop("track_1_short.portable.config", None)   # re-read PORTABLE from this environment
        return runpy.run_path(str(PACKAGE / "portable/moe_aux.py"))


class MoeAuxDecay(unittest.TestCase):
    def test_unset_or_off_port_is_the_control(self):
        self.assertIsNone(knob(PORTABLE="1")["MOE_AUX_END"])
        self.assertIsNone(knob(PORTABLE="0", RTX_MOE_AUX_END="0")["MOE_AUX_END"])
        self.assertEqual(knob(PORTABLE="1", RTX_MOE_AUX_END="0")["MOE_AUX_END"], 0.0)
        for bad in ("-0.001", "0.02"):
            with self.assertRaises(ValueError):
                knob(PORTABLE="1", RTX_MOE_AUX_END=bad)

    def test_linear_schedule_endpoints_and_monotone(self):
        ns = knob(PORTABLE="1", RTX_MOE_AUX_END="0")
        w = [ns["aux_weight"](s, FULL_STEPS) for s in range(FULL_STEPS)]
        self.assertEqual(w[0], 0.01)
        self.assertAlmostEqual(w[-1], 0.0, places=15)
        self.assertAlmostEqual(w[524], 0.005, places=12)
        self.assertTrue(all(a > b for a, b in zip(w, w[1:])))
        self.assertEqual(ns["proof_line"](), "RTX_MOE_AUX start=0.01 end=0 schedule=linear")
        half = knob(PORTABLE="1", RTX_MOE_AUX_END="0.001")
        self.assertAlmostEqual(half["aux_weight"](FULL_STEPS - 1, FULL_STEPS), 0.001, places=15)
        with self.assertRaises(AssertionError):
            ns["aux_weight"](FULL_STEPS, FULL_STEPS)

    def test_control_path_keeps_the_python_constant(self):
        gpt = (PACKAGE / "model/gpt.py").read_text()
        self.assertIn("aux_w = MOE_AUX if MOE_AUX_END is None else self._moe_aux_weight", gpt)
        self.assertIn("loss_per_token = loss_per_token + aux_w * moe_aux", gpt)

    def test_buffer_only_when_the_knob_is_set_and_no_rng_draw(self):
        source = (PACKAGE / "model/moe.py").read_text()
        init = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "init_moe")
        for end in (None, 0.0):
            ns = dict(torch=torch, nn=torch.nn, MOE_HIDDEN=1024, MOE_EXPERTS=8, MOE_LAYERS=(1, 3, 5, 6, 8), MOE_AUX=0.01,
                      MOE_AUX_END=end, quantize_weights_dual_ntiles=lambda h, d: h // 128)
            exec(compile(ast.Module([init], []), "moe", "exec"), ns)
            model = torch.nn.Module()
            model.device, model.world_size = "cpu", 1
            torch.manual_seed(999)
            ns["init_moe"](model, 16, 0, 0.125, 0.03)
            after = torch.randn(4)
            if end is None:
                self.assertFalse(hasattr(model, "_moe_aux_weight"))
                reference = after
            else:
                self.assertEqual(model._moe_aux_weight, torch.tensor(0.01))  # the fp32 the control multiplies by
                self.assertEqual(model._moe_aux_weight.dtype, torch.float32)
                self.assertNotIn("_moe_aux_weight", model.state_dict())
                self.assertTrue(torch.equal(after, reference))

    def test_trainer_fills_the_weight_each_step_and_prints_proof(self):
        trainer = (ROOT / "train_gpt_rtx.py").read_text()
        self.assertIn("self.uncompiled._moe_aux_weight.fill_(moe_aux.aux_weight(step, tm.schedule.total_steps))",
                      trainer)
        fill = trainer.index("_moe_aux_weight.fill_")
        self.assertLess(fill, trainer.index("for batch in batches:", fill))
        self.assertIn("print0(moe_aux.proof_line(), console=True)", trainer)


if __name__ == "__main__":
    unittest.main()
