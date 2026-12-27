"""CPU tests of the projection value gate. The 5090 smoke also checks it compiled, in bf16 (check_value_gate.py)."""
import ast
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from track_1_short.portable import value_gate as vg

LAYERS = (0, 1, 2, 3, 5, 8, 10)
V_DIMS = (128, 64, 128, 128, 128, 64, 128)


def make_model():
    model = torch.nn.Module()
    model.device, model.num_heads = "cpu", 6
    return model


def reference(v, w, b):
    d = v.size(-1)
    g = torch.sigmoid((v * w[:, :d]).sum(-1) + b)
    return g[..., None] * v


class ValueGateTests(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(2609)

    def test_flag_is_opt_in_portable_only(self):
        def enabled(**env):
            with patch.dict(os.environ, env, clear=True):
                return runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))["VALUE_GATE"]
        self.assertFalse(enabled(PORTABLE="1"))
        self.assertFalse(enabled(RTX_VALUE_GATE="1"))
        self.assertTrue(enabled(PORTABLE="1", RTX_VALUE_GATE="1"))
        with self.assertRaises(ValueError):
            enabled(PORTABLE="1", RTX_VALUE_GATE="true")

    def test_init_is_paper_and_draws_no_rng(self):
        model = make_model()
        before = torch.random.get_rng_state()
        vg.init_gate(model, LAYERS, V_DIMS)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(model.value_gate_w.shape, (7, 6, 128))
        self.assertEqual(model.value_gate_b.shape, (7, 6))
        self.assertEqual(model.value_gate_w.count_nonzero(), 0)
        self.assertTrue((model.value_gate_b == 4).all())
        self.assertEqual(vg.used_params(model), 4650)  # 6 x (64 + 1) x 2 + 6 x (128 + 1) x 5
        v = torch.randn(1, 9, 6, 64, generator=self.gen)
        out = vg.apply(v, model.value_gate_w[1], model.value_gate_b[1])
        torch.testing.assert_close(out, torch.sigmoid(torch.tensor(4.0)) * v)

    def test_matches_fp64_values_and_gradients(self):
        for d in (64, 128):
            for lead in ((1,), ()):
                v = torch.randn(*lead, 13, 6, d, generator=self.gen, requires_grad=True)
                w = (0.2 * torch.randn(6, 128, generator=self.gen)).requires_grad_()
                b = torch.randn(6, generator=self.gen).requires_grad_()
                out = vg.apply(v, w, b)
                vd, wd, bd = [t.detach().double().requires_grad_() for t in (v, w, b)]
                ref = reference(vd, wd, bd)
                torch.testing.assert_close(out.double(), ref, atol=1e-6, rtol=1e-5)
                dy = torch.randn(out.shape, generator=self.gen)
                got = torch.autograd.grad(out, (v, w, b), dy)
                want = torch.autograd.grad(ref, (vd, wd, bd), dy.double())
                for observed, target in zip(got, want):
                    torch.testing.assert_close(observed.double(), target, atol=1e-5, rtol=1e-5)
                # Half-width layers never touch the bank's upper 64 channels.
                if d == 64:
                    self.assertEqual(got[1][:, 64:].count_nonzero(), 0)

    def test_bf16_input_keeps_dtype(self):
        v = torch.randn(1, 8, 6, 64, generator=self.gen).bfloat16()
        out = vg.apply(v, torch.randn(6, 128, generator=self.gen), torch.zeros(6))
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_gate_is_per_token_and_per_head(self):
        v = torch.randn(1, 10, 6, 128, generator=self.gen)
        w, b = torch.zeros(6, 128), torch.full((6,), 4.0)
        w[2, 5] = 3.0
        out = vg.apply(v, w, b)
        base = torch.sigmoid(torch.tensor(4.0)) * v
        changed = ~torch.isclose(out, base).all(-1)[0]  # [T, H]
        self.assertEqual(changed.any(0).nonzero().flatten().tolist(), [2])
        # Each source token's gate reads only its own value: later tokens cannot change earlier outputs.
        later = v.clone()
        later[:, 6:] *= -3
        torch.testing.assert_close(vg.apply(later, w, b)[:, :6], out[:, :6], rtol=0, atol=0)

    def test_learned_check(self):
        model = make_model()
        vg.init_gate(model, LAYERS, V_DIMS)
        lines = []
        with self.assertRaisesRegex(RuntimeError, "Inactive"):
            vg.check_learned_gate(model, lambda s, console=False: lines.append(s))
        with torch.no_grad():
            model.value_gate_w[:, :, :64] = 0.01
            model.value_gate_b -= 0.1
            model.value_gate_w[1, 0, 100] = 0  # unused channels stay out of the check
        vg.check_learned_gate(model, lambda s, console=False: lines.append(s))
        self.assertEqual(lines[-1], "VALUE_GATE_CHECK learned=1 active_layers=0,1,2,3,5,8,10")
        with torch.no_grad():
            model.value_gate_w[5, :, :64] = 0  # layer 8 never learned
        with self.assertRaisesRegex(RuntimeError, "Inactive"):
            vg.check_learned_gate(model, lambda s, console=False: None)

    def test_wiring(self):
        package = ROOT / "track_1_short"
        attention = (package / "model/attention.py").read_text(encoding="utf-8")
        gate = attention.index("v = value_gate.apply(v, attn_args.value_gate_w, attn_args.value_gate_b)")
        # After both projection paths, before the value embedding is added and the paired reshape.
        self.assertLess(attention.index("v = v.view(B, T, H, self.v_dim)"), gate)
        self.assertLess(gate, attention.index("aux_v = aux_v.view(*lead, T, H, self.head_dim)"))
        self.assertLess(gate, attention.index("v = v.reshape(*lead, T * 2, H // 2, self.v_dim)"))
        self.assertEqual(attention.count("value_gate.apply("), 1)
        gpt = (package / "model/gpt.py").read_text(encoding="utf-8")
        self.assertIn("value_gate.init_gate(self, ATTN_LAYERS, [self.attn_v_dim(layer) for layer in ATTN_LAYERS])", gpt)
        self.assertIn("value_gate_w=value_gates[i][0],", gpt)
        self.assertIn("value_gate_b=value_gates[i][1],", gpt)
        # Created after CPLM: every other parameter keeps the control's init and order.
        self.assertLess(gpt.index("self.init_cplm(model_dim)\n"), gpt.index("value_gate.init_gate("))
        trainer = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        self.assertIn('f"RTX_VALUE_GATE layers={layers} heads={model.num_heads} params=', trainer)
        self.assertIn("if last_step and full_run and rtx.VALUE_GATE:", trainer)

    def test_optimizer_registration(self):
        source = ast.parse((ROOT / "track_1_short/training.py").read_text(encoding="utf-8"))
        block = next(n for n in ast.walk(source) if isinstance(n, ast.If)
                     and "value_gate_w" in ast.unparse(n.test))
        code = compile(ast.Module([block], []), "training.py", "exec")
        ssmax = {"optim": "adam", "comms": "replicated", "wd_mul": 0.0}
        tm = SimpleNamespace(param_table={"ssmax_scale": ssmax}, scatter_order=[], work_order=[])
        model = make_model()
        exec(code, {"model": model, "self": tm})
        self.assertEqual(tm.scatter_order, [])
        vg.init_gate(model, LAYERS, V_DIMS)
        exec(code, {"model": model, "self": tm})
        self.assertEqual(tm.scatter_order, list(vg.LABELS))
        self.assertEqual(tm.work_order, tm.scatter_order)
        for key in vg.LABELS:
            self.assertEqual(tm.param_table[key], ssmax)
            self.assertEqual(tm.param_table[key]["wd_mul"], 0.0)


if __name__ == "__main__":
    unittest.main()
