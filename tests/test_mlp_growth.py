"""Test the schedule and production argument packing without importing Triton."""
import ast
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from track_1_short.portable.mlp_growth import prepare, width

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "track_1_short/model/gpt.py"


def method(path, name, **scope):
    node = next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def model_stub(device="cpu"):
    h = 2816
    m = SimpleNamespace(mlp_hdim=h, mlp_bank_grad=torch.ones(5, 2, h, 8, device=device))
    for op in ("up", "down"):
        weights = torch.randn(5, h, 8, dtype=torch.float64, device=device)
        col = weights.mT.contiguous().mT
        if op == "up":
            m._mlp_up_f8, m._mlp_up_f8_col = weights, col
        else:
            m._mlp_down_f8_row, m._mlp_down_f8 = weights, col
    for name in ("up_dequant", "down_scales", "post_scales", "post_amax", "dq_bwd", "x_scale", "up_scales",
                 "grad_scale", "dpre_scales", "dpre_amax", "down_scales_folded", "dq_bwd_folded"):
        setattr(m, "_mlp_" + name, torch.ones(5, device=device))
    return m


class Growth(unittest.TestCase):
    def test_schedule_and_config(self):
        def read(**env):
            with patch.dict(os.environ, env, clear=True):
                return runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))["MLP_GROWTH"]
        self.assertFalse(read(PORTABLE="1"))
        self.assertFalse(read(PORTABLE="0", RTX_MLP_GROWTH="1"))
        self.assertTrue(read(PORTABLE="1", RTX_MLP_GROWTH="1"))
        with self.assertRaises(ValueError):
            read(PORTABLE="1", RTX_MLP_GROWTH="3")
        self.assertEqual(list(map(width, range(1049))), [2048] * 595 + [2816] * 454)
        self.assertIn("mlp_growth.prepare(self.uncompiled, step)", (ROOT / "train_gpt_rtx.py").read_text())

    def test_packed_operands_match_masked_fp64_forward_and_gradient(self):
        torch.manual_seed(13)
        m = model_stub()
        pack = method(MODEL, "_mlp_fp8_args", MLP_GRAD_IN_PLACE=True)
        for step, h in ((0, 2048), (594, 2048), (595, 2816), (1048, 2816)):
            prepare(m, step)
            self.assertEqual(m.active_mlp, h)
            for slot in range(5):
                x = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
                w1, w2 = m._mlp_up_f8[slot], m._mlp_down_f8_row[slot]
                fold = torch.tensor(0.9) if slot != 3 else None
                args = pack(m, slot, w1, (x, x.T), fold)
                self.assertIs(args[-2], m.mlp_bank_grad)
                self.assertEqual(args[-1], slot)
                self.assertTrue(args[3].T.is_contiguous() and args[11].T.is_contiguous())
                self.assertTrue(torch.equal(args[11], args[0]))
                self.assertTrue(torch.equal(args[7], args[3]))
                f = (x @ args[0].T).relu().square() @ args[3]
                mask = torch.arange(2816) < h
                ref = ((x @ w1.T).relu().square() * mask) @ w2
                torch.testing.assert_close(f, ref)
                torch.testing.assert_close(torch.autograd.grad(f.sum(), x)[0], torch.autograd.grad(ref.sum(), x)[0])

    def test_inplace_gradient_and_warmup_reset(self):
        m = model_stub()
        prepare(m, 595)
        m.mlp_bank_grad.fill_(12)
        prepare(m, 0)
        self.assertFalse(m.mlp_bank_grad[:, :, 2048:].any())
        kernel = ROOT / "track_1_short/perf/kernels/mlp.py"
        mul = method(kernel, "mul_into", torch=torch)
        mm = method(kernel, "wg_f8_into", torch=torch)
        for h in (2048, 2816):
            w = torch.randn(h, 8)
            mul(w, torch.tensor(2.), m.mlp_bank_grad, 9)
            with patch.object(torch, "_scaled_mm", lambda a, b, out, **kw: torch.mm(a, b, out=out)):
                mm(w, torch.eye(8), None, None, m.mlp_bank_grad, 8)
            self.assertTrue(torch.equal(m.mlp_bank_grad[4, 1, :h], w * 2))
            self.assertTrue(torch.equal(m.mlp_bank_grad[4, 0, :h], w))
            self.assertFalse(m.mlp_bank_grad[:, :, h:].any())
