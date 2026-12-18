"""CPU checks for Phase 4 idea 6: 64 routed experts of width 128, top-8, bf16 path (portable/fine_moe.py).

torch._grouped_mm runs on the card only: here grouped_mm is the per-group loop with the same definition, and on the
card check_fine_moe compares the real op with the fp32 reference (forward and every gradient) before training.
"""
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
from track_1_short.portable import fine_moe  # noqa: E402

PACKAGE = ROOT / "track_1_short"
FINE_ENV = dict(PORTABLE="1", RTX_MOE_EXPERTS="64", RTX_MOE_HIDDEN="128", RTX_MOE_TOPK="8")


def config(**env):
    with patch.dict(os.environ, env, clear=True):
        ns = runpy.run_path(str(PACKAGE / "portable/config.py"))
        return ns["MOE_EXPERTS"], ns["MOE_HIDDEN"], ns["MOE_TOPK"]


def make_layer(experts, hidden, d=16, bound=0.03):
    """model/moe.py's own init_moe on CPU, with a small model dimension."""
    source = (PACKAGE / "model/moe.py").read_text()
    tree = ast.parse(source)
    init = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "init_moe")
    consts = {}
    exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Tuple) and any(getattr(e, "id", "") == "FINE_BASE_EXPERTS" for e in t.elts)
        for t in n.targets)], []), "moe", "exec"), consts)
    ns = dict(torch=torch, nn=torch.nn, MOE_HIDDEN=hidden, MOE_EXPERTS=experts, MOE_LAYERS=(1, 3, 5, 6, 8),
              FINE_BASE_EXPERTS=consts["FINE_BASE_EXPERTS"], FINE_SIDE_SEED=consts["FINE_SIDE_SEED"],
              quantize_weights_dual_ntiles=lambda h, dim: 1)
    exec(compile(ast.Module([init], []), "moe", "exec"), ns)
    model = torch.nn.Module()
    model.device, model.world_size = "cpu", 1
    ns["init_moe"](model, d, 0, 0.125, bound)
    return model


def problem(E=64, h=128, K=8, T=512, d=64, seed=5):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, d, generator=g).bfloat16()
    r = (torch.randn(E, d, generator=g) * 0.3).bfloat16()
    fc = (torch.randn(E, h, d, generator=g) / d ** 0.5).bfloat16()
    proj = (torch.randn(E, h, d, generator=g) / h ** 0.5).bfloat16()
    return x, r, fc, proj


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


class FineMoe(unittest.TestCase):
    def test_knob(self):
        self.assertEqual(config(PORTABLE="1"), (8, 1024, 1))
        self.assertEqual(config(**FINE_ENV), (64, 128, 8))
        self.assertEqual(config(**dict(FINE_ENV, PORTABLE="0")), (8, 1024, 1))   # never outside the port
        for bad in (dict(RTX_MOE_TOPK="8"), dict(RTX_MOE_EXPERTS="64"), dict(RTX_MOE_HIDDEN="128", RTX_MOE_TOPK="8"),
                    dict(FINE_ENV, RTX_MOE_TOPK="6")):
            with self.assertRaises(AssertionError):
                config(**dict(dict(PORTABLE="1"), **bad))

    def test_init_splits_the_control_draw(self):
        torch.manual_seed(999)
        control = make_layer(8, 1024)
        after_control = torch.randn(10)
        torch.manual_seed(999)
        fine = make_layer(64, 128)
        after_fine = torch.randn(10)
        self.assertTrue(torch.equal(after_control, after_fine))      # every later draw is unchanged
        c = control.moe_bank.view(5, 2, 8 * 1024, 16)
        f = fine.moe_bank.view(5, 2, 64 * 128, 16)
        self.assertTrue(torch.equal(f, c))                            # each 1024 expert = eight 128 experts
        self.assertTrue(bool((fine.moe_bank.view(5, 2, 64, 128, 16)[:, 1] == 0).all()))
        self.assertTrue(torch.equal(fine.moe_router[:, :8], control.moe_router))
        extra = fine.moe_router[:, 8:]
        self.assertEqual(fine.moe_router.shape, (5, 64, 16))
        self.assertTrue(0.007 < float(extra.detach().std()) < 0.013)
        self.assertEqual(fine.moe_bank.reshape, (640, 128, 16))
        self.assertEqual(fine.moe_bank.c_proj_matrices, frozenset(k * 128 + 64 + e for k in range(5) for e in range(64)))
        torch.manual_seed(1000)
        self.assertFalse(torch.equal(make_layer(64, 128).moe_router[:, 8:], extra))   # the side stream follows the seed

    def test_matches_the_reference_forward_and_gradients(self):
        x, r, fc, proj = problem()
        dy = torch.randn(x.shape, generator=torch.Generator().manual_seed(9))
        results = {}
        for name, fn in (("bf16", fine_moe.routed_bf16), ("ref", fine_moe.reference)):
            leaves = [t.clone().requires_grad_() for t in (x, r, fc, proj)]
            out = fn(*leaves, 8)
            out = out[0] if isinstance(out, tuple) else out
            (out.float() * dy).sum().backward()
            results[name] = [out] + [t.grad for t in leaves]
        for name, a, b in zip(("out", "dx", "drouter", "dw_fc", "dw_proj"), results["bf16"], results["ref"]):
            self.assertLess(rel(a, b), 2e-2, name)

    def test_routing_counts_and_aux(self):
        x, r, fc, proj = problem()
        out, probs, counts = fine_moe.routed_bf16(x, r, fc, proj, 8)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, torch.bfloat16)
        want = torch.bincount(probs.topk(8, dim=-1).indices.reshape(-1), minlength=64)
        self.assertTrue(torch.equal(counts.long(), want))
        self.assertEqual(int(counts.sum()), 512 * 8)
        uniform = torch.full((4, 64), 1 / 64)
        self.assertAlmostEqual(float(fine_moe.switch_aux(uniform, torch.full((64,), 8, dtype=torch.int32), 8)), 1.0, 6)

    def test_top1_of_eight_is_the_control_definition(self):
        """K=1 over 8 experts: out = p_max * expert(x), the control's validation path (moe.py)."""
        x, r, fc, proj = problem(E=8, h=256, K=1)
        out, probs, _ = fine_moe.routed_bf16(x, r, fc, proj, 1)
        gate, expert = probs.max(-1)
        want = torch.stack([gate[t] * (torch.relu(x[t].float() @ fc[e].float().T).square() @ proj[e].float())
                            for t, e in enumerate(expert.tolist())])
        self.assertLess(rel(out, want), 1e-2)

    def test_bank_view_gets_the_gradient(self):
        """moe_bank reaches the op as views (gpt.py moe_weights): autograd must land the gradient in the bank."""
        bank = torch.nn.Parameter(torch.randn(5 * 2 * 64, 128, 32).bfloat16() * 0.05)
        router = torch.randn(5, 64, 32).bfloat16() * 0.3
        w = [(*l.unbind(0), rr) for l, rr in zip(bank.view(5, 2, 64, 128, 32).unbind(0), router.unbind(0))]
        x = torch.randn(256, 32).bfloat16()
        w_fc, w_proj, rw = w[2]
        out, _, _ = fine_moe.routed_bf16(x, rw, w_fc, w_proj, 8)
        out.float().square().sum().backward()
        g = bank.grad.view(5, 2, 64, 128, 32)
        self.assertGreater(float(g[2, 0].abs().sum()), 0)
        self.assertEqual(float(g[[0, 1, 3, 4]].abs().sum()), 0.0)

    def test_startup_check_passes_and_catches_a_broken_op(self):
        with patch.multiple(fine_moe, MOE_EXPERTS=64, MOE_HIDDEN=128, MOE_TOPK=8):
            bad, detail = fine_moe.check_fine_moe("cpu", tokens=256, dim=64)
            self.assertIsNone(bad, detail)
            real = fine_moe.routed_bf16
            broken = lambda x, r, fc, p, k: (lambda o: (o[0] * 0.9, *o[1:]))(real(x, r, fc, p, k))
            with patch.object(fine_moe, "routed_bf16", broken):
                bad, _ = fine_moe.check_fine_moe("cpu", tokens=256, dim=64)
            self.assertIsNotNone(bad)
        self.assertEqual(fine_moe.proof_line().split()[0], "RTX_MOE_FINE")

    def test_wiring(self):
        moe = (PACKAGE / "model/moe.py").read_text()
        self.assertIn("from track_1_short.portable.config import MOE_EXPERTS, MOE_HIDDEN, MOE_TOPK", moe)
        self.assertNotIn("\nMOE_EXPERTS = ", moe)
        self.assertNotIn("\nMOE_TOPK = ", moe)
        self.assertLess(moe.index("if fine_moe.FINE:"), moe.index("if self.training:"))
        trainer = (ROOT / "train_gpt_rtx.py").read_text()
        self.assertIn("inplace_grads = {} if fine_moe.FINE else {uncompiled.moe_bank: uncompiled.moe_bank_grad}", trainer)
        self.assertIn("if not fine_moe.FINE:", trainer)
        self.assertIn("print0(fine_moe.proof_line(), console=True)", trainer)
        anvil = (PACKAGE / "perf/kernels/anvil_opt.py").read_text()
        self.assertIn('("XXT", 128)', anvil)
        self.assertIn('("baAA", 128)', anvil)
        launcher = (ROOT / "tools/run_phase4_pair.sh").read_text()
        self.assertIn("--candidate-env RTX_MOE_EXPERTS=64 --candidate-env RTX_MOE_HIDDEN=128 "
                      "--candidate-env RTX_MOE_TOPK=8", launcher)


if __name__ == "__main__":
    unittest.main()
