"""CPU correctness tests. The 5090 smoke also checks the actual Triton kernels."""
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
from track_1_short.portable import context_demand as demand
from track_1_short.portable.grads import GradAccumulator

LAYERS = (0, 1, 2, 3, 5, 8, 10)


class ContextDemandTests(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(427)
        self.model = torch.nn.Module()
        self.model.device = "cpu"
        self.model.ngram_dim, self.model.num_heads = 768, 6
        self.model.ssmax_scale = torch.zeros(len(LAYERS), 6)
        self.x = torch.randn(1, 23, 768, generator=self.gen, requires_grad=True)

    def test_flag_is_opt_in_portable_only(self):
        def enabled(**env):
            with patch.dict(os.environ, env, clear=True):
                return runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))["CONTEXT_DEMAND"]
        self.assertFalse(enabled(PORTABLE="1"))
        self.assertFalse(enabled(RTX_CONTEXT_DEMAND="1"))
        self.assertTrue(enabled(PORTABLE="1", RTX_CONTEXT_DEMAND="1"))
        with self.assertRaises(ValueError):
            enabled(PORTABLE="1", RTX_CONTEXT_DEMAND="true")

    def test_initialization_rng_and_learning(self):
        before = torch.random.get_rng_state()
        demand.init_control(self.model, LAYERS)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        w, a = self.model.demand_weight, self.model.demand_gain
        self.assertEqual(w.numel() + a.numel(), 810)
        offsets = demand.head_offsets(self.x.bfloat16(), w, a)
        self.assertEqual(len(offsets), 7)
        for delta in offsets:
            self.assertEqual(delta.shape, (6, 23))
            self.assertTrue(delta.is_contiguous())
            self.assertEqual(delta.count_nonzero(), 0)
        cfg = {p: SimpleNamespace(optim="adam", label=k) for k, p in self.model.named_parameters()}
        accumulator = GradAccumulator(cfg)
        for step in range(2):
            sum(d.sum() for d in demand.head_offsets(self.x, w, a)).backward()
            accumulator.collect()
            accumulator.release(do_adam=bool(step))
            if not step:
                self.assertIsNone(a.grad)
        self.assertEqual(w.grad.count_nonzero(), 0)
        self.assertEqual(a.grad.count_nonzero(), 42)
        torch.optim.Adam([w, a], lr=.004).step()
        sum(d.sum() for d in demand.head_offsets(self.x, w, a)).backward()
        self.assertGreater(w.grad.abs().sum(), 0)
        self.assertGreater(self.x.grad.abs().sum(), 0)

    def test_reference_gradients_clamp_and_prefix(self):
        demand.init_control(self.model, LAYERS)
        w, a = self.model.demand_weight, self.model.demand_gain
        with torch.no_grad():
            a.uniform_(-2, 2, generator=self.gen)
        offsets = torch.stack(demand.head_offsets(self.x, w, a))
        modified = self.x.detach().clone()
        modified[:, 10:] *= -5
        for original, changed in zip(offsets, demand.head_offsets(modified, w, a)):
            torch.testing.assert_close(original[:, :10], changed[:, :10], rtol=0, atol=0)
        base = torch.linspace(-.8, 2, 23)
        raw = base + offsets
        self.assertTrue((raw < .25).any() and (raw > .25).any())
        actual = raw.clamp_min(.25)
        xd, wd, ad = [p.detach().double().requires_grad_() for p in (self.x, w, a)]
        score = (xd[0] * wd).sum(-1).tanh()
        ref = (base.double() + ad[:, :, None] * score).clamp_min(.25)
        torch.testing.assert_close(actual.double(), ref, atol=2e-6, rtol=1e-5)
        weights = torch.randn(actual.shape, generator=self.gen)
        grads = torch.autograd.grad(actual, (self.x, w, a), weights)
        expected = torch.autograd.grad(ref, (xd, wd, ad), weights.double())
        for observed, target in zip(grads, expected):
            torch.testing.assert_close(observed.double(), target, atol=2e-5, rtol=2e-5)

    def test_every_head_has_an_independent_gain(self):
        demand.init_control(self.model, LAYERS)
        with torch.no_grad():
            self.model.demand_gain[4, 3] = 0.5
        offsets = dict(zip(self.model.demand_layers, demand.head_offsets(
            self.x, self.model.demand_weight, self.model.demand_gain)))
        self.assertEqual([i for i in offsets if offsets[i].any()], [5])
        self.assertEqual(offsets[5].any(dim=1).nonzero().flatten().tolist(), [3])

    def test_all_layers_and_optimizer(self):
        package = ROOT / "track_1_short"
        gpt = (package / "model/gpt.py").read_text(encoding="utf-8")
        self.assertIn("context_demand.init_control(self, ATTN_LAYERS)", gpt)
        self.assertIn("dict(zip(ATTN_LAYERS, context_demand.head_offsets(", gpt)
        self.assertIn("demand_offset=offsets[i] if portable_config.CONTEXT_DEMAND else None", gpt)
        attention = (package / "model/attention.py").read_text(encoding="utf-8")
        self.assertEqual(attention.count("attn_args.demand_offset"), 2)
        source = ast.parse((package / "training.py").read_text(encoding="utf-8"))
        block = next(n for n in ast.walk(source) if isinstance(n, ast.If)
                     and "demand_gain" in ast.unparse(n.test))
        code = compile(ast.Module([block], []), "training.py", "exec")
        tm = SimpleNamespace(param_table={"ssmax_scale": {"optim": "adam"}}, scatter_order=[], work_order=[])
        exec(code, {"model": self.model, "self": tm})
        self.assertEqual(tm.scatter_order, [])
        demand.init_control(self.model, LAYERS)
        exec(code, {"model": self.model, "self": tm})
        self.assertEqual(tm.scatter_order, ["demand_weight", "demand_gain"])
        self.assertEqual(tm.work_order, tm.scatter_order)
        for key in tm.work_order:
            self.assertEqual(tm.param_table[key], tm.param_table["ssmax_scale"])
