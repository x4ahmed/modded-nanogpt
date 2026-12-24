"""CPU checks for the fixed-width MoE experiment, independent of CUDA/Triton."""
import ast
import os
from pathlib import Path
import runpy
import sys
import types
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from track_1_short.portable.expert_reduction import extra_expert_generator, init_expert_up_

PACKAGE = ROOT / "track_1_short"


def config(**env):
    with patch.dict(os.environ, env, clear=True):
        return runpy.run_path(str(PACKAGE / "portable/config.py"))["MOE_HIDDEN"]


class ExpertReduction(unittest.TestCase):
    def test_only_supported_widths_on_port(self):
        self.assertEqual(config(PORTABLE="1"), 1024)
        self.assertEqual(config(PORTABLE="1", RTX_MOE_HIDDEN="1024"), 1024)
        self.assertEqual(config(PORTABLE="1", RTX_MOE_HIDDEN="768"), 768)
        self.assertEqual(config(PORTABLE="0", RTX_MOE_HIDDEN="768"), 1024)
        with self.assertRaises(ValueError):
            config(PORTABLE="1", RTX_MOE_HIDDEN="512")

    def test_smoke_keeps_width_and_drops_other_overrides(self):
        configure = runpy.run_path(str(ROOT / "tests/check_rtx5090.py"))["configure"]
        with patch.dict(os.environ, RTX_MOE_HIDDEN="768", RTX_PREFLIGHT="1"):
            configure(types.SimpleNamespace(seed=999, val_seq_len=65536))
            self.assertEqual(os.environ["RTX_MOE_HIDDEN"], "768")
            self.assertNotIn("RTX_PREFLIGHT", os.environ)
            self.assertEqual(os.environ["RTX_MAX_STEPS"], "2")

    def make_layer(self, width, experts=8, fused=False):
        # Exercise the actual initializer with a small model dimension.
        source = (PACKAGE / "model/moe.py").read_text()
        self.assertIn("from track_1_short.portable.config import MOE_EXPERTS, MOE_HIDDEN", source)
        tree = ast.parse(source)
        init = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                    and node.name == "init_moe")
        ns = dict(torch=torch, nn=torch.nn, MOE_FUSED_ACCUM=fused, MOE_HIDDEN=width, MOE_EXPERTS=experts, MOE_LAYERS=(1, 3, 5, 6, 8),
                  BASE_EXPERTS=8, extra_expert_generator=extra_expert_generator,
                  init_expert_up_=init_expert_up_, quantize_weights_dual_ntiles=lambda h, d: h // 128)
        exec(compile(ast.Module([init], []), "moe", "exec"), ns)
        model = torch.nn.Module()
        model.device, model.world_size = "cpu", 1
        ns["init_moe"](model, 16, 0, 0.125, 0.03)
        return model

    def test_direct_buffer(self):
        for width, experts, direct in ((768, 16, False), (768, 16, True), (1024, 8, True)):
            model = self.make_layer(width, experts, fused=direct)
            self.assertEqual(model.moe_bank_grad.dtype, torch.float32 if direct else torch.bfloat16)
            self.assertEqual(model.moe_bank_grad.count_nonzero(), 0)
            self.assertEqual(model.moe_bank_grad.shape, model.moe_bank.shape)

    def test_bank_caches_gradients_and_paired_initialization(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(999)
            expected = torch.zeros(5, 2, 8, 1024, 16)
            for layer in expected:
                layer[0].uniform_(-0.03, 0.03)
            router = 0.01 * torch.randn(5, 8, 16)
            later = torch.randn(10)
            for width in (1024, 768):
                torch.manual_seed(999)
                model = self.make_layer(width)
                self.assertTrue(torch.equal(model.moe_bank.view(5, 2, 8, width, 16), expected[:, :, :, :width]))
                self.assertTrue(torch.equal(model.moe_router, router))
                self.assertTrue(torch.equal(torch.randn(10), later))
                for buf in (model._moe_f8_row, model._moe_f8_col, model.moe_bank_grad):
                    self.assertEqual(buf.shape, (80, width, 16))
                self.assertEqual(model._moe_f8_col.stride(), (width * 16, 1, width))
                self.assertEqual(model.moe_bank.reshape, (80, width, 16))

    def test_reduced_expert_matches_zero_padded_fp64_reference(self):
        gen = torch.Generator().manual_seed(7)
        x = torch.randn(9, 16, generator=gen, dtype=torch.float64, requires_grad=True)
        up, down = torch.randn(2, 768, 16, generator=gen, dtype=torch.float64, requires_grad=True)
        narrow = torch.relu(x @ up.T).square() @ down
        pad = lambda m: torch.nn.functional.pad(m, (0, 0, 0, 256))
        wide = torch.relu(x @ pad(up).T).square() @ pad(down)
        torch.testing.assert_close(narrow, wide)
        for a, b in zip(torch.autograd.grad(narrow.sum(), (x, up, down)),
                        torch.autograd.grad(wide.sum(), (x, up, down))):
            torch.testing.assert_close(a, b)
