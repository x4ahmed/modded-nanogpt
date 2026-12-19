"""CPU tests for the two independent routing decisions and their FP8 bank layout."""
import ast
import os
from pathlib import Path
import runpy
import sys
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from track_1_short.portable.dual_router import init_dual

PACKAGE = ROOT / "track_1_short"
LAYERS = (1, 3, 5, 6, 8)


def build(groups, fused=None):
    # Load the actual mixin without importing CUDA dependencies.
    tree = ast.parse((PACKAGE / "model/moe.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MoEMixin")
    ns = dict(torch=torch, nn=nn, F=F, init_dual=init_dual,
              MOE_GROUPS=groups, MOE_HIDDEN=1024 // groups, MOE_EXPERTS=8, MOE_TOPK=1,
              MOE_LAYERS=LAYERS, MOE_INDEX={layer: i for i, layer in enumerate(LAYERS)},
              quantize_weights_dual_ntiles=lambda h, d: h // 128, RoutedFP8MoE=fused)
    exec(compile(ast.Module([cls], []), "moe", "exec"), ns)
    model = type("TestModel", (ns["MoEMixin"], nn.Module), {})()
    model.world_size, model.device = 1, "cpu"
    model._mlp_x_scale = model._mlp_grad_scale = torch.ones(1)
    model.init_moe(8, 0, 0.125, 0.03)
    return model


def grouped(x, weights, offs):
    ends = [0] + offs.tolist()
    return torch.cat([x[i:j] @ w for i, j, w in zip(ends, ends[1:], weights)])


class DualRouter(unittest.TestCase):
    def test_opt_in_and_smoke_environment(self):
        def groups(**values):
            with patch.dict(os.environ, values, clear=True):
                return runpy.run_path(str(PACKAGE / "portable/config.py"))["MOE_GROUPS"]
        self.assertEqual(groups(PORTABLE="1"), 1)
        self.assertEqual(groups(PORTABLE="0", RTX_MOE_GROUPS="2"), 1)
        self.assertEqual(groups(PORTABLE="1", RTX_MOE_GROUPS="2"), 2)
        with self.assertRaises(ValueError):
            groups(PORTABLE="1", RTX_MOE_GROUPS="3")
        configure = runpy.run_path(str(ROOT / "tests/check_rtx5090.py"))["configure"]
        with patch.dict(os.environ, RTX_MOE_GROUPS="2", RTX_MOE_AUX_END="0"):
            configure(types.SimpleNamespace(seed=999, val_seq_len=65536))
            self.assertEqual(os.environ["RTX_MOE_GROUPS"], "2")
            self.assertNotIn("RTX_MOE_AUX_END", os.environ)

    def test_paired_initialization_and_scaling_state(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(999)
            control = build(1)
            later = torch.randn(10)
            torch.manual_seed(999)
            dual = build(2)
            self.assertTrue(torch.equal(later, torch.randn(10)))
        self.assertTrue(torch.equal(control.moe_router, dual.moe_router[::2]))
        self.assertFalse(torch.equal(dual.moe_router[::2], dual.moe_router[1::2]))
        split = dual.moe_bank.view(5, 2, 2, 8, 512, 8).permute(0, 2, 3, 1, 4, 5)
        self.assertTrue(torch.equal(split.reshape_as(control.moe_bank), control.moe_bank))
        self.assertEqual(dual.moe_bank_grad.shape, (160, 512, 8))
        self.assertEqual(dual.moe_bank.c_proj_matrices, {k * 16 + 8 + e for k in range(10) for e in range(8)})
        self.assertEqual(dual._moe_post_scales.numel(), 10)
        self.assertEqual(dual._moe_dpre_scales.numel(), 10)
        self.assertEqual(dual._moe_hi, 160)

    def test_equal_routes_reconstruct_unsplit_expert(self):
        # A nonzero projection makes this sensitive to gate normalization and output scale.
        single, dual = build(1).eval(), build(2).eval()
        gen = torch.Generator().manual_seed(999)
        x = torch.randn(12, 8, generator=gen, dtype=torch.float64)
        router = torch.randn(8, 8, generator=gen, dtype=torch.float64)
        up, down = torch.randn(2, 8, 1024, 8, generator=gen, dtype=torch.float64)
        halves = [(u, d, router) for u, d in zip(up.chunk(2, 1), down.chunk(2, 1))]
        with patch.object(torch, "_grouped_mm", grouped, create=True):
            expected = single._moe(1, x, [(up, down, router)], None)
            actual = dual._moe(1, x, halves, None)
        torch.testing.assert_close(actual, expected)

    def test_independent_selection_and_gradients(self):
        # All eight A choices coincide with B in the first half, then deliberately diverge.
        model = build(2).eval()
        gen = torch.Generator().manual_seed(7)
        x = torch.eye(8, dtype=torch.float64).requires_grad_()
        r = torch.stack([x.detach(), x.detach()[[0, 1, 2, 3, 7, 4, 5, 6]]]).requires_grad_()
        weights = torch.randn(2, 2, 8, 6, 8, generator=gen, dtype=torch.float64, requires_grad=True)
        banks = [(w[0], w[1], router) for w, router in zip(weights, r)]
        with patch.object(torch, "_grouped_mm", grouped, create=True):
            y, aux = model._moe(1, x, banks, None)
        ref, loss = 0, 0
        for g, ids in enumerate(([0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 5, 6, 7, 4])):
            p = (x @ r[g].T).softmax(-1)
            z = torch.stack([torch.relu(x[t] @ weights[g, 0, e].T).square() @ weights[g, 1, e]
                             for t, e in enumerate(ids)])
            ref = ref + z * p[range(8), ids, None]
            loss = loss + 0.5 * (torch.bincount(torch.tensor(ids), minlength=8) * p.mean(0)).sum()
        torch.testing.assert_close(y, ref, rtol=2e-6, atol=1e-6)
        torch.testing.assert_close(aux.double(), loss, rtol=1e-6, atol=1e-6)
        got = torch.autograd.grad(y.sum() + 0.01 * aux, (x, weights, r))
        want = torch.autograd.grad(ref.sum() + 0.01 * loss, (x, weights, r))
        for a, b in zip(got, want):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)

    def test_fused_groups_have_disjoint_slots_and_average_aux(self):
        seen = []
        def run(x, router, post, up, down, row, col, down_row, down_col, s1, s2, xs, gs, ga, ps, pa,
                ds, da, bank_grad, k, acc, topk):
            seen.append(k)
            self.assertEqual(topk, 1)
            self.assertEqual(row.data_ptr(), model._moe_f8_row[16*k].data_ptr())
            self.assertEqual(down_row.data_ptr(), model._moe_f8_row[16*k+8].data_ptr())
            self.assertEqual(ps.data_ptr(), model._moe_post_scales[k].data_ptr())
            self.assertEqual(ds.data_ptr(), model._moe_dpre_scales[k].data_ptr())
            self.assertIs(bank_grad, model.moe_bank_grad)
            p = x.new_full((len(x), 8), 0.125)
            if k % 2:
                p[:, 0], p[:, 1] = 0.25, 0.
            counts = torch.tensor([len(x)] + [0] * 7)
            return x * post * (k + 1), p, counts
        for groups in (1, 2):
            model = build(groups, types.SimpleNamespace(apply=run))
            banks = [(*w.unbind(0), router) for w, router in zip(
                model.moe_bank.view(5 * groups, 2, 8, 1024 // groups, 8), model.moe_router)]
            seen.clear()
            x = torch.ones(3, 8)
            for i, layer in enumerate(LAYERS):
                y, aux = model._moe(layer, x, banks, torch.tensor(0.5))
                torch.testing.assert_close(y, x * 0.5 * ((4*i + 3) if groups == 2 else i + 1))
                self.assertEqual(aux.item(), 1.5 if groups == 2 else 1 + i % 2)
            self.assertEqual(seen, list(range(5 * groups)))
