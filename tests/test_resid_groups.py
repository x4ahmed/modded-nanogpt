"""CPU tests of the per-group residual lambdas (RTX_RESID_GROUPS, experiment/resid-groups).

The grouped scale / scale_add of track_1_short/perf/residual_fusion.py against fp64 references and the
0-D path, the knob, the model's parameter shape, and the optimizer's handling of the [11, 2, G] parameter.
GPU kernels never run: model code is imported with Triton and the kernel modules stubbed, and only the
parameter-building method is called. GPU integration is tests/check_rtx5090.py (RTX_RESID_GROUPS=12).
"""
import ast
import contextlib
import importlib
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from track_1_short.perf.residual_fusion import (
    _ScaleAddResidual,
    _ScaleAddResidualGrouped,
    _ScaleResidual,
    _ScaleResidualGrouped,
    scale,
    scale_add,
)

ROOT = Path(__file__).resolve().parents[1]
INIT = 1.1 ** 0.5
DIM = 768


class _KernelStubs(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Triton and the GPU kernel modules as empty mocks, so model code imports on a CPU-only torch."""
    PREFIXES = ("triton.", "track_1_short.perf.kernels.")

    def find_spec(self, name, path, target=None):
        if name == "triton" or name.startswith(self.PREFIXES):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        module = MagicMock()
        module.__path__, module.__spec__, module.__name__ = [], spec, spec.name
        return module

    def exec_module(self, module):
        pass


@contextlib.contextmanager
def stubbed_track_modules(**env):
    """Fresh imports of track_1_short under PORTABLE=1 (+ env), with GPU kernels stubbed; every module
    and environment entry is restored on exit."""
    finder = _KernelStubs()
    with patch.dict(sys.modules), patch.dict(os.environ, PORTABLE="1", **env):
        for name in [n for n in sys.modules if n == "track_1_short" or n.startswith("track_1_short.")]:
            del sys.modules[name]
        sys.meta_path.insert(0, finder)
        try:
            yield
        finally:
            sys.meta_path.remove(finder)


def import_config(value):
    """portable/config.py imported with RTX_RESID_GROUPS=value."""
    with patch.dict(sys.modules), patch.dict(os.environ, RTX_RESID_GROUPS=value):
        sys.modules.pop("track_1_short.portable.config", None)
        return importlib.import_module("track_1_short.portable.config")


def plain_grouped(r, x):
    """The reference expression: x viewed as (..., G, D/G), r broadcast over each group."""
    return (x.unflatten(-1, (r.numel(), -1)) * r.unsqueeze(-1)).flatten(-2)


def grads(fn, inputs, upstream):
    """Gradients of (fn(*inputs) * upstream).sum() with respect to every input."""
    inputs = [t.detach().clone().requires_grad_(True) for t in inputs]
    out = fn(*inputs)
    return out.detach(), torch.autograd.grad((out * upstream).sum(), inputs)


class GroupedGradientTests(unittest.TestCase):
    def test_fp64_gradcheck(self):
        torch.manual_seed(0)
        r = torch.randn(12, dtype=torch.float64, requires_grad=True)
        x = torch.randn(2, 3, 48, dtype=torch.float64, requires_grad=True)
        p = torch.randn((), dtype=torch.float64, requires_grad=True)
        y = torch.randn(2, 3, 48, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(scale, (r, x)))
        self.assertTrue(torch.autograd.gradcheck(scale_add, (r, x, p, y)))

    def test_matches_plain_autograd_fp64(self):
        torch.manual_seed(1)
        for groups in (1, 2, 12, 768):
            with self.subTest(groups=groups):
                r = torch.rand(groups, dtype=torch.float64) + 0.5
                x, y, up = (torch.randn(1, 7, DIM, dtype=torch.float64) for _ in range(3))
                p = torch.tensor(0.7, dtype=torch.float64)
                out, g = grads(scale, (r, x), up)
                ref_out, ref_g = grads(plain_grouped, (r, x), up)
                torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
                for a, b in zip(g, ref_g):
                    torch.testing.assert_close(a, b)
                out, g = grads(scale_add, (r, x, p, y), up)
                ref_out, ref_g = grads(lambda r, x, p, y: plain_grouped(r, x) + p * y, (r, x, p, y), up)
                torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
                for a, b in zip(g, ref_g):
                    torch.testing.assert_close(a, b)

    def test_inplace_write_on_output_like_inject(self):
        # model/gpt.py _inject writes x[..., :ngram_dim] in place on scale's output: not a view, so allowed.
        torch.manual_seed(2)
        r = torch.rand(12, dtype=torch.float64) + 0.5
        x, z, up = torch.randn(1, 5, DIM, dtype=torch.float64), torch.randn(1, 5, 300, dtype=torch.float64), \
            torch.randn(1, 5, DIM, dtype=torch.float64)

        def injected(fn):
            def run(r, x, z):
                out = fn(r, x)
                out[..., :300] = out[..., :300] + z
                return out
            return run
        out, g = grads(injected(scale), (r, x, z), up)
        ref_out, ref_g = grads(injected(plain_grouped), (r, x, z), up)
        torch.testing.assert_close(out, ref_out)
        for a, b in zip(g, ref_g):
            torch.testing.assert_close(a, b)

    def test_bf16_forward_exact_and_group_sums_in_fp32(self):
        torch.manual_seed(3)
        r = (torch.rand(12) + 0.5).bfloat16()
        x, y, up = (torch.randn(1, 64, DIM).bfloat16() for _ in range(3))
        p = torch.tensor(0.9).bfloat16()
        out, (g_r, g_x) = grads(scale, (r, x), up)
        self.assertTrue(torch.equal(out, plain_grouped(r, x)))
        self.assertTrue(torch.equal(g_x, plain_grouped(r, up)))
        ref = (up.double() * x.double()).view(-1, 12, DIM // 12).sum(dim=(0, 2))
        torch.testing.assert_close(g_r.double(), ref.bfloat16().double(), rtol=1e-2, atol=0)
        out, (g_r, g_x, g_p, g_y) = grads(scale_add, (r, x, p, y), up)
        self.assertTrue(torch.equal(out, plain_grouped(r, x) + p * y))
        torch.testing.assert_close(g_r.double(), ref.bfloat16().double(), rtol=1e-2, atol=0)
        torch.testing.assert_close(g_p.double(), (up.double() * y.double()).sum().bfloat16().double(), rtol=1e-2, atol=0)

    def test_rejects_vector_post_lambda(self):
        with self.assertRaises(AssertionError):
            scale_add(torch.ones(12), torch.ones(1, 2, DIM), torch.ones(12), torch.ones(1, 2, DIM))


class EquivalenceTests(unittest.TestCase):
    """bf16, as the forward runs: one group equals the 0-D path bitwise; equal groups at init equal it too."""

    def setUp(self):
        torch.manual_seed(4)
        self.x, self.y, self.up = (torch.randn(1, 128, DIM).bfloat16() for _ in range(3))
        self.p = torch.tensor(1.0).bfloat16()

    def test_one_group_equals_scalar_path(self):
        v = torch.tensor(INIT).bfloat16()
        out_s, g_s = grads(scale, (v, self.x), self.up)
        out_g, g_g = grads(scale, (v.reshape(1), self.x), self.up)
        self.assertTrue(torch.equal(out_s, out_g))
        self.assertTrue(torch.equal(g_s[0].reshape(1), g_g[0]))
        self.assertTrue(torch.equal(g_s[1], g_g[1]))
        out_s, g_s = grads(scale_add, (v, self.x, self.p, self.y), self.up)
        out_g, g_g = grads(scale_add, (v.reshape(1), self.x, self.p, self.y), self.up)
        self.assertTrue(torch.equal(out_s, out_g))
        self.assertTrue(torch.equal(g_s[0].reshape(1), g_g[0]))
        for a, b in zip(g_s[1:], g_g[1:]):
            self.assertTrue(torch.equal(a, b))

    def test_init_forward_equals_scalar_path(self):
        v = torch.tensor(INIT).bfloat16()
        r = torch.full((12,), INIT).bfloat16()
        out_s, g_s = grads(scale, (v, self.x), self.up)
        out_g, g_g = grads(scale, (r, self.x), self.up)
        self.assertTrue(torch.equal(out_s, out_g))
        self.assertTrue(torch.equal(g_s[1], g_g[1]))
        # The group gradients add up to the scalar's (each rounded to bf16 once, as the scalar is).
        torch.testing.assert_close(g_g[0].double().sum(), g_s[0].double(), rtol=2e-2, atol=0)
        out_s, g_s = grads(scale_add, (v, self.x, self.p, self.y), self.up)
        out_g, g_g = grads(scale_add, (r, self.x, self.p, self.y), self.up)
        self.assertTrue(torch.equal(out_s, out_g))
        for a, b in zip(g_s[1:], g_g[1:]):
            self.assertTrue(torch.equal(a, b))

    def test_scalar_lambda_keeps_the_record_functions(self):
        v = torch.tensor(INIT, requires_grad=True)
        x, y = torch.randn(1, 4, DIM), torch.randn(1, 4, DIM)
        self.assertEqual(type(scale(v, x).grad_fn).__name__, "_ScaleResidualBackward")
        self.assertEqual(type(scale_add(v, x, v, y).grad_fn).__name__, "_ScaleAddResidualBackward")
        r = torch.full((12,), INIT, requires_grad=True)
        self.assertEqual(type(scale(r, x).grad_fn).__name__, "_ScaleResidualGroupedBackward")
        self.assertEqual(type(scale_add(r, x, v, y).grad_fn).__name__, "_ScaleAddResidualGroupedBackward")
        # The record's Functions are untouched by this branch.
        for fn in (_ScaleResidual, _ScaleAddResidual):
            self.assertNotIn("groups", fn.backward.__code__.co_varnames)
        self.assertTrue(issubclass(_ScaleResidualGrouped, torch.autograd.Function))
        self.assertTrue(issubclass(_ScaleAddResidualGrouped, torch.autograd.Function))


class CompileTests(unittest.TestCase):
    def test_fullgraph_trace_matches_eager(self):
        # The trainer compiles the model with fullgraph=True; aot_eager traces the same graphs on CPU
        # (forward and the Functions' backward), without Inductor's code generation.
        def residual_sites(lam, post, x, y):
            attn, mlp = lam[:, 0].bfloat16().unbind(0), lam[:, 1].bfloat16().unbind(0)
            post_mlp = post[:, 1].bfloat16().unbind(0)
            x = scale(attn[0], x)
            x[..., :300] = x[..., :300] + y[..., :300]
            x = scale_add(mlp[0], x, post_mlp[0], y)
            x = scale(attn[1], x) + y
            return x.float().square().sum()

        torch.manual_seed(5)
        x, y = torch.randn(1, 64, DIM).bfloat16(), torch.randn(1, 64, DIM).bfloat16()
        compiled = torch.compile(residual_sites, backend="aot_eager", fullgraph=True)
        for shape in ((3, 2), (3, 2, 12)):
            with self.subTest(shape=shape):
                torch._dynamo.reset()
                lam = nn.Parameter(torch.full(shape, INIT) + 0.1 * torch.rand(shape))
                post = nn.Parameter(torch.ones(3, 2))
                eager = residual_sites(lam, post, x.clone(), y)
                eager_grads = torch.autograd.grad(eager, [lam, post])
                traced = compiled(lam, post, x.clone(), y)
                traced_grads = torch.autograd.grad(traced, [lam, post])
                self.assertTrue(torch.equal(eager, traced))
                for a, b in zip(eager_grads, traced_grads):
                    self.assertTrue(torch.equal(a, b))


class KnobTests(unittest.TestCase):
    def test_default_is_off(self):
        self.assertEqual(import_config("").RESID_GROUPS, 0)
        self.assertEqual(import_config("0").RESID_GROUPS, 0)

    def test_divisors_of_768_only(self):
        for value in (1, 12, 768):
            self.assertEqual(import_config(str(value)).RESID_GROUPS, value)
        for value in ("5", "-1", "1536"):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                import_config(value)


class ModelWiringTests(unittest.TestCase):
    """GPT.init_misc (the method that builds resid_lambdas) and the forward's use of it."""

    def build(self, groups, model_dim=DIM):
        with stubbed_track_modules():
            gpt = importlib.import_module("track_1_short.model.gpt")
            holder = nn.Module()
            holder.world_size, holder.ngram_dim = 1, 768
            with patch.object(gpt.portable_config, "RESID_GROUPS", groups):
                gpt.GPT.init_misc(holder, model_dim, 11)
            return holder

    def test_off_builds_the_record_parameter(self):
        param = self.build(0).resid_lambdas
        self.assertEqual(tuple(param.shape), (11, 2))
        self.assertTrue(torch.equal(param.data, torch.full((11, 2), INIT)))

    def test_groups_build_11_2_g_at_the_scalar_init(self):
        param = self.build(12).resid_lambdas
        self.assertEqual(tuple(param.shape), (11, 2, 12))
        self.assertEqual(param.dtype, torch.float32)
        self.assertTrue(torch.equal(param.data, torch.full((11, 2, 12), INIT)))
        # The forward's slices (model/gpt.py): one [12] lambda per layer and sublayer.
        attn = param[:, 0].bfloat16().unbind(0)
        self.assertEqual(len(attn), 11)
        self.assertTrue(all(tuple(t.shape) == (12,) for t in attn))

    def test_groups_must_divide_model_dim(self):
        with self.assertRaises(AssertionError):
            self.build(7)

    def test_every_resid_lambda_use_goes_through_scale_or_scale_add(self):
        tree = ast.parse((ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8"))
        names = ("resid_lambdas_attn", "resid_lambdas_mlp")
        sites, uses = 0, 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in names:
                uses += 1
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("scale", "scale_add")
                    and isinstance(node.args[0], ast.Subscript) and isinstance(node.args[0].value, ast.Name)
                    and node.args[0].value.id in names):
                sites += 1
        self.assertEqual((sites, uses), (5, 5))


class OptimizerWiringTests(unittest.TestCase):
    def test_param_table_entry_is_the_records(self):
        tree = ast.parse((ROOT / "track_1_short/training.py").read_text(encoding="utf-8"))
        entries = [ast.literal_eval(v) for node in ast.walk(tree) if isinstance(node, ast.Dict)
                   for k, v in zip(node.keys, node.values)
                   if isinstance(k, ast.Constant) and k.value == "resid_lambdas"]
        self.assertEqual(entries, [{"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.95],
                                    "lr_mul": 5.0, "wd_mul": 0.0}])

    def test_flat_replicated_buffers_hold_the_grouped_parameter(self):
        with stubbed_track_modules():
            replicated_adam = importlib.import_module("track_1_short.perf.replicated_adam")
            # The kernel module is stubbed: take its scalar-table layout from the source.
            kernel = ast.parse((ROOT / "track_1_short/perf/kernels/replicated_adam.py").read_text(encoding="utf-8"))
            columns = next(ast.literal_eval(node.value) for node in kernel.body if isinstance(node, ast.Assign)
                           and getattr(node.targets[0], "id", None) == "SCALAR_COLUMNS")
            replicated_adam.SCALAR_COLUMNS = columns
            post = nn.Parameter(torch.randn(11, 2))
            resid = nn.Parameter(torch.full((11, 2, 12), INIT) + torch.arange(264.0).view(11, 2, 12) * 1e-3)
            params = [post, resid]
            before = [p.data.clone() for p in params]
            states = {p: dict(step=0, exp_avg=torch.randn(p.shape), exp_avg_sq=torch.rand(p.shape)) for p in params}
            moments = {p: (s["exp_avg"].clone(), s["exp_avg_sq"].clone()) for p, s in states.items()}
            (group,) = replicated_adam.flatten_replicated(params, states, torch.device("cpu"))
            self.assertEqual(group.param.numel(), 22 + 264)
            for p, b in zip(params, before):
                self.assertTrue(torch.equal(p.data, b))
                self.assertEqual(p.data.data_ptr() - group.param.data_ptr(), 4 * (0 if p is post else 22))
                self.assertEqual(tuple(group.grad_views[p].shape), tuple(p.shape))
                self.assertTrue(torch.equal(states[p]["exp_avg"], moments[p][0]))
                self.assertTrue(torch.equal(states[p]["exp_avg_sq"], moments[p][1]))
            self.assertTrue(torch.equal(group.segment[22:], torch.ones(264, dtype=torch.int32)))
            cfgs = {post: SimpleNamespace(adam_betas=(0.9, 0.95), lr=0.008, lr_mul=1.0, eps=1e-10, weight_decay=0.005, wd_mul=0.0),
                    resid: SimpleNamespace(adam_betas=(0.9, 0.95), lr=0.008, lr_mul=5.0, eps=1e-10, weight_decay=0.005, wd_mul=0.0)}
            table = replicated_adam.adam_scalar_table(params, cfgs, states, {post, resid})
            self.assertAlmostEqual(float(table[1, 5]), 5 * float(table[0, 5]), places=6)  # 5x the step size
            self.assertEqual(float(table[1, 6]), 0.0)  # no weight decay

    def test_gradient_accumulator_releases_the_grouped_gradient(self):
        from track_1_short.portable.grads import GradAccumulator
        resid = nn.Parameter(torch.full((11, 2, 12), INIT))
        acc = GradAccumulator({resid: SimpleNamespace(label="resid_lambdas", optim="adam")})
        g = torch.randn(11, 2, 12)
        for _ in range(3):
            resid.grad = g.clone()
            acc.collect()
        acc.release(do_adam=True)
        self.assertEqual(tuple(resid.grad.shape), (11, 2, 12))
        torch.testing.assert_close(resid.grad, 3 * g / 8)


if __name__ == "__main__":
    unittest.main()
