"""CPU contract tests for the PR #422 MoE port. Triton itself is checked at GPU startup."""
import ast
from pathlib import Path
import unittest
from unittest.mock import Mock

import torch

SRC = Path(__file__).resolve().parents[1] / "track_1_short/perf/kernels/moe_mlp.py"
MODULE = ast.parse(SRC.read_text(encoding="utf-8"))


def function(name, **ns):
    node = next(n for n in MODULE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module([node], []), str(SRC), "exec"), ns)
    return ns[name]


class MoePort(unittest.TestCase):
    def test_gate_reference_matches_autograd(self):
        router = function("router")
        g = torch.Generator().manual_seed(7)
        logits = torch.randn(19, 8, generator=g, dtype=torch.float64, requires_grad=True)
        post = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
        prob = logits.softmax(-1)
        gate, idx = prob.max(-1)
        dp = torch.randn(19, 8, generator=g, dtype=torch.float64)
        ds = torch.randn(29, generator=g, dtype=torch.float64)
        dest = torch.randperm(29, generator=g)[:19]
        expected = torch.autograd.grad((prob * dp).sum() + (gate * post * ds[dest]).sum(), (logits, post))
        actual = router(ds, dest, prob, idx, dp, post, gate)
        torch.testing.assert_close(actual[0], expected[0].bfloat16(), atol=0, rtol=0)
        torch.testing.assert_close(actual[1], expected[1])

    def test_backward_launch_covers_actual_expert_width(self):
        kernel = Mock()
        kernel.__getitem__ = Mock(return_value=Mock())
        dot_dx = function("dot_dx", torch=torch, TensorDescriptor=Mock(), _dot_dx_kernel=kernel,
                          _launch_with_stage_retry=lambda key, depth, launch: launch(depth))
        def tensor(*shape):
            return torch.empty(*shape, device="meta")
        for h in (512, 768, 1024):
            n, m = 16384, 16384 + 7 * 128
            out = dot_dx(tensor(m, h), tensor(6144, h), tensor(m // 128), tensor(8), tensor(1),
                         tensor(m), tensor(n, 8), tensor(8, 768), (128, 128, 128, 264, 2, 0, 0, 8, 3))
            self.assertEqual(out.shape, (n, 768))
            self.assertEqual(kernel.__getitem__.return_value.call_args.args[11], h)
        self.assertIn("range(H // BK)", ast.unparse(MODULE))

    def test_stage_retry_fits_device_and_reuses_choice(self):
        cache = {}
        retry = function("_launch_with_stage_retry", torch=torch, _glrs_stage_cache=cache,
                         OutOfResources=MemoryError)
        calls = []
        def launch(depth):
            calls.append(depth)
            if depth > 2:
                raise MemoryError
        for width in (1024, 1024, 768):
            retry(("routed_dx", width), 3, launch)
        self.assertEqual(calls, [3, 2, 2, 3, 2])
