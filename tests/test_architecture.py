import os
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]


class TestWiring(unittest.TestCase):
    def test_opt_in_and_startup(self):
        runner = runpy.run_path(str(ROOT / "tools/run_pair.py"))
        flag = "PKM"
        key = "RTX_" + flag
        for portable, enabled in (("1", "1"), ("1", "0"), ("0", "1"), ("1", None)):
            env = {"PORTABLE": portable, "USERPROFILE": str(Path.home()), "HOME": str(Path.home())}
            if enabled:
                env[key] = enabled
            with patch.dict(os.environ, env, clear=True):
                config = runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))
                self.assertEqual(config[flag], portable == enabled == "1")
                self.assertNotIn(key, runner["run_env"](999))
        proofs = runner["proof_lines"]({key: "1"})
        self.assertEqual(len(proofs), 2)
        self.assertIn(proofs[1], (ROOT / "train_gpt_rtx.py").read_text())
        self.assertIn(key + "=1", (ROOT / "tools/run_phase4_pair.sh").read_text())
        batch = (ROOT / "tools/run_arch_pairs.sh").read_text()
        self.assertIn(key, batch)
        self.assertIn(runner["BASELINE_COMMIT"], batch)
        self.assertIn("--seeds 999", batch)
        model = (ROOT / "track_1_short/model/gpt.py").read_text()
        self.assertIn("if " + flag + ":", model)
        self.assertIn("self." + flag.lower(), model)
        self.assertIn(flag.lower() + ".", (ROOT / "track_1_short/training.py").read_text())

from track_1_short.portable.product_memory import ProductMemory, product_topk


class TestProductMemory(unittest.TestCase):
    def test_topk_even_when_all_winners_share_a_key(self):
        for scores in [torch.randn(2, 11, 6, dtype=torch.double),
                       torch.tensor([[[100., 1., 2., 3.]], [[1., 4., 7., 8.]]])]:
            exact = (scores[0, :, :, None] + scores[1, :, None, :]).flatten(1).topk(4)
            torch.testing.assert_close(product_topk(scores, 4), tuple(exact))

    def test_dense_oracle_with_all_gradients(self):
        torch.manual_seed(10)
        before = torch.get_rng_state()
        memory = ProductMemory(8, side=5, key_dim=4, value_dim=7).double()
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        x = torch.randn(1, 11, 8, dtype=torch.double, requires_grad=True)
        y = memory(x)
        norm = torch.nn.functional.normalize
        q = norm((x[0] @ memory.query.T).reshape(11, 2, 4), dim=-1)
        a, b = torch.einsum("thd,hsd->hts", q, norm(memory.keys, dim=-1))
        logits, rows = (2 * (a[:, :, None] + b[:, None, :])).flatten(1).topk(4)
        matrix = a.new_zeros(11, 25).scatter(1, rows, logits.softmax(-1))
        expected = (matrix @ memory.values @ memory.out.T)[None]
        torch.testing.assert_close(y, expected)
        args = (x, *memory.parameters())
        dy = torch.randn_like(y)
        got = torch.autograd.grad(y, args, dy)
        torch.testing.assert_close(got, torch.autograd.grad(expected, args, dy))
        self.assertTrue(all(g.isfinite().all() and g.ne(0).any() for g in got))
        torch.testing.assert_close(memory(x[:, :3]), y[:, :3])

    def test_full_size_and_validation_tiles(self):
        m = ProductMemory(768)
        self.assertEqual(m.values.shape, (65536, 256))
        self.assertEqual(m.keys.shape, (2, 256, 32))
        x = torch.randn(1, 8, 768, dtype=torch.bfloat16)
        y = torch.compile(m, backend="eager", fullgraph=True)(x)
        self.assertEqual(y.dtype, x.dtype)
        y.float().sum().backward()
        self.assertTrue(all(p.grad.abs().max() > 0 for p in m.parameters()))
        self.assertLessEqual(m.values.grad.ne(0).any(1).sum().item(), 32)
        tiny = ProductMemory(4, side=4, key_dim=3, value_dim=8)
        x = torch.randn(1, 32769, 4)
        with torch.no_grad():
            torch.testing.assert_close(tiny(x), tiny.retrieve(x[0])[None])
