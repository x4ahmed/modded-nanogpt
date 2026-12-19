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
        flag = "CANON_B"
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

from track_1_short.portable.canon import Canon, segment_ids


class TestCanon(unittest.TestCase):
    def test_packed_convolution_and_adjoint(self):
        torch.manual_seed(10)
        ids = segment_ids(torch.tensor([0, 1, 7, 9, 9, 9], dtype=torch.int32), 9)
        self.assertEqual(ids.tolist(), [1] + [2]*6 + [3]*2)
        x = torch.randn(9, 7, dtype=torch.float64, requires_grad=True)
        w = torch.randn(4, 7, dtype=x.dtype, requires_grad=True)
        y = Canon.apply(x, w, ids)
        ref = torch.stack([x[t] + sum(w[j] * x[t-j] for j in range(min(t+1, 4))
                                      if ids[t] == ids[t-j]) for t in range(9)])
        torch.testing.assert_close(y, ref)
        dy = torch.randn_like(y)
        torch.testing.assert_close(torch.autograd.grad(y, (x, w), dy),
                                   torch.autograd.grad(ref, (x, w), dy))
        self.assertTrue(torch.equal(Canon.apply(x, torch.zeros_like(w), ids), x))

    def test_no_future_or_cross_boundary(self):
        ids = segment_ids(torch.tensor([0, 3, 5, 6]), 6)
        x = torch.arange(6.).view(6, 1)
        w = torch.ones(4, 1)
        y = torch.compile(Canon.apply, backend="eager", fullgraph=True)(x, w, ids)
        self.assertEqual(y.flatten().tolist(), [0., 2., 5., 6., 11., 10.])
