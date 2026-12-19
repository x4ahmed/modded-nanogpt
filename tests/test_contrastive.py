import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from track_1_short.portable.contrastive import contrastive_logits, finish_step

ROOT = Path(__file__).resolve().parents[1]


class RouterTests(unittest.TestCase):
    def test_paper_scores_and_full_vjp(self):
        torch.manual_seed(19)
        x = torch.randn(13, 12, dtype=torch.float64, requires_grad=True)
        w = torch.randn(9 * 4, 12, dtype=x.dtype, requires_grad=True)
        mean = torch.randn(12, dtype=x.dtype, requires_grad=True)
        temp = torch.tensor(1.7, dtype=x.dtype, requires_grad=True)
        scores, normalized = contrastive_logits(x, w, mean, temp, dim=4)
        self.assertFalse(normalized.requires_grad)
        rows = (x - x.mean(1, keepdim=True)) / (x.var(1, correction=0, keepdim=True) + 1e-5).sqrt()
        key, *queries = w.split(4)
        k = rows @ key.T
        expected = []
        for q in queries:
            real = F.cosine_similarity(k, rows @ q.T)
            ref = F.cosine_similarity(k, (mean.detach() @ q.T)[None])
            expected.append((real - ref) * temp / 2)
        oracle = torch.stack(expected, -1)
        torch.testing.assert_close(scores, oracle)
        self.assertTrue(torch.equal(scores.argmax(-1), oracle.argmax(-1)))

        def loss(z):
            p = z.softmax(-1)
            gate, choice = p.max(-1)
            load = torch.bincount(choice, minlength=8).double() / len(x)
            return gate.square().sum() + 0.01 * 8 * (load * p.mean(0)).sum()

        inputs = (x, w, temp, mean)
        actual = torch.autograd.grad(loss(scores), inputs, allow_unused=True)
        want = torch.autograd.grad(loss(oracle), inputs, allow_unused=True)
        self.assertIsNone(actual[-1])
        torch.testing.assert_close(actual[:-1], want[:-1])
        self.assertTrue((actual[1].view(9, -1).norm(dim=1) > 0).all())

    def test_zero_reference_temperature_and_token_independence(self):
        torch.manual_seed(123)
        x = torch.randn(7, 16, requires_grad=True)
        w = torch.randn(9*64, 16, requires_grad=True)
        ref = torch.zeros(16)
        f = torch.compile(contrastive_logits, backend="eager", fullgraph=True)
        scores, _ = f(x, w, ref, torch.tensor(1.))
        for t, scale in ((-1., 0.1), (12., 10.)):
            changed, _ = f(x, w, ref, torch.tensor(t))
            torch.testing.assert_close(changed, scores * scale)
        altered = x.detach().clone()
        altered[1:] = torch.randn_like(altered[1:])
        torch.testing.assert_close(scores[0], f(altered, w, ref, torch.tensor(1.))[0][0])
        scores.sum().backward()
        self.assertTrue(w.grad.isfinite().all() and x.grad.isfinite().all())
        zero, _ = f(x * 0, w, ref, torch.tensor(1.))
        self.assertTrue(torch.equal(zero, torch.zeros_like(scores)))

    def test_reference_is_per_step_token_weighted_and_resets(self):
        m = SimpleNamespace(corm_mean=torch.zeros(5, 6), corm_sum=torch.zeros(5, 6),
                            corm_ready=torch.tensor(False))
        x = torch.randn(5, 10, 6)
        for part in x.split((3, 5, 2), 1):
            m.corm_sum.add_(part.sum(1))
            self.assertFalse(m.corm_ready)
            self.assertFalse(m.corm_mean.any())
        finish_step(m, 10)
        torch.testing.assert_close(m.corm_mean, x.mean(1))
        m.corm_sum.fill_(30.)
        finish_step(m, 10)
        torch.testing.assert_close(m.corm_mean, x.mean(1)*.99 + .03)
        self.assertFalse(m.corm_sum.any())

    def test_configuration_smoke_and_frozen_control(self):
        path = ROOT / "track_1_short/portable/config.py"
        configure = runpy.run_path(str(ROOT / "tests/check_rtx5090.py"))["configure"]
        pair = runpy.run_path(str(ROOT / "tools/run_pair.py"))
        with patch.dict(os.environ, PORTABLE="1", RTX_CORM="1", RTX_STRAY="1"):
            configure(SimpleNamespace(seed=999, val_seq_len=65536))
            self.assertNotIn("RTX_STRAY", os.environ)
            self.assertTrue(runpy.run_path(str(path))["CORM"])
            self.assertNotIn("RTX_CORM", pair["run_env"](999))
            del os.environ["RTX_CORM"]
            self.assertFalse(runpy.run_path(str(path))["CORM"])
        proof = pair["proof_lines"]({"RTX_CORM": "1"})[1]
        self.assertIn(proof, (ROOT / "train_gpt_rtx.py").read_text())

    def test_two_pairs_balanced_and_reported(self):
        pair = runpy.run_path(str(ROOT / "tools/run_pair.py"))
        g = pair["main"].__globals__
        base = pair["BASELINE"]
        exp = "experiment/contrastive-router"
        seen = []

        def git(*args):
            if args[0] == "branch":
                return exp
            if args[0] in ("switch", "status"):
                return ""
            return "cand" if args == ("rev-parse", "HEAD") else pair["BASELINE_COMMIT"]

        def arm(branch, commit, seed, env):
            candidate = branch == exp
            self.assertEqual(env.get("RTX_CORM"), "1" if candidate else None)
            self.assertEqual(env["TRAIN_SEED"], str(seed))
            seen.append((branch, seed))
            return dict(final_val_loss=3.3 - .003*candidate, training_seconds=700. + 5*candidate)

        argv = ["pair", "--alternate-order", "--seeds", "999", "1000", "--candidate-env", "RTX_CORM=1"]
        with tempfile.TemporaryDirectory() as d, patch.dict(g, ROOT=Path(d), git=git, run_arm=arm,
                upload=lambda *args: True, smoke=lambda *args: None), patch.object(sys, "argv", argv):
            pair["main"]()
            summary = json.loads(next(Path(d).rglob("summary.json")).read_text())
            self.assertEqual(seen, [(base, 999), (exp, 999), (exp, 1000), (base, 1000)])
            self.assertAlmostEqual(summary["mean_loss_delta"], -.003)
            self.assertEqual(summary["mean_seconds_delta"], 5.)
            self.assertEqual(summary["lower_loss"], 2)
            self.assertEqual(summary["faster"], 0)
