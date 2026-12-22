"""Run without Triton. Reference the exact same routed MLP operators as the model."""
import contextlib
import io
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from track_1_short.portable import mod_mudd as mod
import run_mod_probe as probe


def serial(score, cutoff):
    result = []
    limit, tie = cutoff.tolist()
    for block in score.reshape(-1, 1024).tolist():
        have = 0
        for j, v in enumerate(block):
            prefer = v < limit or (v == limit and (405 * j + 17) % 1024 + 0.5 < tie * 1024)
            take = have < 256 and (prefer or j - have == 768)
            result.append(take)
            have += int(take)
        assert have == 256
    return torch.tensor(result).view(-1, 1024)


def reference(device):
    g = torch.Generator(device=device).manual_seed(7)
    def rand(*shape):
        return torch.randn(*shape, generator=g, device=device, dtype=torch.float64, requires_grad=True)
    x, w1, w2, gate, resid = rand(1, 2048, 8), rand(8, 12), rand(12, 8), rand(1, 2048, 1), rand(1, 2048, 1)
    skip, _ = mod.decisions(gate.detach().abs(), torch.tensor([.34, .25], device=device))
    rows = mod.kept_rows(skip)
    packed = mod.pack(x, rows)
    def mlp(inp):
        return (inp @ w1).relu().square() @ w2
    contribution = mod.restore(x, rows, mlp(packed))
    got = resid * x + gate * contribution
    want = resid * x + gate * mlp(x).masked_fill(skip.view(1, -1, 1), 0)
    torch.testing.assert_close(got, want)
    assert packed.shape == (1, 1536, 8)
    assert not contribution[:, skip.flatten()].any()
    inputs = (x, w1, w2, gate, resid)
    for actual, expected in zip(torch.autograd.grad(got.square().sum(), inputs),
                                torch.autograd.grad(want.square().sum(), inputs)):
        torch.testing.assert_close(actual, expected)


class Routing(unittest.TestCase):
    def test_control_and_invalid(self):
        def read(**env):
            with patch.dict(os.environ, env, clear=True):
                return runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))["MOD_MUDD"]
        self.assertEqual(read(PORTABLE="1"), "off")
        self.assertEqual(read(PORTABLE="0", RTX_MOD_MUDD="sparse"), "off")
        for mode in ("probe", "sparse"):
            self.assertEqual(read(PORTABLE="1", RTX_MOD_MUDD=mode), mode)
            with patch.dict(os.environ, RTX_MOD_MUDD=mode):
                runpy.run_path(str(ROOT / "tests/check_rtx5090.py"))["configure"](
                    SimpleNamespace(seed=999, val_seq_len=65536))
                self.assertEqual(os.environ["RTX_MOD_MUDD"], mode)
                self.assertNotIn("RTX_MOD_MUDD", probe.pair.run_env(999))
        with self.assertRaises(ValueError):
            read(PORTABLE="1", RTX_MOD_MUDD="on")

    def test_compaction_matches_sequential_quota(self):
        g = torch.Generator().manual_seed(11)
        cutoff = torch.tensor([1., .25])
        for x in (torch.rand(16384, generator=g) * 2, torch.ones(1024), torch.full((2048,), 2.),
                  torch.zeros(65536), torch.randint(0, 3, (16384,), generator=g).float()):
            skip, _ = mod.decisions(x, cutoff)
            self.assertTrue(torch.equal(skip, serial(x, cutoff)))
            rows = mod.kept_rows(skip)
            self.assertTrue(torch.equal(rows, torch.where(~skip.flatten())[0]))
            self.assertEqual(rows.numel(), x.numel() * 3 // 4)

    def test_future_invariance(self):
        x = torch.linspace(0, 2, 2048)
        cutoff = torch.tensor([1., 0.25])
        want = mod.decisions(x, cutoff)[0].flatten()
        for i in [1, 255, 256, 257, 768, 1023, 1024, 1025, 2047]:
            y = x.clone()
            y[i:] = 2 - x[i:]
            self.assertTrue(torch.equal(mod.decisions(y, cutoff)[0].flatten()[:i], want[:i]))

    def test_calibration_handles_initial_ties(self):
        first = torch.ones(16384)
        cutoff = mod.calibration(first)
        self.assertEqual(cutoff.tolist(), [1., .25])
        skip, prefer = mod.decisions(first, cutoff)
        self.assertTrue(torch.equal(skip, prefer))
        self.assertTrue((skip.sum(1) == 256).all())
        self.assertEqual(mod.calibration(torch.arange(1024)).tolist(), [255., 1.])

    def test_packed_fp64_gradients(self):
        reference("cpu")

    def test_validation_control_and_global_rng(self):
        state = torch.random.get_rng_state()
        scores = torch.arange(2048).remainder(1024).float()
        row_sets = []
        def evaluate(rows):
            row_sets.append(rows)
            x = scores.clone()
            x[rows] = 0
            return x
        p = mod.GateProbe("cpu", 999)
        p.observe(scores, torch.tensor([255., 1.]), torch.zeros_like(scores), evaluate)
        self.assertEqual(len(row_sets), 2)
        for rows in row_sets:
            self.assertEqual(len(rows.unique()), 1536)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        self.assertEqual(p.sums[1].item(), 2 * sum(range(256)))
        self.assertLess(p.sums[1], p.sums[2])
        self.assertIn("skipped=512", p.report(2048, 0))
        with self.assertRaises(RuntimeError):
            p.report(2048, 1.)

    def test_wiring(self):
        model = (ROOT / "track_1_short/model/gpt.py").read_text()
        trainer = (ROOT / "train_gpt_rtx.py").read_text()
        self.assertIn("mu[13].detach().abs()", model)
        self.assertIn("quantize_dual_layout_fused(active.detach()", model)
        self.assertIn("mlp_out = self._mlp(active,", model)
        self.assertIn("mu[12] * x + mu[13] * mlp_out", model)
        self.assertIn("mod_mudd.restore(mlp_in, rows, mlp_out)", model)
        self.assertIn("uncompiled.mod_scores.zero_()", trainer)
        self.assertIn("uncompiled.cplm_diag.copy_(saved_diag)", trainer)


class Launcher(unittest.TestCase):
    line = ("MOD_PROBE tokens=10485760 skipped=2621440 dense=3.30 gated=3.301 random=3.312 "
            "gated_delta=0.001 random_delta=0.012 advantage=0.011 "
            "forced_fraction=0.03 skip_abs_mu=0.5 keep_abs_mu=1.1")

    def test_refuse_bad_proofs(self):
        for text in ("", self.line + "\n" + self.line, self.line.replace("0.011", "nan"),
                     self.line.replace("2621440", "16"), self.line.replace("0.012", "0.013")):
            with self.assertRaises(RuntimeError):
                probe.parse(text, 3.3)

    def test_two_seeds_one_dense_training_each(self):
        def git(*args):
            if args == ("rev-parse", "origin/" + probe.pair.BASELINE):
                return probe.pair.BASELINE_COMMIT
            return {"rev-parse": "candidate", "branch": probe.BRANCH, "merge-base": probe.pair.BASELINE_COMMIT,
                    "status": ""}[args[0]]
        with tempfile.TemporaryDirectory() as tmp, patch.object(probe.pair, "ROOT", Path(tmp)), \
                patch.object(probe.pair, "git", git), patch.object(probe.pair, "smoke") as smoke, \
                patch.object(probe.pair, "run_arm") as arm, contextlib.redirect_stdout(io.StringIO()) as out:
            Path(tmp, "run.txt").write_text(self.line)
            arm.return_value = {"console_log": "run.txt", "final_val_loss": 3.3}
            with patch.object(probe.os, "chdir"), patch.object(probe.os, "execlp") as launch:
                probe.main(pair_if_pass=True)
                launch.assert_called_once_with("bash", "bash", "tools/run_phase4_pair.sh")
            smoke.assert_called_once()
            self.assertEqual([x.args[2] for x in arm.call_args_list], [999, 1000])
            for call in arm.call_args_list:
                self.assertEqual(call.args[3]["RTX_MOD_MUDD"], "probe")
            self.assertIn("screen=PASS", out.getvalue())
            self.assertEqual(len(list(Path(tmp).rglob("seed-*.json"))), 2)
            Path(tmp, "run.txt").write_text(self.line.replace("3.301", "3.304").replace("0.001", "0.004")
                                             .replace("0.011", "0.008"))
            with patch.object(probe.os, "chdir"), patch.object(probe.os, "execlp") as launch:
                probe.main(pair_if_pass=True)
                launch.assert_not_called()
            self.assertIn("screen=MISS", out.getvalue())
