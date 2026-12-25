import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from track_1_short.portable.fixed_pulse import FixedPulse

ROOT = Path(__file__).resolve().parents[1]


def fixture(device="cpu"):
    bank = SimpleNamespace(label="mlp_bank", eff_lr=torch.ones(16, 1, 1, device=device))
    opt = SimpleNamespace(world_size=1, banks={"mlp_bank": bank}, bank_update=lambda b: b.eff_lr.clone())
    return bank, opt, FixedPulse(opt, 3, 1049)


class FixedPulseTests(unittest.TestCase):
    def test_enable_and_wiring(self):
        path = str(ROOT / "track_1_short/portable/config.py")
        with patch.dict(os.environ, clear=True):
            self.assertFalse(runpy.run_path(path)["FIXED_PULSE"])
            os.environ["RTX_FIXED_PULSE"] = "1"
            self.assertTrue(runpy.run_path(path)["FIXED_PULSE"])
            os.environ["RTX_FIXED_PULSE"] = "yes"
            with self.assertRaises(ValueError):
                runpy.run_path(path)
        code = (ROOT / "train_gpt_rtx.py").read_text()
        self.assertLess(code.index('print0("Resetting model"'), code.index("if rtx.FIXED_PULSE:"))
        self.assertIn("FixedPulse(optimizer, MLP_SLOT_OF_LAYER[10], schedule.total_steps)", code)
        self.assertIn("with pulse.at_update(step + 1):", code)
        self.assertIn("print0(pulse.verify(), console=True)", code)

    def exercise(self, device):
        bank, opt, pulse = fixture(device)
        original = opt.bank_update
        other = SimpleNamespace(label="moe_bank", eff_lr=torch.ones(80, 1, 1, device=device))
        base = torch.linspace(0.034, 0.001, 1049, device=device).view(-1, 1, 1, 1)
        table = base * torch.tensor([1., 2.] * 5 + [0.] * 6, device=device).view(16, 1, 1)
        results = []
        for update, rates in enumerate(table, 1):
            bank.eff_lr.copy_(rates)
            if update in pulse.window:
                with pulse.at_update(update):
                    self.assertTrue(torch.equal(opt.bank_update(other), torch.ones_like(other.eff_lr)))
                    results.append(opt.bank_update(bank))
            else:
                results.append(opt.bank_update(bank))
            self.assertIs(opt.bank_update, original)
        expected = table.cpu().double()
        expected[385:387, 6] *= float(torch.tensor(.90))
        self.assertTrue(torch.equal(torch.stack(results).cpu(), expected.float()))
        self.assertIn("restored=388", pulse.verify())

    def test_full_schedule(self):
        self.exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA")
    def test_cuda_schedule(self):
        self.exercise("cuda")

    def test_bad_layout_and_schedule(self):
        _, opt, _ = fixture()
        for slot, length in [(2, 1049), (3, 1048)]:
            with self.assertRaises(RuntimeError):
                FixedPulse(opt, slot, length)
        opt.world_size = 8
        with self.assertRaises(RuntimeError):
            FixedPulse(opt, 3, 1049)

    def test_missing_duplicate_and_interrupted(self):
        bank, opt, pulse = fixture()
        original = opt.bank_update
        with self.assertRaisesRegex(RuntimeError, "Missing"), pulse.at_update(385):
            pass
        with self.assertRaisesRegex(RuntimeError, "Duplicate"), pulse.at_update(386):
            opt.bank_update(bank)
            opt.bank_update(bank)
        self.assertIs(opt.bank_update, original)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            pulse.verify()

    def test_stale_recovery_and_other_matrix(self):
        bank, opt, pulse = fixture()
        for update in pulse.window:
            if update != 388:
                bank.eff_lr.fill_(1)
            with pulse.at_update(update):
                opt.bank_update(bank)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            pulse.verify()
        pulse.trace[388][0][6] = pulse.trace[388][1][6] = 1
        pulse.trace[386][1][7] *= .9
        with self.assertRaises(AssertionError):
            pulse.verify()
