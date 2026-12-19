"""Exercise the actual port gradient path, including the in-place buffer and final flush."""
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from track_1_short.portable.grads import GradAccumulator

ROOT = Path(__file__).resolve().parents[1]


def accumulator(delay=True):
    bank, dense, router = (torch.nn.Parameter(torch.zeros(2)) for _ in range(3))
    cfg = {p: SimpleNamespace(optim=opt, label=label) for p, opt, label in
           [(bank, "anvil", "moe_bank"), (dense, "anvil", "mlp_bank"), (router, "adam", "moe_router")]}
    g = GradAccumulator(cfg, {bank: torch.zeros_like(bank)})
    if delay:
        g.delay_experts(bank)
    return g, bank, dense, router


class ExpertDelay(unittest.TestCase):
    def test_schedule_with_variable_microbatches_and_final_singleton(self):
        g, bank, dense, router = accumulator()
        for step in range(5):
            for _ in range(step + 1):
                g.inplace[bank].fill_(step + 1)
                dense.grad = torch.ones_like(dense)
                router.grad = torch.ones_like(router)
                g.collect()
            g.schedule_experts(step, 5)
            g.release(bool(step % 2))
            self.assertEqual(dense.grad[0].item(), (step + 1) / 8)
            self.assertEqual(router.grad is None, step % 2 == 0)
            if step % 2:
                self.assertEqual(router.grad[0].item(), (2 * step + 1) / 8)
            if step in (0, 2):
                self.assertIsNone(bank.grad)
                self.assertIn(bank, g.seen)
            else:
                expected = (step ** 2 + (step + 1) ** 2) / 16 if step < 4 else 25 / 8
                torch.testing.assert_close(bank.grad.double(), torch.full((2,), expected, dtype=torch.float64))
                self.assertNotIn(bank, g.seen)
            bank.grad = dense.grad = router.grad = None
        self.assertEqual((g.expert_steps, g.expert_updates), (0, 3))

    def test_warmup_and_all_1049(self):
        g, bank, *_ = accumulator()
        g.inplace[bank].fill_(1000)
        g.collect()
        g.schedule_experts(0, 1049)
        g.release(False)
        g.reset()
        g.inplace[bank].fill_(8)
        for step in range(1049):
            g.collect()
            g.schedule_experts(step, 1049)
            g.release(bool(step % 2))
            if step % 2 or step == 1048:
                self.assertEqual(bank.grad[0].item(), 1)
            else:
                self.assertIsNone(bank.grad)
            bank.grad = None
        self.assertEqual((g.expert_steps, g.expert_updates), (0, 525))

    def test_off(self):
        g, bank, *_ = accumulator(False)
        for value in (8, 24):
            g.inplace[bank].fill_(value)
            g.collect()
            g.release(False)
            self.assertEqual(bank.grad[0].item(), value / 8)
            bank.grad = None

    def test_config_and_dispatch(self):
        def read(**env):
            with patch.dict(os.environ, env, clear=True):
                return runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))["MOE_INTERVAL"]
        self.assertEqual(read(PORTABLE="1"), 1)
        self.assertEqual(read(PORTABLE="1", RTX_MOE_INTERVAL="2", RTX_MOE_EXPERTS="16"), 2)
        for env in (dict(RTX_MOE_INTERVAL="2"), dict(RTX_MOE_INTERVAL="3"),
                    dict(RTX_MOE_INTERVAL="2", RTX_MOE_EXPERTS="16", RTX_MOE_HIDDEN="768")):
            with self.assertRaises(ValueError):
                read(PORTABLE="1", **env)
        trainer = (ROOT / "train_gpt_rtx.py").read_text()
        self.assertIn("grads.delay_experts(uncompiled.moe_bank)", trainer)
        self.assertIn("self.grads.schedule_experts(step, self.last_update)", trainer)
        self.assertIn("if self.grads.expert_due:\n            self.uncompiled.build_moe_cols()", trainer)
