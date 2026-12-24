"""Direct expert gradient ownership and the portable optimizer boundary."""
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from track_1_short.portable.grads import GradAccumulator, VIRTUAL_WORLD

ROOT = Path(__file__).resolve().parents[1]


def enabled(**env):
    with patch.dict(os.environ, env, clear=True):
        return runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))["MOE_FUSED_ACCUM"]


class FusedAccumTest(unittest.TestCase):
    def setUp(self):
        self.p = torch.nn.Parameter(torch.zeros(3, 5, dtype=torch.bfloat16))
        self.cfg = {self.p: SimpleNamespace(optim="anvil", label="moe_bank")}
        self.buf = torch.zeros_like(self.p, dtype=torch.float32)

    def test_flag_is_opt_in(self):
        shape = dict(PORTABLE="1", RTX_MOE_EXPERTS="16", RTX_MOE_HIDDEN="768")
        self.assertFalse(enabled(**shape))
        self.assertFalse(enabled(PORTABLE="0", RTX_MOE_FUSED_ACCUM="1"))
        self.assertTrue(enabled(**shape, RTX_MOE_FUSED_ACCUM="1"))
        self.assertTrue(enabled(PORTABLE="1", RTX_MOE_FUSED_ACCUM="1"))
        with self.assertRaises(ValueError):
            enabled(PORTABLE="1", RTX_MOE_HIDDEN="768", RTX_MOE_FUSED_ACCUM="1")
        with self.assertRaises(ValueError):
            enabled(**shape, RTX_MOE_FUSED_ACCUM="2")

    def test_schedule_windows_against_original_and_fp64(self):
        p = self.p
        other = torch.nn.Parameter(torch.zeros_like(p))
        temp = torch.empty_like(p)
        original = GradAccumulator({other: self.cfg[p]}, {other: temp})
        fast = GradAccumulator(self.cfg, direct_grads={p: self.buf})
        self.assertIs(fast.acc[p], self.buf)
        gen = torch.Generator().manual_seed(999)
        for i, count in enumerate([8, 16, 24, 20, 8]):
            # Dyadic values make every partial sum exactly representable in FP32.
            ref = torch.zeros_like(p, dtype=torch.float64)
            for _ in range(count):
                x = torch.randint(-2000, 2000, p.shape, generator=gen) / 2048
                temp.copy_(x)
                ref.add_(temp.double())
                self.buf.add_(temp.float())
                fast.collect()
                original.collect()
                self.assertTrue(torch.equal(self.buf, original.acc[other]))
            for acc in (fast, original):
                acc.release(do_adam=bool(i % 2))
            self.assertTrue(torch.equal(p.grad, other.grad))
            self.assertTrue(torch.equal(p.grad, (ref / VIRTUAL_WORLD).bfloat16()))
            self.assertFalse(self.buf.any())
            p.grad = other.grad = None

    def test_warmup_reset_and_other_banks(self):
        mlp = torch.nn.Parameter(torch.zeros_like(self.p))
        temp = torch.ones_like(mlp)
        self.cfg[mlp] = SimpleNamespace(optim="anvil", label="mlp_bank")
        fast = GradAccumulator(self.cfg, {mlp: temp}, {self.p: self.buf})
        self.buf.fill_(41)
        fast.collect()
        fast.reset()
        self.assertFalse(self.buf.any())
        fast.release(False)
        self.assertIsNone(self.p.grad)
        self.buf.add_(3)
        fast.collect()
        fast.release(False)
        self.assertTrue((mlp.grad == 1 / VIRTUAL_WORLD).all())
        self.assertTrue((self.p.grad == 3 / VIRTUAL_WORLD).all())

    def test_reject_duplicate_sources(self):
        with self.assertRaises(AssertionError):
            GradAccumulator(self.cfg, {self.p: self.buf}, {self.p: self.buf})
        with self.assertRaises(AssertionError):
            GradAccumulator(self.cfg, direct_grads={self.p: self.buf.bfloat16()})
        fast = GradAccumulator(self.cfg, direct_grads={self.p: self.buf})
        self.p.grad = torch.ones_like(self.p)
        with self.assertRaises(AssertionError):
            fast.collect()
