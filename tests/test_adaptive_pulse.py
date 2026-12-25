import random
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from track_1_short.portable.adaptive_pulse import AdaptivePulse, MATRIX, observation, random_start


def simulate(mode="adaptive", seed=1001, flips_from=361, device="cpu", full=False, weak=False):
    # Reuse the same gradient buffer, like ANVIL. Changing it tests that history is owned.
    shape = (16, 2816, 768) if full else (16, 2, 2)
    if full:
        from track_1_short.perf.bank_scalars import BankScalarStaging
        staging = BankScalarStaging([16], torch.device(device))
        rates = staging.eff_lr(0)
    else:
        rates = torch.empty(16, 1, 1, device=device)
    grad = torch.zeros(shape, device=device, dtype=torch.bfloat16)
    bank = SimpleNamespace(label="mlp_bank", grad=grad, eff_lr=rates)
    seen = []
    def real_step(b):
        seen.append(b.eff_lr.clone())
        return 42
    pulse = AdaptivePulse(mode, seed, real_step, torch.device(device))
    pulse.update = 358
    sign = 1
    grad[0].fill_(2 if weak else 0.5)
    for t in range(359, 413):
        if t >= flips_from:
            sign *= -1
        grad[MATRIX].fill_(sign)
        base = 1.0 / t
        lrs = [base, 2 * base] * 5 + [0.] * 6
        if full:
            staging.upload([(.93, .01, .85, 1.)], [lrs])
        else:
            rates[:, 0, 0].copy_(torch.tensor(lrs))
        assert pulse(bank) == 42
    audit = pulse.audit()
    for t, actual in enumerate(torch.stack(seen).cpu(), 359):
        expected = torch.tensor([1.0 / t, 2.0 / t] * 5 + [0.] * 6)
        if t in (audit["start"], audit["start"] + 1):
            expected[MATRIX] *= {"deep": .75, "boost": 1.1}.get(mode, .9)
        torch.testing.assert_close(actual.flatten(), expected, rtol=0, atol=0)
    assert torch.all(grad[MATRIX] == sign)
    return audit


def series(mode, seed, device="cpu"):
    pulse = AdaptivePulse(mode, seed, lambda bank: None, device)
    rates = torch.empty(16, 1, 1, device=device)
    grad = torch.zeros(16, 1, 1, device=device, dtype=torch.bfloat16)
    bank = SimpleNamespace(label="mlp_bank", grad=grad, eff_lr=rates)
    reports = []
    for t in range(1, 675):
        rates.fill_(1)
        # Early reversal, flat middle window, last possible reversal.
        grad[MATRIX].fill_((-1)**t if t <= 410 or t >= 654 else -1)
        pulse(bank)
        row = pulse.record_loss(t, torch.tensor(float(t)), 1)
        if row:
            reports.append(row)
    return reports


class PulseTests(unittest.TestCase):
    def test_sweep_modes(self):
        for mode, start, scale in (("fixed", 386, .9), ("deep", 364, .75), ("boost", 364, 1.1)):
            row = simulate(mode, weak=mode == "fixed")
            self.assertEqual(row["start"], start)
            self.assertAlmostEqual(row["applied"][0] / row["base"][0], scale)
            self.assertEqual(simulate(mode, weak=True)["start"], 386 if mode == "fixed" else 0)

    def test_independent_windows_and_losses(self):
        rng = random.Random(1002)
        starts = [rng.randint(t+3, t+48) for t in (361, 518, 609)]
        for mode, expected in (("repeat", [364, 0, 657]), ("random3", starts), ("observe", [0]*3)):
            rows = series(mode, 1002)
            self.assertEqual([r["start"] for r in rows], expected)
            self.assertEqual([r["first_flag"] for r in rows], [364, 0, 657])
            for row, first in zip(rows, (361, 518, 609)):
                self.assertEqual(len(row["signal"]), 50)
                self.assertEqual(row[f"loss_from_{first-1}"], list(range(first-1, first+66)))
                self.assertEqual(row["count"], 2 if row["start"] else 0)

    def test_two_updates_first_and_last(self):
        for begin in (361, 386, 406):
            audit = simulate(flips_from=begin)
            self.assertEqual(audit["start"], begin + 3)
            self.assertEqual(audit["count"], 2)
            self.assertAlmostEqual(audit["cosine"], -1)
            self.assertAlmostEqual(audit["share"], .8)

    def test_miss_no_late_or_weak_trigger(self):
        for result in (simulate(flips_from=407), simulate(weak=True), simulate(flips_from=500)):
            self.assertEqual((result["start"], result["count"]), (0, 0))

    def test_random_is_independent(self):
        cpu_rng, py_rng = torch.get_rng_state(), random.getstate()
        for seed, t in [(1001, 367), (1002, 397)]:
            self.assertEqual(random_start(seed), t)
            self.assertEqual(simulate("random", seed, flips_from=500)["start"], t)
            self.assertEqual(simulate("random", seed)["start"], t)
        self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
        self.assertEqual(py_rng, random.getstate())

    def test_statistic_and_zero_gradient(self):
        g = torch.zeros(16, 1, 2, dtype=torch.bfloat16)
        p = torch.tensor([[1., 0.]])
        self.assertEqual(observation(g, p).tolist(), [0., 0., 0.])
        g[MATRIX, 0] = torch.tensor([-4., 3.])
        g[2, 0, 0] = 5
        self.assertEqual(observation(g, p).tolist(), [-.8, .5, 1.])
        self.assertEqual(observation(g, 0 * p)[2], 0.)

    def test_other_banks_passthrough(self):
        calls = []
        p = AdaptivePulse("adaptive", 999, calls.append, "cpu")
        p.update = 365
        for label in ("qk_bank", "vo_bank", "moe_bank"):
            p(SimpleNamespace(label=label))
        self.assertEqual(p.update, 365)
        self.assertEqual(len(calls), 3)
        with self.assertRaises(RuntimeError):
            p.audit()

    def test_wiring(self):
        root = Path(__file__).resolve().parents[1]
        src = (root / "train_gpt_rtx.py").read_text()
        self.assertLess(src.index("training_manager.reset("), src.index('if rtx.ADAPTIVE_PULSE != "off":'))
        self.assertLess(src.index("optimizer.bank_update = pulse"), src.index("for step in range(total_steps + 1)"))
        self.assertIn("2 * MLP_SLOT_OF_LAYER[10] != MATRIX", src)
        self.assertIn('os.environ.get("RTX_ADAPTIVE_PULSE", "off")',
                      (root / "track_1_short/portable/config.py").read_text())

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA runtime")
    def test_full_size_staged_cuda(self):
        for mode, start in (("adaptive", 364), ("random", 367), ("fixed", 386), ("deep", 364),
                            ("boost", 364), ("observe", 0), ("repeat", 364), ("random3", 367)):
            audit = simulate(mode, device="cuda", full=True)
            self.assertEqual(audit["start"], start)
            print(f"PULSE_CHECK mode={mode} start={start} duration={audit['count']} recovery=yes other_slots=unchanged")
