import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
import zipfile

import numpy as np
import torch

from track_1_short.config import TRAINING_STAGES, LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, WS_POST_YARN_EXT
from track_1_short.schedule import TrainingSchedule
from track_1_short.portable.pulse_probe import BANKS, PulseProbe, master_weight, measure, summarize
from tools.pulse_archive import package, validate


def fixture(device="cpu"):
    schedule = TrainingSchedule(TRAINING_STAGES, 981, 20, torch.device("cpu"),
                                LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, WS_POST_YARN_EXT)
    opt = NS(banks={}, param_cfgs={}, world_size=1)
    for name in BANKS:
        p = torch.nn.Parameter(torch.ones(1, 2, 2, 2, dtype=torch.bfloat16, device=device))
        p.reshape = (2, 2, 2)  # real optimizer attaches a tuple with this name
        p.grad = torch.ones_like(p)
        opt.param_cfgs[p] = NS(label=name, optim="anvil", initial_lr=.023, lr_mul=1.5,
                               per_matrix_lr_mul=[1., 2.])
        opt.banks[name] = NS(p_slice=p.data.view(p.reshape), mantissa=torch.zeros(p.reshape, dtype=torch.uint16,
                                  device=device), velocity=torch.zeros(2, *p.reshape, device=device))
    return NS(optimizer=opt, schedule=schedule)


class PulseTests(unittest.TestCase):
    def directions(self, device):
        tm = fixture(device)
        bank = tm.optimizer.banks[BANKS[0]]
        param = next(iter(tm.optimizer.param_cfgs))
        bank.mantissa.fill_(4660)
        self.assertEqual(master_weight(bank)[0, 0, 0].item(), 1 + 4660 / 2**23)
        row, state = measure(param.grad, bank, None)
        first = summarize(row.cpu().numpy(), 16)
        self.assertEqual(first[4:], (None,) * 5)
        self.assertAlmostEqual(first[1], np.sqrt(8) / 2)
        bank.velocity[0].fill_(2)
        bank.velocity[1].fill_(-3)
        bank.p_slice.fill_(2)
        param.grad.fill_(-1)
        tensors = [param.data, param.grad, bank.velocity, bank.mantissa, *state]
        saved = [x.clone() for x in tensors]
        rng = torch.get_rng_state()
        row, _ = measure(param.grad, bank, state)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        vals = summarize(row.cpu().numpy(), 16)
        np.testing.assert_allclose(vals[4:], [-1., -1., 1., -1., 1.], atol=1e-6)
        for actual, expected in zip(tensors, saved):
            self.assertTrue(torch.equal(actual, expected))
        bank.p_slice.fill_(-2)
        self.assertEqual(master_weight(bank)[0, 0, 0].item(), -2 - 4660 / 2**22)

    def test_exact_directions_and_no_mutation(self):
        self.directions("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA")
    def test_cuda_directions(self):
        self.directions("cuda")

    def test_real_schedule_and_archive(self):
        tm = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            n = tm.schedule.total_steps
            probe = PulseProbe(tmp, 999, n, tm, [10240] * n)
            for i in range(n):
                stage, _ = tm.schedule.lookup(i)
                probe.observe(i, torch.tensor(3.5 * stage.batch_size))
                if i % 25 == 24:
                    probe.flush()
                for bank in tm.optimizer.banks.values():
                    bank.p_slice.sub_(0.03125)
                    bank.velocity.fill_(1)
            probe.finish()
            rows = validate(probe.stem, 999, 1049)
            self.assertEqual(len(rows), 4196)
            self.assertEqual([int(r["update"]) for r in rows[::4] if r["phase_update"] == "1"],
                             [1, 281, 596, 971, 1030])
            self.assertEqual(float(rows[0]["train_loss_per_token"]), 3.5)
            self.assertAlmostEqual(float(rows[-1]["max_active_lr"]), 3 * .023 * .3)
            self.assertEqual(float(rows[4]["cos_prev_move"]), 1.)
            self.assertEqual(rows[0]["cos_fast_slow"], "")
            arm = dict(commit="example", final_val_loss=3.3, training_seconds=710)
            report = dict(seed=999, baseline=arm, candidate=arm, order=["baseline", "candidate"],
                          loss_delta=0., seconds_delta=0.)
            with contextlib.redirect_stdout(io.StringIO()):
                package(directory, [report], n)
            with zipfile.ZipFile(directory / "pulse-pilot.zip") as z:
                self.assertEqual(set(z.namelist()), {"seed-999.csv", "seed-999.npz", "pairs.json", "README.md"})
            with self.assertRaises(FileExistsError):
                PulseProbe(tmp, 999, n, tm, [0] * n)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                validate(probe.stem, 999, n + 1)

    def test_missing_and_nonfinite(self):
        tm = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            probe = PulseProbe(tmp, 999, 2, tm, [0, 0])
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                probe.observe(1, torch.tensor(1.))
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                probe.finish()
            next(iter(tm.optimizer.param_cfgs)).grad.fill_(float("nan"))
            probe.observe(0, torch.tensor(1.))
            with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
                probe.flush()

    def test_wiring(self):
        source = (Path(__file__).resolve().parents[1] / "train_gpt_rtx.py").read_text()
        self.assertLess(source.index("training_manager.reset("), source.index("trainer.pulse_probe = PulseProbe("))
        self.assertIn("if rtx.PULSE_DIR:", source)
        self.assertLess(source.index("self.grads.release("), source.index("self.pulse_probe.observe("))
        self.assertLess(source.index("self.pulse_probe.observe("), source.index("tm.step_optimizers("))
        self.assertEqual(source.count("self.pulse_probe.observe("), 1)
