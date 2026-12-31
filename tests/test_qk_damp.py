"""CPU tests of idea 1 on the #461 port (branch experiment/qk-damp-461): upper-layer Q/K learning-rate damping,
track_1_short/portable/qk_damp.py.

Run: python -m unittest discover -s tests -p 'test_qk_damp.py' -v
"""
import ast
import os
import subprocess
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short.portable import qk_damp  # noqa: E402

TRAINER = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
GPT = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
BANK_ORDER = (0, 2, 5, 1, 8, 3, 10)
TOTAL = 1495


def fake_manager(chunk_size):
    qk = types.SimpleNamespace(label="qk_bank", optim="anvil", chunk_size=chunk_size, per_matrix_lr_mul=None,
                               lr_mul=1.0, lr=0.05)
    vo = types.SimpleNamespace(label="vo_bank", optim="anvil", chunk_size=2, per_matrix_lr_mul=None)
    return types.SimpleNamespace(optimizer=types.SimpleNamespace(param_cfgs={"qk": qk, "vo": vo})), qk, vo


class ScheduleTests(unittest.TestCase):
    def test_damped_then_linear_release_then_exactly_one(self):
        f = [qk_damp.damp_factor(s, TOTAL, 0.25, 0.04, 0.01) for s in range(TOTAL)]
        self.assertTrue(all(x == 0.25 for x in f[:60]))  # 59 / 1495 <= 0.04 < 60 / 1495
        self.assertTrue(0.25 < f[60] < f[74] < 1.0)
        self.assertTrue(all(x == 1.0 for x in f[75:]))   # 75 / 1495 >= 0.05
        self.assertEqual(f, sorted(f))
        self.assertAlmostEqual(qk_damp.damp_factor(67, TOTAL, 0.25, 0.04, 0.01),
                               0.25 + 0.75 * (67 / TOTAL - 0.04) / 0.01, places=12)

    def test_zero_ramp_is_a_step(self):
        f = [qk_damp.damp_factor(s, TOTAL, 0.25, 0.04, 0.0) for s in range(100)]
        self.assertEqual(f[59], 0.25)
        self.assertEqual(f[60], 1.0)


class MatrixTests(unittest.TestCase):
    def test_bank_order_and_groups_match_the_model(self):
        self.assertIn("ATTN_BANK_ORDER = sum(ATTN_WIDTH_GROUPS.values(), ())  # (0, 2, 5, 1, 8, 3, 10)", GPT)
        self.assertIn("qk_groups_per_slot = num_heads", GPT)
        self.assertIn('MODEL_KW = dict(vocab_size=50257, num_layers=11, num_heads=4', TRAINER)

    def test_layers_8_and_10_are_slots_4_and_6_q_and_k(self):
        self.assertEqual(qk_damp.damped_matrices((8, 10), BANK_ORDER, 4), (16, 17, 18, 19, 24, 25, 26, 27))
        self.assertEqual(qk_damp.damped_matrices((5,), BANK_ORDER, 4), (8, 9, 10, 11))
        with self.assertRaises(AssertionError):
            qk_damp.damped_matrices((4,), BANK_ORDER, 4)  # layer 4 has no attention


class ApplyTests(unittest.TestCase):
    def test_one_gpu_sets_only_the_damped_matrices(self):
        tm, qk, vo = fake_manager(48)
        d = qk_damp.QKDamp(tm, BANK_ORDER, 4, TOTAL, layers=(8, 10), factor=0.25, release=0.04, ramp=0.01)
        self.assertEqual(d.apply(0), 0.25)
        want = [0.25 if i in (16, 17, 18, 19, 24, 25, 26, 27) else 1.0 for i in range(48)]
        self.assertEqual(qk.per_matrix_lr_mul, want)
        self.assertIsNone(vo.per_matrix_lr_mul)
        d.apply(1000)
        self.assertEqual(qk.per_matrix_lr_mul, [1.0] * 48)
        # Released, the effective rates are the record's (stage_bank_scalars: lr_mul * m * lr, None -> m = 1.0).
        self.assertEqual([qk.lr_mul * m * qk.lr for m in qk.per_matrix_lr_mul], [qk.lr_mul * 1.0 * qk.lr] * 48)

    def test_sharded_ranks_use_global_indices(self):
        """8xH100 layout: 48 matrices, 6 per rank. Rank 2 owns 12-17 (16, 17 damped), rank 4 owns 24-29."""
        tm, qk, _ = fake_manager(6)
        qk_damp.QKDamp(tm, BANK_ORDER, 4, TOTAL, rank=2, layers=(8, 10)).apply(0)
        self.assertEqual(qk.per_matrix_lr_mul, [1.0, 1.0, 1.0, 1.0, 0.25, 0.25])
        tm, qk, _ = fake_manager(6)
        qk_damp.QKDamp(tm, BANK_ORDER, 4, TOTAL, rank=4, layers=(8, 10)).apply(0)
        self.assertEqual(qk.per_matrix_lr_mul, [0.25, 0.25, 0.25, 0.25, 1.0, 1.0])

    def test_refuses_a_bank_that_already_has_multipliers(self):
        tm, qk, _ = fake_manager(48)
        qk.per_matrix_lr_mul = [2.0] * 48
        with self.assertRaises(AssertionError):
            qk_damp.QKDamp(tm, BANK_ORDER, 4, TOTAL)

    def test_proof_line(self):
        tm, _, _ = fake_manager(48)
        line = qk_damp.QKDamp(tm, BANK_ORDER, 4, TOTAL, layers=(8, 10), factor=0.25, release=0.04,
                              ramp=0.01).describe()
        self.assertEqual(line, "QK_DAMP run layers=8,10 matrices=[16, 17, 18, 19, 24, 25, 26, 27] factor=0.25 "
                               "release=0.04 ramp=0.01 damped_steps=0-59 full_from=75 total_steps=1495")


class SwitchTests(unittest.TestCase):
    def read_knobs(self, **env):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("RTX_QK_DAMP")}
        clean.update(env)
        code = ("from track_1_short.portable import qk_damp as q; "
                "print(q.ENABLED, q.LAYERS, q.FACTOR, q.RELEASE, q.RAMP)")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=clean, capture_output=True, text=True,
                             check=True)
        return out.stdout.strip()

    def test_default_off_with_the_own_defaults(self):
        self.assertEqual(self.read_knobs(), "False (8, 10) 0.25 0.04 0.01")

    def test_knobs_reach_the_module(self):
        self.assertEqual(self.read_knobs(RTX_QK_DAMP="1", RTX_QK_DAMP_LAYERS="5,8,10", RTX_QK_DAMP_FACTOR="0.5",
                                         RTX_QK_DAMP_RELEASE="0.08", RTX_QK_DAMP_RAMP="0"),
                         "True (5, 8, 10) 0.5 0.08 0.0")


class WiringTests(unittest.TestCase):
    def test_applied_right_before_every_optimizer_step(self):
        tree = ast.parse(TRAINER)
        step = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "train_step")
        src = ast.get_source_segment(TRAINER, step)
        self.assertIn("        if self.qk_damp is not None:\n            self.qk_damp.apply(step)", src)
        self.assertLess(src.index("self.qk_damp.apply(step)"), src.index("tm.step_optimizers(step"))
        self.assertEqual(TRAINER.count("tm.step_optimizers("), 1)  # the only optimizer step (warmup included)

    def test_built_only_when_on_with_the_full_schedule_and_printed(self):
        self.assertIn("        self.qk_damp = None", TRAINER)
        self.assertIn("    if qk_damp.ENABLED:\n        trainer.qk_damp = qk_damp.QKDamp(training_manager, "
                      "ATTN_BANK_ORDER, MODEL_KW[\"num_heads\"], schedule.total_steps)\n"
                      "        print0(trainer.qk_damp.describe(), console=True)", TRAINER)


if __name__ == "__main__":
    unittest.main()
