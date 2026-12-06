"""CPU tests of the paired-layer reach cap on the PR #414 port (RTX_PAIRED_REACH, experiment/pr-paired-window).

The knob narrows only the paired-head layers' FlexAttention masks (portable/attention.py paired_window) and their
SSMax visible-key cap (model/gpt.py update_ssmax_window). Checked here: reach 0 = the frozen pr-baseline's
build_window_masks and build_training_window_masks (git show 69b98a8) bit for bit, over several cu_seqlens and
every stage's windows, truncated backward included; with a cap the normal short / long masks are still
pr-baseline's bit for bit and the paired mask equals the reference "same document, causal, q - k <= min(ws_short,
2R)" in doubled positions, in the forward and, after enter_backward(), in the backward (its own truncation only
where the record's backward window is narrower than the cap); the SSMax paired cap follows the window; the proof
line; bad values fail at import; the smoke gate keeps the knob; only the expected files changed.
RTX_PAIRED_REACH_STAGES (one reach per stage): resolution, stage lookup by schedule, proof line, the training manager's
SSMax update where only the reach changes (taper), the trainer's mask wiring. GPU integration:
tests/check_rtx5090.py with the knob set (tools/run_pair.py runs it as the gate).
"""
import ast
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short.config import BLOCK_SIZE, TRAINING_STAGES, WS_POST_YARN_EXT, short_bwd_window_tokens  # noqa: E402
from track_1_short.portable import attention  # noqa: E402

BASELINE_COMMIT = "69b98a81ac8ea1e2cc57a5406835daa33b6ba146"
# (ws_short, ws_long, ws_short_bwd) of every training stage, then the final validation's (no truncation).
STAGE_WINDOWS = tuple((s.window_sizes[0] * BLOCK_SIZE, s.window_sizes[1] * BLOCK_SIZE, short_bwd_window_tokens(s))
                      for s in TRAINING_STAGES)
VAL_WINDOWS = (TRAINING_STAGES[-1].window_sizes[0] * BLOCK_SIZE, WS_POST_YARN_EXT * BLOCK_SIZE)
MASK_FIELDS = ("kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices",
               "q_num_blocks", "q_indices", "full_q_num_blocks", "full_q_indices")
CU_ROWS = 64
NUM_TOKENS = 1024


def cu_seqlens(num_tokens, ends):
    table = torch.full((CU_ROWS,), num_tokens, dtype=torch.int32)
    table[0] = 0
    table[1:len(ends) + 1] = torch.tensor(ends, dtype=torch.int32)
    return table


def random_ends(num_tokens, seed, max_len=400):
    g = torch.Generator().manual_seed(seed)
    ends, pos = [], 0
    while True:
        pos += int(torch.randint(1, max_len, (1,), generator=g))
        if pos >= num_tokens or len(ends) == CU_ROWS - 3:
            return ends + [num_tokens]
        ends.append(pos)


TABLES = (
    cu_seqlens(NUM_TOKENS, [NUM_TOKENS]),
    cu_seqlens(NUM_TOKENS, [300, 301, 700, NUM_TOKENS]),
    cu_seqlens(NUM_TOKENS, random_ends(NUM_TOKENS, 0)),
    cu_seqlens(NUM_TOKENS, random_ends(NUM_TOKENS, 1, max_len=60)),
)


def baseline_attention():
    """The frozen pr-baseline's portable/attention.py, loaded from git."""
    src = subprocess.run(["git", "show", f"{BASELINE_COMMIT}:track_1_short/portable/attention.py"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    path = Path(tempfile.mkdtemp()) / "pr_baseline_attention.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("pr_baseline_attention", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def token_mask(bm, length):
    """The [length, length] token mask a BlockMask computes now: full blocks all True, partial blocks by mask_mod."""
    nb = length // attention.BLOCK_SIZE
    out = torch.zeros(length, length, dtype=torch.bool)
    kv_num, kv_idx = bm.kv_num_blocks[0, 0], bm.kv_indices[0, 0]
    full_num, full_idx = bm.full_kv_num_blocks[0, 0], bm.full_kv_indices[0, 0]
    b = attention.BLOCK_SIZE
    for qb in range(nb):
        q = torch.arange(qb * b, (qb + 1) * b)
        for kb in kv_idx[qb, :kv_num[qb]].tolist():
            k = torch.arange(kb * b, (kb + 1) * b)
            out[qb * b:(qb + 1) * b, kb * b:(kb + 1) * b] = bm.mask_mod(0, 0, q[:, None], k[None, :])
        for kb in full_idx[qb, :full_num[qb]].tolist():
            out[qb * b:(qb + 1) * b, kb * b:(kb + 1) * b] = True
    return out


def reference(doc, window):
    i = torch.arange(doc.numel())
    return (i[:, None] >= i[None, :]) & (i[:, None] - i[None, :] <= window) & (doc[:, None] == doc[None, :])


def scalars(window):
    """The device window scalars a training build returned (None, one ShortWindow or ShortWindows)."""
    if window is None:
        return []
    return list(getattr(window, "windows", (window,)))


class PrPairedWindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = baseline_attention()

    def assert_same_mask(self, a, b):
        for f in MASK_FIELDS:
            ta, tb = getattr(a, f), getattr(b, f)
            self.assertEqual(ta is None, tb is None, f)
            if ta is not None:
                self.assertTrue(torch.equal(ta, tb), f)
        self.assertEqual(a.seq_lengths, b.seq_lengths)

    def assert_same_tokens(self, a, b, length):
        self.assertTrue(torch.equal(token_mask(a, length), token_mask(b, length)))

    def test_paired_window_values(self):
        self.assertEqual(attention.paired_window(768, 0), 768)
        self.assertEqual(attention.paired_window(768, 128), 256)
        self.assertEqual(attention.paired_window(128, 128), 128)
        self.assertEqual(attention.paired_window(384, 64), 128)
        with self.assertRaises(ValueError):
            attention.paired_window(768, -64)

    def test_reach_zero_is_baseline_bit_for_bit(self):
        lengths = (NUM_TOKENS, NUM_TOKENS, 2 * NUM_TOKENS)
        for table in TABLES:
            new = attention.build_window_masks(table, NUM_TOKENS, *VAL_WINDOWS, paired_reach=0)
            old = self.base.build_window_masks(table, NUM_TOKENS, *VAL_WINDOWS)
            for a, b, n in zip(new, old, lengths):
                self.assert_same_mask(a, b)
                self.assert_same_tokens(a, b, n)
            for ws_short, ws_long, bwd in STAGE_WINDOWS:
                new, wn = attention.build_training_window_masks(table, NUM_TOKENS, ws_short, ws_long, bwd, paired_reach=0)
                old, wo = self.base.build_training_window_masks(table, NUM_TOKENS, ws_short, ws_long, bwd)
                self.assertEqual(wn is None, wo is None)
                self.assertTrue(wn is None or isinstance(wn, attention.ShortWindow))  # one scalar, as the record
                for a, b, n in zip(new, old, lengths):
                    self.assert_same_mask(a, b)
                    self.assert_same_tokens(a, b, n)
                if wn is not None:
                    wn.enter_backward()
                    wo.enter_backward()
                    for a, b, n in zip(new, old, lengths):
                        self.assert_same_tokens(a, b, n)

    def test_default_reads_environment(self):
        with patch.object(attention.portable_config, "PAIRED_REACH", 0):
            new = attention.build_window_masks(TABLES[2], NUM_TOKENS, *VAL_WINDOWS)
        old = self.base.build_window_masks(TABLES[2], NUM_TOKENS, *VAL_WINDOWS)
        for a, b in zip(new, old):
            self.assert_same_mask(a, b)
        with patch.object(attention.portable_config, "PAIRED_REACH", 64):
            capped = attention.build_window_masks(TABLES[2], NUM_TOKENS, *VAL_WINDOWS)
            trained, _ = attention.build_training_window_masks(TABLES[2], NUM_TOKENS, *STAGE_WINDOWS[2])
        self.assertFalse(torch.equal(capped[2].kv_num_blocks, old[2].kv_num_blocks))
        doc = attention.document_ids_from_seqlens(TABLES[2], NUM_TOKENS).repeat_interleave(2)
        self.assertTrue(torch.equal(token_mask(trained[2], 2 * NUM_TOKENS), reference(doc, 128)))

    def test_cap_changes_only_the_paired_mask(self):
        for reach in (64, 128, 192, 256):
            for table in TABLES:
                doc = attention.document_ids_from_seqlens(table, NUM_TOKENS).repeat_interleave(2)
                # validation
                new = attention.build_window_masks(table, NUM_TOKENS, *VAL_WINDOWS, paired_reach=reach)
                old = self.base.build_window_masks(table, NUM_TOKENS, *VAL_WINDOWS)
                self.assert_same_mask(new[0], old[0])
                self.assert_same_mask(new[1], old[1])
                capped = min(VAL_WINDOWS[0], 2 * reach)
                self.assertTrue(torch.equal(token_mask(new[2], 2 * NUM_TOKENS), reference(doc, capped)))
                # training, forward then backward
                for ws_short, ws_long, bwd in STAGE_WINDOWS:
                    new, wn = attention.build_training_window_masks(table, NUM_TOKENS, ws_short, ws_long, bwd,
                                                                    paired_reach=reach)
                    old, wo = self.base.build_training_window_masks(table, NUM_TOKENS, ws_short, ws_long, bwd)
                    capped = min(ws_short, 2 * reach)
                    self.assert_same_mask(new[0], old[0])
                    self.assert_same_mask(new[1], old[1])
                    got = token_mask(new[2], 2 * NUM_TOKENS)
                    self.assertTrue(torch.equal(got, reference(doc, capped)), (reach, ws_short, "fwd"))
                    self.assertFalse((got & ~token_mask(old[2], 2 * NUM_TOKENS)).any())
                    # one scalar for the normal mask when it truncates, a second only if the paired cap is wider
                    # than the backward window
                    expected = (0 if wo is None else 1) + (1 if wo is not None and bwd < capped < ws_short else 0)
                    self.assertEqual(len(scalars(wn)), expected, (reach, ws_short, bwd))
                    if wn is not None:
                        wn.enter_backward()
                        wo.enter_backward()
                        self.assert_same_tokens(new[0], old[0], NUM_TOKENS)
                        got = token_mask(new[2], 2 * NUM_TOKENS)
                        self.assertTrue(torch.equal(got, reference(doc, min(capped, bwd))), (reach, ws_short, "bwd"))

    def test_candidate_points_never_truncate_the_paired_backward(self):
        # R = 64 and 128 (the 2026-12-04 candidates): the cap is at least as narrow as every stage's backward window
        for reach in (64, 128):
            for ws_short, ws_long, bwd in STAGE_WINDOWS:
                _, window = attention.build_training_window_masks(TABLES[2], NUM_TOKENS, ws_short, ws_long, bwd,
                                                                  paired_reach=reach)
                self.assertLessEqual(len(scalars(window)), 1)

    def test_ssmax_cap_follows_the_window(self):
        # model/gpt.py needs triton to import; run update_ssmax_window's own source against a stub module state
        tree = ast.parse((ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8"))
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "update_ssmax_window")
        for reach, expected in ((0, (640.0, 640.0, 1408.0)), (128, (640.0, 256.0, 1408.0)),
                                (64, (640.0, 128.0, 1408.0)), (512, (640.0, 640.0, 1408.0))):
            scope = {"torch": torch, "portable_config": SimpleNamespace(PAIRED_REACH=reach)}
            exec(compile(ast.Module(body=[fn], type_ignores=[]), "gpt.py", "exec"), scope)
            model = SimpleNamespace(_ssmax_cap=torch.zeros(3))
            scope["update_ssmax_window"](model, 640, 1408)
            self.assertEqual(tuple(model._ssmax_cap.tolist()), expected, reach)
            # an explicit stage reach (RTX_PAIRED_REACH_STAGES) wins over the environment's
            scope["update_ssmax_window"](model, 640, 1408, 64)
            self.assertEqual(tuple(model._ssmax_cap.tolist()), (640.0, 128.0, 1408.0), reach)
            scope["update_ssmax_window"](model, 640, 1408, 0)
            self.assertEqual(tuple(model._ssmax_cap.tolist()), (640.0, 640.0, 1408.0), reach)

    def test_proof_line(self):
        line = attention.paired_reach_proof_line(128)
        self.assertEqual(line, "RTX_PAIRED_REACH=128 paired_reach stages=64,128,128,128,128 val=128 "
                               "record=64,192,320,320,384 layers=paired yarn=record ssmax_cap=capped")
        self.assertIn("stages=64,64,64,64,64 val=64", attention.paired_reach_proof_line(64))

    def test_bad_values_fail_at_import(self):
        for value in ("100", "-64", "abc"):
            env = dict(os.environ, RTX_PAIRED_REACH=value, PYTHONPATH=str(ROOT))
            r = subprocess.run([sys.executable, "-c", "import track_1_short.portable.config"], cwd=ROOT, env=env,
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0, value)
        for extra in (dict(RTX_PAIRED_REACH_STAGES="64,64,100,128,128"), dict(RTX_PAIRED_REACH_STAGES="64,-64"),
                      dict(RTX_PAIRED_REACH="64", RTX_PAIRED_REACH_STAGES="64,64,64,128,128")):
            env = dict(os.environ, PYTHONPATH=str(ROOT), **extra)
            env.pop("RTX_PAIRED_REACH", None) if "RTX_PAIRED_REACH" not in extra else None
            r = subprocess.run([sys.executable, "-c", "import track_1_short.portable.config"], cwd=ROOT, env=env,
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0, extra)
        env = dict(os.environ, RTX_PAIRED_REACH="128", PYTHONPATH=str(ROOT))
        r = subprocess.run([sys.executable, "-c", "import track_1_short.portable.config as c; print(c.PAIRED_REACH)"],
                           cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), "128", r.stderr)

    def test_smoke_gate_keeps_the_knob(self):
        sys.path.insert(0, str(ROOT / "tests"))
        import check_rtx5090
        args = SimpleNamespace(seed=999, val_seq_len=65536)
        with patch.dict(os.environ, {"RTX_PAIRED_REACH": "128", "RTX_STALE_DEBUG": "1"}, clear=False):
            self.assertEqual(check_rtx5090.configure(args), 128)
            self.assertEqual(os.environ["RTX_PAIRED_REACH"], "128")
            self.assertNotIn("RTX_STALE_DEBUG", os.environ)
        with patch.dict(os.environ, {"RTX_PAIRED_REACH_STAGES": "64,64,64,128,128"}, clear=False):
            os.environ.pop("RTX_PAIRED_REACH", None)
            self.assertEqual(check_rtx5090.configure(args), 0)
            self.assertEqual(os.environ["RTX_PAIRED_REACH_STAGES"], "64,64,64,128,128")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RTX_PAIRED_REACH", None)
            os.environ.pop("RTX_PAIRED_REACH_STAGES", None)
            self.assertEqual(check_rtx5090.configure(args), 0)

    def test_only_expected_files_changed(self):
        r = subprocess.run(["git", "diff", "--name-only", BASELINE_COMMIT], cwd=ROOT, capture_output=True, text=True,
                           check=True)
        allowed = {"tools/run_pair.py", "tests/check_rtx5090.py", "tests/test_pr_paired_window.py", "train_gpt_rtx.py",
                   "track_1_short/model/gpt.py", "track_1_short/portable/attention.py",
                   "track_1_short/portable/config.py", "track_1_short/training.py", "docs/pr-paired-window.md"}
        self.assertLessEqual(set(r.stdout.split()), allowed)

    # ---- RTX_PAIRED_REACH_STAGES ----
    SCHEDULE = (64, 64, 64, 128, 128)

    def config(self, reach=0, stages=()):
        return patch.multiple(attention.portable_config, PAIRED_REACH=reach, PAIRED_REACH_STAGES=stages)

    def test_stage_reaches_resolution(self):
        with self.config():
            self.assertEqual(attention.paired_stage_reaches(), (0,) * 5)
            self.assertFalse(attention.reach_active())
        with self.config(reach=128):
            self.assertEqual(attention.paired_stage_reaches(), (128,) * 5)
            self.assertEqual(attention.paired_val_reach(), 128)
        with self.config(stages=self.SCHEDULE):
            self.assertEqual(attention.paired_stage_reaches(), self.SCHEDULE)
            self.assertEqual(attention.paired_val_reach(), 128)
            self.assertEqual([attention.stage_paired_reach(s) for s in TRAINING_STAGES], list(self.SCHEDULE))
            self.assertTrue(attention.reach_active())
        with self.config(stages=(64, 128)), self.assertRaises(AssertionError):
            attention.paired_stage_reaches()

    def test_stage_index_follows_the_schedule(self):
        # schedule.lookup must hand back the TRAINING_STAGES objects themselves (stage_index matches by identity)
        from track_1_short.config import LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE
        from track_1_short.schedule import TrainingSchedule
        sched = TrainingSchedule(TRAINING_STAGES, 981, 20, device=torch.device("cpu"), cooldown_frac=LR_COOLDOWN_FRAC,
                                 split_embed_stage=SPLIT_EMBED_STAGE, ws_post_yarn_ext=WS_POST_YARN_EXT)
        self.assertEqual(sched.total_steps, 1049)
        for i, (start, end) in enumerate(sched.boundaries):
            self.assertEqual({attention.stage_index(sched.lookup(t)[0]) for t in range(start, end)}, {i})

    def test_stages_proof_line(self):
        with self.config(stages=self.SCHEDULE):
            self.assertEqual(attention.paired_reach_proof_line(),
                             "RTX_PAIRED_REACH_STAGES=64,64,64,128,128 paired_reach stages=64,64,64,128,128 val=128 "
                             "record=64,192,320,320,384 layers=paired yarn=record ssmax_cap=capped")
        with self.config(reach=128):  # the single-reach line is unchanged
            self.assertEqual(attention.paired_reach_proof_line(), attention.paired_reach_proof_line(128))

    def test_schedule_masks_and_exact_paired_backward(self):
        # every stage's training masks at its scheduled reach: paired mask = reference, never truncated
        for (ws_short, ws_long, bwd), reach in zip(STAGE_WINDOWS, self.SCHEDULE):
            for table in TABLES:
                masks, window = attention.build_training_window_masks(table, NUM_TOKENS, ws_short, ws_long, bwd,
                                                                      paired_reach=reach)
                self.assertLessEqual(len(scalars(window)), 1)
                doc = attention.document_ids_from_seqlens(table, NUM_TOKENS).repeat_interleave(2)
                self.assertTrue(torch.equal(token_mask(masks[2], 2 * NUM_TOKENS), reference(doc, min(ws_short, 2 * reach))))

    def manager_methods(self):
        """training.py's advance_schedule / reset / apply_final_ws_ext, run against stubs (it needs triton to import)."""
        tree = ast.parse((ROOT / "track_1_short/training.py").read_text(encoding="utf-8"))
        cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and
                   any(isinstance(f, ast.FunctionDef) and f.name == "advance_schedule" for f in n.body))
        fns = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name in ("advance_schedule", "apply_final_ws_ext")]
        scope = {"BLOCK_SIZE": BLOCK_SIZE, "short_bwd_window_tokens": short_bwd_window_tokens,
                 "stage_paired_reach": attention.stage_paired_reach, "paired_val_reach": attention.paired_val_reach}
        exec(compile(ast.Module(body=fns, type_ignores=[]), "training.py", "exec"), scope)
        return scope

    def test_manager_updates_ssmax_where_only_the_reach_changes(self):
        calls = []
        yarn = SimpleNamespace(apply=lambda *a: None)
        model = SimpleNamespace(yarn=yarn, yarn_paired_head=yarn, yarn_wide=yarn,
                                update_ssmax_window=lambda s, l, r=None: calls.append((s, l, r)))
        sched = SimpleNamespace(lookup=lambda step: (TRAINING_STAGES[step], None), mtp_weights={i: 0 for i in range(5)},
                                prefix_weights={i: 0 for i in range(5)}, ws_post_yarn_ext=WS_POST_YARN_EXT)
        with self.config(stages=self.SCHEDULE):
            scope = self.manager_methods()
            first = TRAINING_STAGES[0]
            tm = SimpleNamespace(model=model, schedule=sched, ws_short=first.window_sizes[0], ws_long=first.window_sizes[1],
                                 paired_reach=64)
            for step in range(1, 5):  # stage transitions 0->1 .. 3->4 (the taper start keeps the windows)
                scope["advance_schedule"](tm, step)
                self.assertEqual(tm.paired_reach, self.SCHEDULE[step])
            scope["apply_final_ws_ext"](tm)
        w = [s.window_sizes for s in TRAINING_STAGES]
        self.assertEqual(calls, [(w[1][0] * 128, w[1][1] * 128, 64), (w[2][0] * 128, w[2][1] * 128, 64),
                                 (w[3][0] * 128, w[3][1] * 128, 128),  # stage 2 -> 3: same windows, new reach
                                 (w[4][0] * 128, w[4][1] * 128, 128),
                                 (w[4][0] * 128, WS_POST_YARN_EXT * 128, 128)])

    def test_manager_reset_and_trainer_wiring(self):
        src = (ROOT / "track_1_short/training.py").read_text(encoding="utf-8")
        self.assertIn("self.paired_reach = stage_paired_reach(stage)\n        self.model.update_ssmax_window("
                      "self.ws_short * BLOCK_SIZE, self.ws_long * BLOCK_SIZE, self.paired_reach)", src)
        trainer = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        self.assertIn("windows.ws_long, windows.ws_short_bwd, tm.paired_reach)", trainer)
        self.assertEqual(trainer.count("cfg.ws_short, cfg.ws_long, paired_val_reach())"), 2)
        self.assertEqual(trainer.count("build_window_masks("), 2)  # preflight + validation
        self.assertEqual(trainer.count("build_training_window_masks(batch"), 1)
        self.assertIn("if reach_active():\n        print0(paired_reach_proof_line(), console=True)", trainer)


if __name__ == "__main__":
    unittest.main()
