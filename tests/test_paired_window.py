"""CPU tests of the paired-layer reach cap (RTX_PAIRED_REACH, experiment/paired-window).

The knob narrows only the paired-head layers' FlexAttention mask (portable/attention.py paired_window /
build_window_masks): window min(ws_short, 2R) in their doubled positions = reach R tokens. Checked here:
reach 0 = the frozen baseline's build_window_masks (git show 5be1ba0) bit for bit, every BlockMask tensor and
the token mask, over several cu_seqlens and every stage window; with a cap the normal short / long masks are
still the baseline's bit for bit and the paired mask (block lists and mask_mod together) equals the reference
"same document, causal, q - k <= min(ws_short, 2R)" in doubled positions; no cap lets a query see another
document or a future token; the proof line; bad values fail at import; the smoke gate keeps the knob through
its RTX_* wipe; the model, schedule and data files are untouched. GPU integration: tests/check_rtx5090.py with
RTX_PAIRED_REACH set.
"""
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

from track_1_short.config import BLOCK_SIZE, TRAINING_STAGES, WS_POST_YARN_EXT  # noqa: E402
from track_1_short.portable import attention  # noqa: E402

BASELINE_COMMIT = "5be1ba0ca09293a007997cdce51c036bca3e89ae"
STAGE_WINDOWS = tuple((s.window_sizes[0] * BLOCK_SIZE, s.window_sizes[1] * BLOCK_SIZE) for s in TRAINING_STAGES)
VAL_WINDOWS = (TRAINING_STAGES[-1].window_sizes[0] * BLOCK_SIZE, WS_POST_YARN_EXT * BLOCK_SIZE)
ALL_WINDOWS = tuple(dict.fromkeys(STAGE_WINDOWS + (VAL_WINDOWS,)))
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
    cu_seqlens(NUM_TOKENS, [NUM_TOKENS]),                    # one document
    cu_seqlens(NUM_TOKENS, [300, 301, 700, NUM_TOKENS]),     # a one-token document
    cu_seqlens(NUM_TOKENS, random_ends(NUM_TOKENS, 0)),
    cu_seqlens(NUM_TOKENS, random_ends(NUM_TOKENS, 1, max_len=60)),
)


def baseline_attention():
    """The frozen baseline's portable/attention.py, loaded from git."""
    src = subprocess.run(["git", "show", f"{BASELINE_COMMIT}:track_1_short/portable/attention.py"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    path = Path(tempfile.mkdtemp()) / "baseline_attention.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("baseline_attention", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def token_mask(bm, length):
    """The [length, length] token mask a BlockMask computes: full blocks all True, partial blocks by mask_mod."""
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


class PairedWindowTest(unittest.TestCase):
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

    def test_paired_window_values(self):
        self.assertEqual(attention.paired_window(768, 0), 768)
        self.assertEqual(attention.paired_window(768, 128), 256)
        self.assertEqual(attention.paired_window(128, 128), 128)  # never wider than the record
        self.assertEqual(attention.paired_window(384, 64), 128)
        with self.assertRaises(ValueError):
            attention.paired_window(768, -64)

    def test_reach_zero_is_baseline_bit_for_bit(self):
        for table in TABLES:
            for ws_short, ws_long in ALL_WINDOWS:
                new = attention.build_window_masks(table, NUM_TOKENS, ws_short, ws_long, paired_reach=0)
                old = self.base.build_window_masks(table, NUM_TOKENS, ws_short, ws_long)
                for a, b, length in zip(new, old, (NUM_TOKENS, NUM_TOKENS, 2 * NUM_TOKENS)):
                    self.assert_same_mask(a, b)
                    self.assertTrue(torch.equal(token_mask(a, length), token_mask(b, length)))

    def test_default_reads_environment_off(self):
        with patch.object(attention.portable_config, "PAIRED_REACH", 0):
            new = attention.build_window_masks(TABLES[2], NUM_TOKENS, *VAL_WINDOWS)
        old = self.base.build_window_masks(TABLES[2], NUM_TOKENS, *VAL_WINDOWS)
        for a, b in zip(new, old):
            self.assert_same_mask(a, b)
        with patch.object(attention.portable_config, "PAIRED_REACH", 64):
            capped = attention.build_window_masks(TABLES[2], NUM_TOKENS, *VAL_WINDOWS)
        self.assertFalse(torch.equal(capped[2].kv_num_blocks, old[2].kv_num_blocks))

    def test_cap_changes_only_the_paired_mask(self):
        for reach in (64, 128, 192):
            for table in TABLES:
                for ws_short, ws_long in ALL_WINDOWS:
                    new = attention.build_window_masks(table, NUM_TOKENS, ws_short, ws_long, paired_reach=reach)
                    old = self.base.build_window_masks(table, NUM_TOKENS, ws_short, ws_long)
                    self.assert_same_mask(new[0], old[0])
                    self.assert_same_mask(new[1], old[1])
                    doc = attention.document_ids_from_seqlens(table, NUM_TOKENS).repeat_interleave(2)
                    window = min(ws_short, 2 * reach)
                    got = token_mask(new[2], 2 * NUM_TOKENS)
                    self.assertTrue(torch.equal(got, reference(doc, window)), (reach, ws_short))
                    # never more than the record's paired mask, never another document or a future key
                    self.assertFalse((got & ~token_mask(old[2], 2 * NUM_TOKENS)).any())

    def test_cap_reach_in_tokens(self):
        # doubled position 2t + s at reach R sees tokens t - R .. t of its document (both copies at the edge allowed
        # by the window): with one document, the oldest visible token from the last copy of token t is t - R.
        table = TABLES[0]
        for reach in (64, 128):
            m = attention.build_window_masks(table, NUM_TOKENS, *VAL_WINDOWS, paired_reach=reach)[2]
            dense = token_mask(m, 2 * NUM_TOKENS)
            q = 2 * 900 + 1
            oldest = int(torch.nonzero(dense[q])[0, 0])
            self.assertEqual(900 - oldest // 2, reach)

    def knobs(self, reach=0, stages=(), val=None, short=0):
        c = attention.portable_config
        return patch.multiple(c, PAIRED_REACH=reach, PAIRED_REACH_STAGES=stages, PAIRED_REACH_VAL=val, SHORT_REACH=short)

    def test_proof_line(self):
        with self.knobs(reach=128):
            self.assertTrue(attention.reach_active())
            self.assertEqual(attention.reach_proof_line(),
                             "RTX_REACH paired=64,128,128,128,128 paired_val=128 short=128,384,640,640,768 "
                             "short_val=768 record_paired=64,192,320,320,384 record_short=128,384,640,640,768 yarn=record")
        with self.knobs(reach=64, val=0):
            self.assertIn("paired=64,64,64,64,64 paired_val=384 ", attention.reach_proof_line())
        with self.knobs(stages=(64, 64, 64, 128, 128)):
            self.assertIn("paired=64,64,64,128,128 paired_val=128 ", attention.reach_proof_line())
        with self.knobs(short=384):
            self.assertIn("paired=64,192,320,320,384 paired_val=384 short=128,384,384,384,384 short_val=384 ",
                          attention.reach_proof_line())
        with self.knobs():
            self.assertFalse(attention.reach_active())

    def test_stage_and_val_reaches(self):
        with self.knobs(reach=128):
            self.assertEqual(attention.paired_stage_reaches(), (128,) * 5)
            self.assertEqual(attention.paired_val_reach(), 128)
        with self.knobs(reach=64, val=0):
            self.assertEqual(attention.paired_stage_reaches(), (64,) * 5)
            self.assertEqual(attention.paired_val_reach(), 0)
        with self.knobs(stages=(64, 64, 64, 128, 128)):
            self.assertEqual(attention.paired_val_reach(), 128)
        with self.knobs(stages=(64, 128)), self.assertRaises(AssertionError):
            attention.paired_stage_reaches()

    def test_stage_index_follows_the_schedule(self):
        # schedule.lookup must hand back the TRAINING_STAGES objects themselves (stage_index matches by identity)
        from track_1_short.config import LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE
        from track_1_short.schedule import TrainingSchedule
        sched = TrainingSchedule(TRAINING_STAGES, 1000, 40, device=torch.device("cpu"), cooldown_frac=LR_COOLDOWN_FRAC,
                                 split_embed_stage=SPLIT_EMBED_STAGE, ws_post_yarn_ext=WS_POST_YARN_EXT)
        seen = [attention.stage_index(sched.lookup(step)[0]) for step in range(sched.total_steps)]
        self.assertEqual(seen, sorted(seen))
        self.assertEqual(sorted(set(seen)), list(range(len(TRAINING_STAGES))))
        for i, (start, end) in enumerate(sched.boundaries):
            self.assertEqual({attention.stage_index(sched.lookup(t)[0]) for t in range(start, end)}, {i})

    def test_short_cap_changes_only_the_short_mask(self):
        for reach in (128, 384):
            for table in TABLES:
                for ws_short, ws_long in ALL_WINDOWS:
                    new = attention.build_window_masks(table, NUM_TOKENS, ws_short, ws_long, paired_reach=0,
                                                       short_reach=reach)
                    old = self.base.build_window_masks(table, NUM_TOKENS, ws_short, ws_long)
                    self.assert_same_mask(new[1], old[1])
                    self.assert_same_mask(new[2], old[2])
                    doc = attention.document_ids_from_seqlens(table, NUM_TOKENS)
                    got = token_mask(new[0], NUM_TOKENS)
                    self.assertTrue(torch.equal(got, reference(doc, min(ws_short, reach))), (reach, ws_short))
                    self.assertFalse((got & ~token_mask(old[0], NUM_TOKENS)).any())
        with self.knobs(short=0):
            for ws_short, ws_long in ALL_WINDOWS:
                new = attention.build_window_masks(TABLES[2], NUM_TOKENS, ws_short, ws_long, paired_reach=0)
                old = self.base.build_window_masks(TABLES[2], NUM_TOKENS, ws_short, ws_long)
                for a, b in zip(new, old):
                    self.assert_same_mask(a, b)

    def test_trainer_wiring(self):
        # train_gpt_rtx.py: training masks take the stage's paired reach, every validation forward the val reach
        src = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        self.assertEqual(src.count("build_window_masks("), 3)
        self.assertIn("paired_reach = paired_stage_reaches()[stage_index(stage)]", src)
        self.assertIn("windows.ws_short, windows.ws_long, paired_reach)", src)
        self.assertEqual(src.count("cfg.ws_short, cfg.ws_long, paired_val_reach())"), 2)
        self.assertEqual(src.count("trainer.train_step(step, batches, "), 2)
        self.assertIn("trainer.train_step(step, batches, warmup_tables, stage)", src)
        self.assertIn("trainer.train_step(step, batches, tables, stage)", src)

    def test_bad_values_fail_at_import(self):
        bad = [dict(RTX_PAIRED_REACH=v) for v in ("100", "-64", "abc")] + [
            dict(RTX_PAIRED_REACH_STAGES="64,64,100,128,128"), dict(RTX_PAIRED_REACH_VAL="100"),
            dict(RTX_SHORT_REACH="-128"), dict(RTX_SHORT_REACH="200"),
            dict(RTX_PAIRED_REACH="64", RTX_PAIRED_REACH_STAGES="64,64,64,128,128")]
        for extra in bad:
            env = dict(os.environ, PYTHONPATH=str(ROOT), **extra)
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
        knobs = {"RTX_PAIRED_REACH": "128", "RTX_PAIRED_REACH_STAGES": "64,64,64,128,128", "RTX_PAIRED_REACH_VAL": "0",
                 "RTX_SHORT_REACH": "384"}
        with patch.dict(os.environ, {**knobs, "RTX_STALE_DEBUG": "1"}, clear=False):
            self.assertEqual(check_rtx5090.configure(args), 128)
            for k, v in knobs.items():
                self.assertEqual(os.environ[k], v)
            self.assertNotIn("RTX_STALE_DEBUG", os.environ)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RTX_PAIRED_REACH", None)
            self.assertEqual(check_rtx5090.configure(args), 0)

    def test_smoke_gate_wrapper_matches_train_step(self):
        # tests/check_rtx5090.py replaces Trainer.train_step with checked_step; it must take every argument the
        # trainer passes (the 2026-12-04 gate failed on the added `stage`: "takes 4 positional arguments but 5").
        import ast
        def args_of(path, name):
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
            return next(n.args for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
        step = args_of("train_gpt_rtx.py", "train_step")
        wrapper = args_of("tests/check_rtx5090.py", "checked_step")
        self.assertTrue(wrapper.vararg is not None or len(wrapper.args) >= len(step.args))
        src = (ROOT / "tests/check_rtx5090.py").read_text(encoding="utf-8")
        self.assertIn("original_step(instance, step, batches, tables, *rest)", src)

    def test_untouched_files(self):
        # model/attention.py and model/gpt.py carry the convolution knob (tests/test_paired_conv.py checks
        # that its off path is the baseline's module bit for bit).
        untouched = ["track_1_short/model/layers.py", "track_1_short/model/prefix_prediction.py",
                     "track_1_short/schedule.py", "track_1_short/config.py",
                     "track_1_short/data.py", "track_1_short/portable/data.py", "track_1_short/perf"]
        r = subprocess.run(["git", "diff", "--name-only", BASELINE_COMMIT, "--", *untouched], cwd=ROOT,
                           capture_output=True, text=True, check=True)
        self.assertEqual(r.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()
