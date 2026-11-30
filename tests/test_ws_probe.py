"""CPU tests of the window ceiling probe (RTX_WS_PROBE, experiment/ws-probe).

The probe widens the FlexAttention masks only (portable/attention.py probe_windows / build_window_masks):
long = the short and paired masks reach ws_long tokens; cap = all three reach VIRTUAL_SEQ_CAP (2560).
Checked here: off = the frozen baseline's build_window_masks (git show 5be1ba0) bit for bit, every BlockMask
tensor and the token mask, over several cu_seqlens and every stage window; long / cap token masks (block lists
and mask_mod together) equal a reference "same document, causal, q - k <= reach", the paired layers' masks in
token units; no mode lets a query see another document or a future token; the trainer's window schedule drives
the same Yarn.apply calls, rotary tables, attn_scale and forward windows (bm_size) in every mode; unknown values
fail at import; the smoke gate keeps the knob through its RTX_* wipe; the files the probe must not touch are
untouched. GPU integration: tests/check_rtx5090.py with RTX_WS_PROBE=cap or long.
"""
import contextlib
import functools
import importlib
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch

from track_1_short.config import BLOCK_SIZE, TRAINING_STAGES, VIRTUAL_SEQ_CAP, WS_POST_YARN_EXT
from track_1_short.portable import attention

ROOT = Path(__file__).resolve().parents[1]
BASELINE_COMMIT = "5be1ba0ca09293a007997cdce51c036bca3e89ae"
MODES = ("off", "long", "cap")
KNOB = "RTX_WS_PROBE"
# Every (ws_short, ws_long) in tokens a forward sees: each training stage, then the final validation.
STAGE_WINDOWS = tuple((s.window_sizes[0] * BLOCK_SIZE, s.window_sizes[1] * BLOCK_SIZE) for s in TRAINING_STAGES)
VAL_WINDOWS = (TRAINING_STAGES[-1].window_sizes[0] * BLOCK_SIZE, WS_POST_YARN_EXT * BLOCK_SIZE)
ALL_WINDOWS = tuple(dict.fromkeys(STAGE_WINDOWS + (VAL_WINDOWS,)))
MASK_FIELDS = ("kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices",
               "q_num_blocks", "q_indices", "full_q_num_blocks", "full_q_indices")
CU_ROWS = 64


def cu_seqlens(num_tokens, ends):
    """The loader's packed table: 0, the segment ends, then num_tokens padding (portable/data.py _make_batch)."""
    table = torch.full((CU_ROWS,), num_tokens, dtype=torch.int32)
    table[0] = 0
    table[1:len(ends) + 1] = torch.tensor(ends, dtype=torch.int32)
    return table


def _random_ends(num_tokens, seed):
    g = torch.Generator().manual_seed(seed)
    ends, pos = [], 0
    while True:
        pos += int(torch.randint(1, 400, (1,), generator=g))
        if pos >= num_tokens or len(ends) == CU_ROWS - 3:
            return ends + [num_tokens]
        ends.append(pos)


# name -> (num_tokens, cu_seqlens). One document longer than the cap, unaligned boundaries with a 1-token
# document, the loader's 2560 cut of a 3072-token document, many short documents, a validation-style table
# (a boundary at 0: BOS at position 0), and a short batch.
CASES = {
    "one_doc": (3072, cu_seqlens(3072, [3072])),
    "unaligned": (3072, cu_seqlens(3072, [700, 701, 2000, 3072])),
    "cap_cut": (3072, cu_seqlens(3072, [2560, 3072])),
    "many_docs": (3072, cu_seqlens(3072, _random_ends(3072, seed=0))),
    "val_style": (3072, cu_seqlens(3072, [0, 129, 1800])),
    "short": (1024, cu_seqlens(1024, [300, 1000])),
}


@functools.lru_cache(maxsize=None)
def baseline_attention():
    """The frozen baseline's portable/attention.py (git show 5be1ba0), as its own module."""
    source = subprocess.run(["git", "show", f"{BASELINE_COMMIT}:track_1_short/portable/attention.py"],
                            cwd=ROOT, capture_output=True, text=True, check=True).stdout
    module = ModuleType("baseline_portable_attention")
    exec(compile(source, "baseline:track_1_short/portable/attention.py", "exec"), module.__dict__)
    return module


def reference_doc_ids(num_tokens, table):
    """Each token's segment, straight from the table: how many boundaries (< num_tokens) lie at or before it."""
    bounds = table[1:].to(torch.int64)
    bounds = bounds[bounds < num_tokens]
    return (bounds[None, :] <= torch.arange(num_tokens)[:, None]).sum(1)


def kv_blocks(num, indices, num_blocks):
    out = torch.zeros(num_blocks, num_blocks, dtype=torch.bool)
    for row in range(num_blocks):
        out[row, indices[0, 0, row, :num[0, 0, row]].long()] = True
    return out


def token_mask(block_mask):
    """What FlexAttention computes: a partial block's pairs pass mask_mod, a full block's all pass, others none."""
    n = block_mask.seq_lengths[0]
    nb = n // attention.BLOCK_SIZE
    partial = kv_blocks(block_mask.kv_num_blocks, block_mask.kv_indices, nb)
    full = kv_blocks(block_mask.full_kv_num_blocks, block_mask.full_kv_indices, nb)
    assert not (partial & full).any(), "a block both partial and full"
    expand = lambda b: b.repeat_interleave(attention.BLOCK_SIZE, 0).repeat_interleave(attention.BLOCK_SIZE, 1)
    out = expand(full)
    partial = expand(partial)
    kv = torch.arange(n)[None, :]
    for lo in range(0, n, 512):
        q = torch.arange(lo, min(lo + 512, n))[:, None]
        out[lo:lo + 512] |= partial[lo:lo + 512] & block_mask.mask_mod(0, 0, q, kv)
    return out


@functools.lru_cache(maxsize=None)
def dense_masks(case, mode, ws_short, ws_long):
    num_tokens, table = CASES[case]
    return tuple(token_mask(m) for m in attention.build_window_masks(table, num_tokens, ws_short, ws_long, probe=mode))


def reference_normal(doc, reach):
    q, k = torch.arange(len(doc))[:, None], torch.arange(len(doc))[None, :]
    return (doc[:, None] == doc[None, :]) & (k <= q) & (q - k <= reach)


def reference_paired(doc, reach):
    """Paired layers in token units: position 2t + a is half a of token t. Query (t, a) sees key (s, b) iff the
    same document, s < t or (s == t and b <= a), and 2(t - s) + (a - b) <= 2 * reach."""
    n = len(doc)
    t = torch.arange(n).repeat_interleave(2)
    a = torch.arange(2).repeat(n)
    tq, aq, tk, ak = t[:, None], a[:, None], t[None, :], a[None, :]
    same_doc = doc[tq] == doc[tk]
    causal = (tk < tq) | ((tk == tq) & (ak <= aq))
    return same_doc & causal & (2 * (tq - tk) + (aq - ak) <= 2 * reach)


def expected_reach(mode, ws_short, ws_long):
    """(short, long, paired) in tokens, as the spec states them."""
    return {"off": (ws_short, ws_long, ws_short // 2), "long": (ws_long, ws_long, ws_long),
            "cap": (VIRTUAL_SEQ_CAP,) * 3}[mode]


class _KernelStubs(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Triton and the GPU kernel modules as empty mocks, so the trainer's modules import on a CPU-only torch."""
    PREFIXES = ("triton.", "track_1_short.perf.kernels.")

    def find_spec(self, name, path, target=None):
        if name == "triton" or name.startswith(self.PREFIXES):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        module = MagicMock()
        module.__path__, module.__spec__, module.__name__ = [], spec, spec.name
        return module

    def exec_module(self, module):
        pass


@contextlib.contextmanager
def fresh_track_modules(**env):
    """Fresh imports of track_1_short under PORTABLE=1 and exactly the RTX_WS_PROBE in env, GPU kernels stubbed;
    every module and environment entry is restored on exit."""
    finder = _KernelStubs()
    ours = lambda n: n.split(".")[0] in ("track_1_short", "triton")
    saved = {n: m for n, m in sys.modules.items() if ours(n)}
    with patch.dict(os.environ, PORTABLE="1", **env):
        if KNOB not in env:
            os.environ.pop(KNOB, None)
        for name in saved:
            del sys.modules[name]
        sys.meta_path.insert(0, finder)
        try:
            yield
        finally:
            sys.meta_path.remove(finder)
            for name in [n for n in sys.modules if ours(n)]:
                del sys.modules[name]
            sys.modules.update(saved)


def load_gate():
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        return importlib.import_module("check_rtx5090")
    finally:
        sys.path.remove(str(ROOT / "tests"))


# ---------------------------------------------------------------------------------------------------

class OffIsBaselineTests(unittest.TestCase):
    def test_off_blockmasks_equal_baseline_bit_for_bit(self):
        base = baseline_attention()
        for case, (num_tokens, table) in CASES.items():
            for ws_short, ws_long in ALL_WINDOWS:
                with self.subTest(case=case, windows=(ws_short, ws_long)):
                    ours = attention.build_window_masks(table, num_tokens, ws_short, ws_long, probe="off")
                    theirs = base.build_window_masks(table, num_tokens, ws_short, ws_long)
                    for mine, ref in zip(ours, theirs, strict=True):
                        self.assertEqual(mine.seq_lengths, ref.seq_lengths)
                        self.assertEqual(mine.BLOCK_SIZE, ref.BLOCK_SIZE)
                        for field in MASK_FIELDS:
                            a, b = getattr(mine, field), getattr(ref, field)
                            self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape), field)
                            self.assertTrue(torch.equal(a, b), field)
                        self.assertTrue(torch.equal(token_mask(mine), token_mask(ref)))

    def test_off_windows_are_the_records(self):
        for ws_short, ws_long in ALL_WINDOWS:
            self.assertEqual(attention.probe_windows("off", ws_short, ws_long), (ws_short, ws_long, ws_short))


class ReferenceTests(unittest.TestCase):
    def test_masks_equal_reference(self):
        for mode in MODES:
            for case, (num_tokens, table) in CASES.items():
                doc = reference_doc_ids(num_tokens, table)
                for ws_short, ws_long in ALL_WINDOWS:
                    with self.subTest(mode=mode, case=case, windows=(ws_short, ws_long)):
                        short, long, paired = dense_masks(case, mode, ws_short, ws_long)
                        r_short, r_long, r_paired = expected_reach(mode, ws_short, ws_long)
                        self.assertTrue(torch.equal(short, reference_normal(doc, r_short)))
                        self.assertTrue(torch.equal(long, reference_normal(doc, r_long)))
                        self.assertTrue(torch.equal(paired, reference_paired(doc, r_paired)))

    def test_paired_reach_in_tokens(self):
        """Collapsed to tokens, a paired query sees token s of its document iff 0 <= t - s <= reach, and sees both
        halves of every key token closer than reach (the record's own pairing keeps reach - 1 for half 1 -> 0)."""
        for mode in MODES:
            for case, (num_tokens, table) in CASES.items():
                doc = reference_doc_ids(num_tokens, table)
                for ws_short, ws_long in ALL_WINDOWS:
                    with self.subTest(mode=mode, case=case, windows=(ws_short, ws_long)):
                        reach = expected_reach(mode, ws_short, ws_long)[2]
                        halves = dense_masks(case, mode, ws_short, ws_long)[2].view(num_tokens, 2, num_tokens, 2)
                        q, k = torch.arange(num_tokens)[:, None], torch.arange(num_tokens)[None, :]
                        same = doc[:, None] == doc[None, :]
                        self.assertTrue(torch.equal(halves.any(3).any(1), same & (k <= q) & (q - k <= reach)))
                        inner = same & (k < q) & (q - k < reach)
                        self.assertTrue(bool(halves.all(3).all(1)[inner].all()))

    def test_cap_reaches_2560_in_one_long_document(self):
        short, long, paired = dense_masks("one_doc", "cap", *STAGE_WINDOWS[0])
        for mask in (short, long):
            self.assertTrue(bool(mask[3071, 3071 - 2560]) and not bool(mask[3071, 3071 - 2561]))
        self.assertTrue(bool(paired[2 * 3071, 2 * (3071 - 2560)]) and not bool(paired[2 * 3071 + 1, 2 * (3071 - 2561) + 1]))

    def test_cap_cut_document_stays_cut(self):
        """The loader's 2560 cut is a segment boundary: no mode reaches across it."""
        for mode in MODES:
            short, long, paired = dense_masks("cap_cut", mode, *VAL_WINDOWS)
            self.assertFalse(bool(short[2560:, :2560].any() or long[2560:, :2560].any()))
            self.assertFalse(bool(paired[5120:, :5120].any()))

    def test_windows_by_mode(self):
        for ws_short, ws_long in ALL_WINDOWS:
            self.assertEqual(attention.probe_windows("long", ws_short, ws_long), (ws_long, ws_long, 2 * ws_long))
            self.assertEqual(attention.probe_windows("cap", ws_short, ws_long), (2560, 2560, 5120))


class IsolationTests(unittest.TestCase):
    def test_no_mode_sees_another_document_or_the_future(self):
        for mode in MODES:
            for case, (num_tokens, table) in CASES.items():
                doc = reference_doc_ids(num_tokens, table)
                q, k = torch.arange(num_tokens)[:, None], torch.arange(num_tokens)[None, :]
                allowed = (doc[:, None] == doc[None, :]) & (k <= q)
                pq, pk = torch.arange(2 * num_tokens)[:, None], torch.arange(2 * num_tokens)[None, :]
                allowed_paired = allowed.repeat_interleave(2, 0).repeat_interleave(2, 1) & (pk <= pq)
                for ws_short, ws_long in ALL_WINDOWS:
                    with self.subTest(mode=mode, case=case, windows=(ws_short, ws_long)):
                        short, long, paired = dense_masks(case, mode, ws_short, ws_long)
                        self.assertFalse(bool((short & ~allowed).any()))
                        self.assertFalse(bool((long & ~allowed).any()))
                        self.assertFalse(bool((paired & ~allowed_paired).any()))
                        # Every token sees itself: no softmax row is empty.
                        self.assertTrue(bool(short.diagonal().all() and long.diagonal().all() and paired.diagonal().all()))


class ScheduleTests(unittest.TestCase):
    """The trainer's window schedule (training.py TrainingManager) run step by step under each mode: the Yarn
    calls, the final rotary tables and attn_scale, and the forward windows (bm_size's source) are the same."""

    def run_schedule(self, mode):
        with fresh_track_modules(**{KNOB: mode}):
            training = importlib.import_module("track_1_short.training")
            model_attention = importlib.import_module("track_1_short.model.attention")
            gpt = importlib.import_module("track_1_short.model.gpt")
            config = importlib.import_module("track_1_short.config")
            schedule_module = importlib.import_module("track_1_short.schedule")
            probe_attention = importlib.import_module("track_1_short.portable.attention")
            portable_config = importlib.import_module("track_1_short.portable.config")
            self.assertEqual(portable_config.WS_PROBE, mode)
            schedule = schedule_module.TrainingSchedule(
                config.TRAINING_STAGES, 1122, 20, device="cpu", cooldown_frac=config.LR_COOLDOWN_FRAC,
                split_embed_stage=config.SPLIT_EMBED_STAGE, ws_post_yarn_ext=config.WS_POST_YARN_EXT)
            log = []

            def yarn(name, *args, **kwargs):
                table = model_attention.Yarn(*args, device="cpu", **kwargs)
                original = table.apply

                def apply(old_window, new_window, *rest):
                    original(old_window, new_window, *rest)
                    log.append((name, old_window, new_window, rest, table.attn_scale))
                table.apply = apply
                return table

            model = SimpleNamespace(
                yarn=yarn("yarn", gpt.NARROW_HEAD_DIM, 512, attn_scale=gpt.NARROW_ATTN_SCALE),
                yarn_paired_head=yarn("paired", gpt.NARROW_HEAD_DIM, 512, paired=True, attn_scale=gpt.NARROW_ATTN_SCALE),
                yarn_wide=yarn("wide", 128, 512, attn_scale=gpt.WIDE_ATTN_SCALE))
            stage0 = schedule.lookup(0)[0]
            manager = SimpleNamespace(model=model, schedule=schedule, ws_short=stage0.window_sizes[0],
                                      ws_long=stage0.window_sizes[1], train_max_seq_len=stage0.train_max_seq_len)
            forward_windows, mask_windows = [], set()
            for step in range(schedule.total_steps + 1):
                training.TrainingManager.advance_schedule(manager, step)
                if step == schedule.total_steps:
                    training.TrainingManager.apply_final_ws_ext(manager)
                args = training.TrainingManager.get_forward_args(manager)
                forward_windows.append((args.ws_short, args.ws_long, args.train_max_seq_len))
                mask_windows.add(probe_attention.probe_windows(portable_config.WS_PROBE, args.ws_short, args.ws_long))
            tables = {name: (t.factor1.clone(), t.factor2.clone(), t.angular_freq.clone(), t.attn_scale)
                      for name, t in (("yarn", model.yarn), ("paired", model.yarn_paired_head), ("wide", model.yarn_wide))}
            return log, forward_windows, mask_windows, tables

    def test_yarn_and_windows_identical_in_every_mode(self):
        runs = {mode: self.run_schedule(mode) for mode in MODES}
        log, windows, _, tables = runs["off"]
        self.assertEqual(len(log), 3 * 3)  # three window changes (stages 1, 2, extension), three tables each
        for mode in ("long", "cap"):
            with self.subTest(mode=mode):
                other_log, other_windows, _, other_tables = runs[mode]
                self.assertEqual(other_log, log)
                self.assertEqual(other_windows, windows)
                for name, values in tables.items():
                    for mine, ref in zip(other_tables[name][:3], values[:3]):
                        self.assertTrue(torch.equal(mine, ref), name)
                    self.assertEqual(other_tables[name][3], values[3])
        # The probe is live in the same loop: the masks' windows differ from the record's.
        self.assertEqual(runs["cap"][2], {(2560, 2560, 5120)})
        self.assertEqual(runs["long"][2], {(l, l, 2 * l) for _, l in ALL_WINDOWS})
        self.assertEqual(runs["off"][2], {(s, l, s) for s, l in ALL_WINDOWS})


class KnobTests(unittest.TestCase):
    def import_config(self, value):
        env = {} if value is None else {KNOB: value}
        with fresh_track_modules(**env):
            return importlib.import_module("track_1_short.portable.config").WS_PROBE

    def test_known_values(self):
        self.assertEqual(self.import_config(None), "off")
        self.assertEqual(self.import_config(""), "off")
        for mode in MODES:
            self.assertEqual(self.import_config(mode), mode)

    def test_unknown_values_rejected(self):
        for value in ("bogus", "CAP", "Long", "1", "0", "on", " cap", "2560"):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                self.import_config(value)
        with self.assertRaises(ValueError):
            attention.probe_windows("wide", 128, 384)
        num_tokens, table = CASES["short"]
        with self.assertRaises(ValueError):
            attention.build_window_masks(table, num_tokens, 128, 384, probe="bogus")

    def test_knob_reaches_the_masks(self):
        """probe=None (the trainer's call) follows RTX_WS_PROBE."""
        num_tokens, table = CASES["unaligned"]
        for mode in MODES:
            with self.subTest(mode=mode), fresh_track_modules(**{KNOB: mode}):
                module = importlib.import_module("track_1_short.portable.attention")
                from_env = module.build_window_masks(table, num_tokens, *STAGE_WINDOWS[1])
                explicit = attention.build_window_masks(table, num_tokens, *STAGE_WINDOWS[1], probe=mode)
                for a, b in zip(from_env, explicit, strict=True):
                    self.assertTrue(torch.equal(token_mask(a), token_mask(b)))

    def test_proof_lines(self):
        self.assertEqual(attention.ws_probe_proof_line("cap"),
                         "RTX_WS_PROBE=cap mask_reach short=2560 long=2560 paired=2560 stages=all val=2560 yarn=record")
        self.assertEqual(attention.ws_probe_proof_line("long"),
                         "RTX_WS_PROBE=long mask_reach short=384,896,1408,1408,1664 long=384,896,1408,1408,1664 "
                         "paired=384,896,1408,1408,1664 stages=all val=2560 yarn=record")
        self.assertEqual(attention.ws_probe_proof_line("off"),
                         "RTX_WS_PROBE=off mask_reach short=128,384,640,640,768 long=384,896,1408,1408,1664 "
                         "paired=64,192,320,320,384 stages=all val=768,2560,384 yarn=record")


class GateTests(unittest.TestCase):
    """tests/check_rtx5090.py wipes RTX_* (tools/run_pair.py runs it with the candidate's knobs): the knob must
    survive, or the gate silently checks the record's masks."""

    def configure(self, **env):
        check = load_gate()
        with patch.dict(os.environ, RTX_STALE_FLAG="1", **env):
            if KNOB not in env:
                os.environ.pop(KNOB, None)
            mode = check.configure(SimpleNamespace(seed=999, val_seq_len=65536))
            return mode, dict(os.environ)

    def test_knob_survives_the_wipe(self):
        for mode in ("long", "cap"):
            with self.subTest(mode=mode):
                got, env = self.configure(**{KNOB: mode})
                self.assertEqual((got, env[KNOB]), (mode, mode))
                self.assertNotIn("RTX_STALE_FLAG", env)
                self.assertEqual(env["RTX_MAX_STEPS"], "2")

    def test_off_without_the_knob(self):
        got, env = self.configure()
        self.assertEqual(got, "off")
        self.assertNotIn(KNOB, env)


class UntouchedTests(unittest.TestCase):
    """The probe changes the masks only: the rotary tables and attn_scale (model/attention.py), bm_size and the
    mask routing (model/gpt.py), the window schedule (training.py, schedule.py, config.py), the capture plan
    (perf/cuda_graphs/) and the data (data.py, portable/data.py) are the baseline's files."""
    PROTECTED = ("track_1_short/model/", "track_1_short/training.py", "track_1_short/schedule.py",
                 "track_1_short/config.py", "track_1_short/perf/", "track_1_short/data.py",
                 "track_1_short/portable/data.py")

    def test_protected_files_unchanged(self):
        changed = subprocess.run(["git", "diff", "--name-only", BASELINE_COMMIT, "--", "track_1_short"],
                                 cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual([p for p in changed if p.startswith(self.PROTECTED)], [])
        self.assertEqual(sorted(changed), ["track_1_short/portable/attention.py", "track_1_short/portable/config.py"])


if __name__ == "__main__":
    unittest.main()
