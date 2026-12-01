"""CPU checks of PR #403's stratified sampled softmax on the PR #414 port (branch pr-vocab-prune;
track_1_short/portable/stratified_softmax.py, stratified_ce.py and their wiring).

No GPU, no triton (the Triton transpose is replaced by a torch transpose). Covered: the set builder (PR #403's, plus
<copy> in the exact part), the mapping onto #414's schedule, the 8 virtual ranks (which microbatches form a rank, when
it builds and counts), the knob (off = #414's sets, unchanged), the column-weighted CPLM kernel source, the loss
dispatch and the trainer / gate wiring. The CUDA kernel runs only on the GPU (stratified_ce.check_weighted_kernel at
start-up and the smoke gate).

    python -m unittest discover -s tests -p test_stratified_port.py -v
"""
import ast
import math
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PORTABLE", "1")

from track_1_short.config import (  # noqa: E402
    COPY_TOKEN_ID, LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, WS_POST_YARN_EXT, Hyperparameters,
)
from track_1_short.schedule import TrainingSchedule  # noqa: E402

V = 50304
REAL_V = 50257


def import_with_stubbed_transpose(*names):
    """Import modules that reach perf/kernels/transpose.py (triton) with a torch transpose in its place."""
    stub = types.ModuleType("track_1_short.perf.kernels.transpose")
    stub.transpose_copy = lambda src, dst: dst.copy_(src.T)
    with patch.dict(sys.modules, {"track_1_short.perf.kernels.transpose": stub}):
        for name in ("track_1_short.sampled_softmax", "track_1_short.portable.stratified_softmax",
                     "track_1_short.portable.sampled"):
            sys.modules.pop(name, None)
        modules = [__import__(name, fromlist=["_"]) for name in names]
    return modules


strat, = import_with_stubbed_transpose("track_1_short.portable.stratified_softmax")


def schedule():
    args = Hyperparameters()
    return TrainingSchedule(TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations,
                            device="cpu", cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE,
                            ws_post_yarn_ext=WS_POST_YARN_EXT)


def zipf_targets(rng, n):
    """Token ids with a long-tailed frequency, like text."""
    return np.minimum(rng.zipf(1.3, size=n) - 1, REAL_V - 1).astype(np.int64)


def source(relative):
    return (ROOT / relative).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------------
# The builder (PR #403's tests, with <copy>)


class BuilderTests(unittest.TestCase):
    def build(self, chunks=3, seed=0, rank=0, prefix=True, warm=4):
        rng = np.random.default_rng(seed)
        builder = strat.StratifiedBuilder(V, 3 * strat.CHUNK_ROWS, rank)
        for _ in range(warm):
            builder.observe(zipf_targets(rng, strat.CHUNK_ROWS))
        targets = zipf_targets(rng, chunks * strat.CHUNK_ROWS)
        prefix_table = None
        if prefix:
            prefix_table = np.full(V, -1, dtype=np.int64)
            ids = rng.choice(REAL_V, size=20000, replace=False)
            prefix_table[ids] = rng.integers(0, REAL_V, size=ids.size)
        counts = builder.counts.copy()
        out = builder.build(targets, prefix_table)
        return builder, targets, prefix_table, counts, out

    def test_every_chunk_holds_its_targets_and_copy_exactly(self):
        _, targets, _, _, (candidates, target_pos, _, col_logw) = self.build()
        self.assertEqual(candidates.shape, (3 * strat.WIDTH,))
        for k in range(3):
            cand = candidates[k * strat.WIDTH:(k + 1) * strat.WIDTH]
            logw = col_logw[k * strat.WIDTH:(k + 1) * strat.WIDTH]
            rows = slice(k * strat.CHUNK_ROWS, (k + 1) * strat.CHUNK_ROWS)
            self.assertTrue(np.all(np.diff(cand) > 0))
            self.assertTrue(0 <= cand[0] and cand[-1] < V)
            np.testing.assert_array_equal(cand[target_pos[rows]], targets[rows])
            self.assertTrue((logw[target_pos[rows]] == 0).all())  # targets are exact columns
            copy_at = np.searchsorted(cand, COPY_TOKEN_ID)
            self.assertEqual(cand[copy_at], COPY_TOKEN_ID)
            self.assertEqual(logw[copy_at], 0.0)  # <copy> is exact

    def test_exact_part_is_targets_copy_and_most_frequent_and_tail_is_weighted(self):
        builder, targets, _, counts, (candidates, _, _, col_logw) = self.build()
        order = np.argsort(-counts, kind="stable")
        for k in range(3):
            cols = slice(k * strat.WIDTH, (k + 1) * strat.WIDTH)
            cand, logw = candidates[cols], col_logw[cols]
            forced = np.union1d(targets[k * strat.CHUNK_ROWS:(k + 1) * strat.CHUNK_ROWS], [COPY_TOKEN_ID])
            exact, tail = cand[logw == 0], cand[logw != 0]
            self.assertEqual((exact.size, tail.size), (strat.EXACT_IDS, strat.TAIL_IDS))
            self.assertTrue(np.isin(forced, exact).all())
            expected = order[~np.isin(order, forced)][:strat.EXACT_IDS - forced.size]
            np.testing.assert_array_equal(np.sort(np.setdiff1d(exact, forced)), np.sort(expected))
            self.assertTrue(np.allclose(logw[logw != 0], math.log((V - strat.EXACT_IDS) / strat.TAIL_IDS), rtol=1e-6))
        self.assertEqual(builder.grown_chunks, 0)

    def test_prefix_targets_keep_only_exact_columns(self):
        _, targets, prefix_table, _, (candidates, _, prefix_pos, col_logw) = self.build()
        for k in range(3):
            cols = slice(k * strat.WIDTH, (k + 1) * strat.WIDTH)
            rows = slice(k * strat.CHUNK_ROWS, (k + 1) * strat.CHUNK_ROWS)
            cand, logw, pos = candidates[cols], col_logw[cols], prefix_pos[rows]
            wanted = prefix_table[targets[rows]]
            exact = set(cand[logw == 0].tolist())
            keep = np.array([w in exact for w in wanted.tolist()])
            self.assertTrue((pos[~keep] == -1).all())
            np.testing.assert_array_equal(cand[pos[keep]], wanted[keep])
            self.assertGreater(keep.sum(), 0)

    def test_no_prefix_table_means_no_prefix_positions(self):
        *_, (_, _, prefix_pos, _) = self.build(prefix=False)
        self.assertIsNone(prefix_pos)

    def test_reset_repeats_the_draws_and_ranks_draw_differently(self):
        targets = zipf_targets(np.random.default_rng(5), strat.CHUNK_ROWS)
        a = strat.StratifiedBuilder(V, strat.CHUNK_ROWS, rank=0)
        first = a.build(targets, None)[0].copy()
        a.observe(targets)
        a.reset()
        self.assertEqual(int(a.counts.sum()), 0)
        np.testing.assert_array_equal(a.build(targets, None)[0], first)
        b = strat.StratifiedBuilder(V, strat.CHUNK_ROWS, rank=1)
        self.assertFalse(np.array_equal(b.build(targets, None)[0], first))

    def test_many_distinct_targets_grow_the_exact_part(self):
        builder = strat.StratifiedBuilder(V, strat.CHUNK_ROWS, rank=0)
        targets = np.arange(strat.CHUNK_ROWS, dtype=np.int64) % 7000  # 7000 distinct (+ <copy>) > EXACT_IDS
        candidates, target_pos, _, col_logw = builder.build(targets, None)
        self.assertEqual(builder.grown_chunks, 1)
        self.assertEqual(int((col_logw == 0).sum()), 7001)
        self.assertTrue(np.allclose(col_logw[col_logw != 0], math.log((V - 7001) / (strat.WIDTH - 7001)), rtol=1e-6))
        np.testing.assert_array_equal(candidates[target_pos], targets)
        with self.assertRaises(AssertionError):  # a chunk that leaves no tail fails loudly
            builder.build(np.arange(strat.CHUNK_ROWS, dtype=np.int64) % 8100, None)

    def test_weighted_normalizer_is_unbiased(self):
        rng = np.random.default_rng(7)
        builder = strat.StratifiedBuilder(V, strat.CHUNK_ROWS, rank=0)
        builder.observe(zipf_targets(rng, 8 * strat.CHUNK_ROWS))
        targets = zipf_targets(rng, strat.CHUNK_ROWS)
        mass = np.exp(rng.normal(0.0, 1.5, size=V))
        estimates = []
        for _ in range(300):
            candidates, _, _, col_logw = builder.build(targets, None)
            estimates.append(float((mass[candidates] * np.exp(col_logw.astype(np.float64))).sum()))
        self.assertAlmostEqual(np.mean(estimates) / mass.sum(), 1.0, delta=0.01)


# ---------------------------------------------------------------------------------------------------------------------
# RTX_STRATIFIED_FAST_ORDER: the top-WIDTH prefix of the class order, byte-identical sets


class FastOrderTests(unittest.TestCase):
    def pair(self, rank=0):
        return (strat.StratifiedBuilder(V, 3 * strat.CHUNK_ROWS, rank, fast_order=False),
                strat.StratifiedBuilder(V, 3 * strat.CHUNK_ROWS, rank, fast_order=True))

    def assert_same(self, old, fast, targets, prefix_table):
        a = [None if x is None else x.copy() for x in old.build(targets, prefix_table)]
        b = [None if x is None else x.copy() for x in fast.build(targets, prefix_table)]
        for x, y in zip(a, b):
            self.assertTrue((x is None and y is None) or np.array_equal(x, y))
        old.observe(targets)
        fast.observe(targets)
        np.testing.assert_array_equal(old.counts, fast.counts)
        self.assertEqual(old.rng.bit_generator.state, fast.rng.bit_generator.state)
        self.assertEqual(old.grown_chunks, fast.grown_chunks)

    def test_prefix_is_the_full_stable_order(self):
        rng = np.random.default_rng(1)
        for counts in (rng.zipf(1.2, V).astype(np.int64), rng.integers(0, 3, V), np.zeros(V, np.int64),
                       np.full(V, 5, np.int64), np.r_[np.zeros(V - 100, np.int64), np.arange(100)]):
            full = np.argsort(-counts, kind="stable")
            fast = strat.rank_order(counts, fast=True)
            self.assertGreaterEqual(fast.size, strat.WIDTH)
            np.testing.assert_array_equal(fast, full[:fast.size])
            np.testing.assert_array_equal(strat.rank_order(counts, fast=False), full)

    def test_300_consecutive_builds_per_rank_are_byte_identical(self):
        rng = np.random.default_rng(2)
        prefix_table = np.full(V, -1, dtype=np.int64)
        ids = rng.choice(REAL_V, size=20000, replace=False)
        prefix_table[ids] = rng.integers(0, REAL_V, size=ids.size)
        for rank in (0, 5):
            old, fast = self.pair(rank)
            for i in range(300):
                targets = zipf_targets(rng, 3 * strat.CHUNK_ROWS)
                self.assert_same(old, fast, targets, prefix_table if i % 3 else None)

    def test_tie_heavy_counts_and_a_grown_exact_part(self):
        rng = np.random.default_rng(3)
        old, fast = self.pair()
        targets = zipf_targets(rng, strat.CHUNK_ROWS)
        self.assert_same(old, fast, targets, None)                     # all-zero counts: the first build of a run
        for counts in (rng.integers(0, 3, V), np.full(V, 7, np.int64)):  # values 0-2, all equal
            old.counts[:], fast.counts[:] = counts, counts
            self.assert_same(old, fast, zipf_targets(rng, strat.CHUNK_ROWS), None)
        grown = np.arange(strat.CHUNK_ROWS, dtype=np.int64) % 7000       # > 6144 distinct targets
        self.assert_same(old, fast, grown, None)
        self.assertGreater(fast.grown_chunks, 0)

    def test_knob_default_is_off_and_reaches_the_builders(self):
        self.assertIn('os.environ.get("RTX_STRATIFIED_FAST_ORDER", "0")', source("track_1_short/portable/config.py"))
        _, counts = record_counts()
        s = schedule()
        rows = [s.lookup(i)[0].batch_size // 8 for i in range(s.total_steps)]
        self.assertFalse(any(b.fast_order for b in strat.PortableStratified(counts, rows, V, strat.CHUNK_ROWS).builders))
        mapped = strat.PortableStratified(counts, rows, V, strat.CHUNK_ROWS, fast_order=True)
        self.assertTrue(all(b.fast_order for b in mapped.builders))
        self.assertIn("fast_order=on", mapped.describe())
        self.assertIn("fast_order=on", mapped.summary())


# ---------------------------------------------------------------------------------------------------------------------
# RTX_STRATIFIED_EXACT_IDS: a wider exact part (the 13,184-wide variant: 11136 exact + 2048 tail)


class ExactIdsTests(unittest.TestCase):
    X = 11136

    def test_widths_are_checked(self):
        self.assertEqual(strat.width_of(6144), 8192)
        self.assertEqual(strat.width_of(self.X), 13184)
        for bad in (5000, 6000, 12288, 22528, 6145):  # too few; 14336 and 24576 are record widths; not 128-aligned
            with self.assertRaises(AssertionError, msg=bad):
                strat.width_of(bad)

    def test_sets_are_13184_wide_with_the_tail_weight(self):
        rng = np.random.default_rng(11)
        builder = strat.StratifiedBuilder(V, 3 * strat.CHUNK_ROWS, 0, exact_ids=self.X)
        for _ in range(3):
            builder.observe(zipf_targets(rng, strat.CHUNK_ROWS))
        targets = zipf_targets(rng, 3 * strat.CHUNK_ROWS)
        candidates, target_pos, _, col_logw = builder.build(targets, None)
        self.assertEqual(candidates.shape, (3 * 13184,))
        for k in range(3):
            cand, logw = candidates[k * 13184:(k + 1) * 13184], col_logw[k * 13184:(k + 1) * 13184]
            self.assertTrue(np.all(np.diff(cand) > 0))
            self.assertEqual((int((logw == 0).sum()), int((logw != 0).sum())), (self.X, 2048))
            self.assertTrue(np.allclose(logw[logw != 0], math.log((V - self.X) / 2048), rtol=1e-6))
            rows = slice(k * strat.CHUNK_ROWS, (k + 1) * strat.CHUNK_ROWS)
            np.testing.assert_array_equal(cand[target_pos[rows]], targets[rows])
            self.assertTrue((logw[target_pos[rows]] == 0).all())
            self.assertEqual(logw[np.searchsorted(cand, COPY_TOKEN_ID)], 0.0)
        self.assertEqual(builder.grown_chunks, 0)
        self.assertAlmostEqual((V - self.X) / 2048, 19.125)

    def test_weighted_normalizer_is_unbiased(self):
        rng = np.random.default_rng(12)
        builder = strat.StratifiedBuilder(V, strat.CHUNK_ROWS, 0, exact_ids=self.X)
        builder.observe(zipf_targets(rng, 8 * strat.CHUNK_ROWS))
        targets = zipf_targets(rng, strat.CHUNK_ROWS)
        mass = np.exp(rng.normal(0.0, 1.5, size=V))
        estimates = [float((mass[c] * np.exp(w.astype(np.float64))).sum())
                     for c, _, _, w in (builder.build(targets, None) for _ in range(400))]
        self.assertAlmostEqual(np.mean(estimates) / mass.sum(), 1.0, delta=0.02)

    def test_fast_order_is_byte_identical_at_the_new_width(self):
        rng = np.random.default_rng(13)
        old = strat.StratifiedBuilder(V, 3 * strat.CHUNK_ROWS, 2, fast_order=False, exact_ids=self.X)
        fast = strat.StratifiedBuilder(V, 3 * strat.CHUNK_ROWS, 2, fast_order=True, exact_ids=self.X)
        for _ in range(40):
            targets = zipf_targets(rng, 3 * strat.CHUNK_ROWS)
            for a, b in zip(old.build(targets, None), fast.build(targets, None)):
                self.assertTrue((a is None and b is None) or np.array_equal(a, b))
            old.observe(targets)
            fast.observe(targets)
            self.assertEqual(old.rng.bit_generator.state, fast.rng.bit_generator.state)

    def test_only_845_969_change_and_the_proof_line(self):
        _, counts = record_counts()
        s = schedule()
        rows = [s.lookup(i)[0].batch_size // 8 for i in range(s.total_steps)]
        mapped = strat.PortableStratified(counts, rows, V, strat.CHUNK_ROWS, fast_order=False, exact_ids=self.X)
        changed = [i for i, (a, b) in enumerate(zip(counts, mapped.counts)) if a != b]
        self.assertEqual((changed[0], changed[-1], len(changed)), (845, 969, 125))
        self.assertEqual({mapped.counts[i] for i in changed}, {13184})
        self.assertIn("steps 845-969 (125) run P=13184 (11136 exact incl. <copy> + 2048 weighted tail, w=19.12) per "
                      "16384-row chunk", mapped.describe())
        self.assertTrue(mapped.describe().endswith("fast_order=off"))
        default = strat.PortableStratified(counts, rows, V, strat.CHUNK_ROWS, fast_order=False)
        self.assertIn("run P=8192 (6144 exact incl. <copy> + 2048 weighted tail) per", default.describe())  # unchanged

    def test_the_knob_is_read_at_import(self):
        import subprocess
        code = ("import sys, types; stub = types.ModuleType('track_1_short.perf.kernels.transpose'); "
                "stub.transpose_copy = None; sys.modules['track_1_short.perf.kernels.transpose'] = stub; "
                "from track_1_short.portable import stratified_softmax as s; print(s.EXACT_IDS, s.WIDTH)")
        run = lambda **env: subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                                           env={**os.environ, "PORTABLE": "1", **env})
        self.assertEqual(run(RTX_STRATIFIED_SOFTMAX="1", RTX_STRATIFIED_EXACT_IDS="11136").stdout.split(),
                         ["11136", "13184"])
        self.assertEqual(run(RTX_STRATIFIED_SOFTMAX="0").stdout.split(), ["6144", "8192"])
        self.assertNotEqual(run(RTX_STRATIFIED_SOFTMAX="0", RTX_STRATIFIED_EXACT_IDS="11136").returncode, 0)
        self.assertNotEqual(run(RTX_STRATIFIED_SOFTMAX="1", RTX_STRATIFIED_EXACT_IDS="12288").returncode, 0)


# ---------------------------------------------------------------------------------------------------------------------
# Mapping onto #414's schedule and the 8 virtual ranks


def record_counts():
    sampled, = import_with_stubbed_transpose("track_1_short.sampled_softmax")
    s = schedule()
    return s, [sampled.candidate_count_at(s, i) for i in range(s.total_steps + 1)]


class ScheduleMappingTests(unittest.TestCase):
    def test_the_widest_steps_of_414_become_stratified(self):
        s, counts = record_counts()
        widest = [i for i, c in enumerate(counts) if c == strat.REPLACED_COUNT]
        self.assertEqual((widest[0], widest[-1], len(widest)), (845, 969, 125))
        rows = [s.lookup(i)[0].batch_size // 8 for i in range(s.total_steps)]
        mapped = strat.PortableStratified(counts, rows, V, strat.CHUNK_ROWS)
        self.assertEqual(sorted(mapped.steps), widest)
        self.assertEqual(mapped.rank_rows, 49152)  # 3 chunks per rank, 24 microbatches per step
        self.assertEqual([c for i, c in enumerate(mapped.counts) if i not in mapped.steps],
                         [c for i, c in enumerate(counts) if i not in mapped.steps])
        self.assertIn("steps 845-969 (125)", mapped.describe())


class VirtualRankTests(unittest.TestCase):
    def setUp(self):
        _, counts = record_counts()
        s = schedule()
        self.rows = [s.lookup(i)[0].batch_size // 8 for i in range(s.total_steps)]
        self.mapped = strat.PortableStratified(counts, self.rows, V, strat.CHUNK_ROWS)
        rng = np.random.default_rng(3)
        self.step_targets = [zipf_targets(rng, strat.CHUNK_ROWS) for _ in range(24)]

    def test_a_rank_is_three_consecutive_microbatches_built_in_one_call(self):
        reference = [strat.StratifiedBuilder(V, 49152, rank) for rank in range(8)]
        prefix = np.full(V, -1, dtype=np.int64)
        self.mapped.start_step(900, self.step_targets, prefix, sampled=True)
        for m, targets in enumerate(self.step_targets):
            got = self.mapped.next_set(900, targets)
            rank, chunk = divmod(m, 3)
            if chunk == 0:  # the record's one build per rank and step, then its count
                rank_targets = np.concatenate(self.step_targets[3 * rank:3 * rank + 3])
                want = [a.copy() if a is not None else None for a in reference[rank].build(rank_targets, prefix)]
                reference[rank].observe(rank_targets)
            cols = slice(chunk * strat.WIDTH, (chunk + 1) * strat.WIDTH)
            rows = slice(chunk * strat.CHUNK_ROWS, (chunk + 1) * strat.CHUNK_ROWS)
            np.testing.assert_array_equal(got[0], want[0][cols])
            np.testing.assert_array_equal(got[1], want[1][rows])
            np.testing.assert_array_equal(got[2], want[2][rows])
            np.testing.assert_array_equal(got[3], want[3][cols])
        for rank in range(8):
            np.testing.assert_array_equal(self.mapped.builders[rank].counts, reference[rank].counts)
        self.assertEqual(self.mapped.served, 24)

    def test_sampled_steps_count_and_full_softmax_steps_do_not(self):
        self.mapped.start_step(700, self.step_targets, None, sampled=True)  # P = 14336: counted, no sets
        self.assertEqual(int(self.mapped.builders[7].counts.sum()), 3 * strat.CHUNK_ROWS)
        self.mapped.start_step(1000, self.step_targets[:20], None, sampled=False)  # taper: full softmax
        self.assertEqual(int(sum(b.counts.sum() for b in self.mapped.builders)), 24 * strat.CHUNK_ROWS)
        self.mapped.start_step(10, self.step_targets[:8], None, sampled=True)  # stage 0: a rank per microbatch
        self.assertEqual(int(self.mapped.builders[0].counts.sum()), 4 * strat.CHUNK_ROWS)

    def test_warmup_steps_map_a_rank_per_microbatch_and_order_is_enforced(self):
        self.mapped.start_step(845, self.step_targets[:2], None, sampled=True)
        first = self.mapped.next_set(845, self.step_targets[0])
        self.assertEqual(first[0].shape, (strat.WIDTH,))
        self.assertIsNone(first[2])
        with self.assertRaises(AssertionError):
            self.mapped.next_set(845, self.step_targets[0])  # the second microbatch is step_targets[1]
        with self.assertRaises(AssertionError):
            self.mapped.start_step(845, self.step_targets[:12], None, sampled=True)  # 12 microbatches: no split


# ---------------------------------------------------------------------------------------------------------------------
# The knob in PortableSampledSoftmax


class SampledWiringTests(unittest.TestCase):
    def make(self, stratified: bool):
        sampled_mod, = import_with_stubbed_transpose("track_1_short.portable.sampled")
        with patch.object(sampled_mod, "STRATIFIED_SOFTMAX", stratified):
            sampled = sampled_mod.PortableSampledSoftmax(schedule(), V, 8, strat.CHUNK_ROWS, torch.device("cpu"))
        sampled.set_prefix_table(np.full(V, -1, dtype=np.int64))
        return sampled_mod, sampled

    def batches(self, n, seed=0):
        rng = np.random.default_rng(seed)
        return [types.SimpleNamespace(targets_cpu=torch.from_numpy(zipf_targets(rng, strat.CHUNK_ROWS)))
                for _ in range(n)]

    def test_knob_off_keeps_414s_sets(self):
        mod, sampled = self.make(False)
        _, counts = record_counts()
        self.assertIsNone(sampled.stratified)
        self.assertEqual(sampled.counts, counts)
        self.assertFalse(any(isinstance(x, mod.WeightedSampledLoss) for x in sampled.loss_inputs.values()))
        batches = self.batches(24)
        sampled.start_step(900, batches)  # a no-op
        lm_head = torch.zeros(8, V, dtype=torch.float8_e4m3fn)
        loss = sampled.prepare(900, batches[0].targets_cpu, lm_head)
        self.assertEqual(type(loss), mod.SampledLoss)
        self.assertEqual(loss.rows.shape[0], 24576)

    def test_knob_on_serves_a_weighted_set_per_microbatch(self):
        mod, sampled = self.make(True)
        self.assertEqual(sampled.counts[900], strat.WIDTH)
        batches = self.batches(24, seed=1)
        lm_head = torch.arange(8 * V, dtype=torch.float32).remainder(7).reshape(8, V).to(torch.float8_e4m3fn)
        sampled.start_step(900, batches)
        for m, batch in enumerate(batches):
            loss = sampled.prepare(900, batch.targets_cpu, lm_head)
            self.assertIsInstance(loss, mod.WeightedSampledLoss)
            cand = sampled.candidates[:strat.WIDTH]
            n = strat.CHUNK_ROWS
            self.assertTrue(torch.equal(cand[loss.target_pos[:n]], batch.targets_cpu))
            self.assertEqual(int(loss.vocab_pos[COPY_TOKEN_ID]) >= 0, True)
            self.assertEqual(float(loss.col_logw[int(loss.vocab_pos[COPY_TOKEN_ID])]), 0.0)
            self.assertEqual(int((loss.col_logw != 0).sum()), strat.TAIL_IDS)
            self.assertTrue(torch.equal(loss.rows.view(torch.uint8), lm_head.T.contiguous().view(torch.uint8)[cand]))
        self.assertEqual(sampled.stratified.served, 24)
        self.assertEqual(sampled.stratified.drain_n, [8, 16])  # the first pageable copy timed: 8 rank-first microbatches
        self.assertEqual(len(sampled.stratified.build_steps), 1)
        self.assertIn("fast_order=off", sampled.stratified.summary())
        loss = sampled.prepare(700, batches[0].targets_cpu, lm_head)  # other sampled steps: #414's own sets
        self.assertNotIsInstance(loss, mod.WeightedSampledLoss)
        self.assertEqual(loss.rows.shape[0], 14336)


# ---------------------------------------------------------------------------------------------------------------------
# Kernel source, loss dispatch, trainer and gate wiring


def ast_value(path, name):
    tree = ast.parse(source(path))
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == name)


def cplm_source_function():
    """cplm.py's _patch / cplm_source, run without importing cplm.py (it compiles CUDA at import)."""
    tree = ast.parse(source("track_1_short/perf/kernels/cplm.py"))
    ns = {"CE_KERNEL_SOURCE": ast_value("track_1_short/perf/kernels/cross_entropy.py", "CE_KERNEL_SOURCE")}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("_patch", "cplm_source"):
            exec(compile(ast.Module([node], []), "cplm", "exec"), ns)
    return ns["cplm_source"], ns["CE_KERNEL_SOURCE"]


class KernelAndWiringTests(unittest.TestCase):
    def test_weighted_cplm_kernel_is_414s_plus_column_weights(self):
        cplm_source, ce_source = cplm_source_function()
        plain = cplm_source(ce_source)
        weighted = cplm_source(strat.weighted_kernel_source(ce_source))
        self.assertEqual(weighted.count("col_logw"), 4)  # the parameter and three exp() sites
        self.assertIn("cplm_ce_fwd_bwd_kernel(", weighted)
        self.assertEqual(weighted.replace("    const float* __restrict__ col_logw,\n", "")
                         .replace(" + col_logw[idx + k]", "").replace(" + col_logw[idx + j + t]", "")
                         .replace(" + col_logw[target]", ""), plain)
        # The parameter sits right after prefix_weight_ptr, where stratified_ce passes it.
        self.assertIn("prefix_weight_ptr,\n    const float* __restrict__ col_logw,\n    float* __restrict__ losses",
                      weighted)

    def test_loss_dispatch_and_backward_slots(self):
        cplm = source("track_1_short/perf/kernels/cplm.py")
        weighted_at = cplm.index("if isinstance(sampled_loss, WeightedSampledLoss):")
        self.assertLess(weighted_at, cplm.index("return SampledCPLMCrossEntropy.apply("))
        tree = ast.parse(source("track_1_short/portable/stratified_ce.py"))
        fn = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StratifiedCPLMCrossEntropy")
        forward = next(m for m in fn.body if isinstance(m, ast.FunctionDef) and m.name == "forward")
        backward = next(m for m in fn.body if isinstance(m, ast.FunctionDef) and m.name == "backward")
        returned = next(n for n in ast.walk(backward) if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple))
        self.assertEqual(len(returned.value.elts), len(forward.args.args) - 1)  # one slot per input (ctx excluded)
        self.assertIn("ctx.sample_dw = sampled_head.sample_dw(n_rows)", ast.unparse(forward))
        loss_fn = next(n for n in ast.parse(cplm).body if isinstance(n, ast.FunctionDef) and n.name == "cplm_loss")
        call = next(n for n in ast.walk(loss_fn) if isinstance(n, ast.Call)
                    and ast.unparse(n.func) == "StratifiedCPLMCrossEntropy.apply")
        self.assertEqual([ast.unparse(a) for a in call.args][9], "sampled_loss.col_logw")  # after vocab_pos
        self.assertEqual(len(call.args), len(forward.args.args) - 1)  # every input but ctx

    def test_trainer_and_gate_wiring(self):
        trainer = source("train_gpt_rtx.py")
        step = trainer[trainer.index("def train_step"):trainer.index("def main")]
        self.assertLess(step.index("self.sampled.start_step(step, batches)"), step.index("for batch in batches:"))
        for text in ("stratified_ce.init()", "stratified_ce.check_weighted_kernel()", 'f"STRATIFIED_SOFTMAX {',
                     'f"STRATIFIED_SOFTMAX warmup {', 'f"STRATIFIED_SOFTMAX run {'):
            self.assertIn(text, trainer)
        gate = source("tests/check_rtx5090.py")
        ns = {"os": os}
        tree = ast.parse(gate)
        configure = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "configure")
        exec(compile(ast.Module([configure], []), "gate", "exec"), ns)
        args = types.SimpleNamespace(seed=999, val_seq_len=65536)
        with patch.dict(os.environ, RTX_STRATIFIED_SOFTMAX="1", RTX_VOCAB_PRUNE_MASS="0.1", RTX_MAX_STEPS="9"):
            self.assertTrue(ns["configure"](args))
            self.assertEqual(os.environ["RTX_STRATIFIED_SOFTMAX"], "1")
            self.assertNotIn("RTX_VOCAB_PRUNE_MASS", os.environ)
            self.assertEqual(os.environ["RTX_MAX_STEPS"], "2")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RTX_STRATIFIED_SOFTMAX", None)
            self.assertFalse(ns["configure"](args))

    def test_knob_default_is_off(self):
        self.assertIn('os.environ.get("RTX_STRATIFIED_SOFTMAX", "0")', source("track_1_short/portable/config.py"))


if __name__ == "__main__":
    unittest.main()
