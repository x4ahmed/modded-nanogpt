"""CPU checks of PR #403's stratified sampled softmax on PR #414 (track_1_short/stratified_softmax.py, its wiring in
sampled_softmax.py, perf/sampled_softmax_overlap.py, perf/kernels/stratified_cplm.py, cplm.py, step_graphs.py,
train_gpt.py, and the record folder's pool statistics).

No GPU, no triton: triton and the nvrtc compile are stubbed and the kernels are replaced by fp64 torch references, so
these tests cover the set builder, the schedule, the knob, the upload/gather bookkeeping, the kernel-source patch and
the chunked loss's plumbing (which rows, which set, which <copy> column, which gradient goes where). They do not run
the CUDA kernels or the captured step graphs (the GPU self-check does that at start-up).

    python -m unittest discover -s tests -p 'test_stratified_414.py' -v
"""
import ast
import importlib
import importlib.util
import math
import os
import re
import subprocess
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short import stratified_softmax as strat  # noqa: E402  (numpy only)
from track_1_short.config import (  # noqa: E402
    COPY_TOKEN_ID, LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, WS_POST_YARN_EXT, Hyperparameters,
)
from track_1_short.schedule import TrainingSchedule  # noqa: E402

V = 50304
REAL_V = 50257
RECORD = ROOT / "records/track_1_short/2026-12-01_StratifiedX11136On414"


def zipf_targets(rng, n):
    """Token ids with a long-tailed frequency, like text."""
    return np.minimum(rng.zipf(1.3, size=n) - 1, REAL_V - 1).astype(np.int64)


def source(path):
    return (ROOT / path).read_text(encoding="utf-8")


def schedule_1049():
    args = Hyperparameters()
    return TrainingSchedule(TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations, device="cpu",
                            cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE,
                            ws_post_yarn_ext=WS_POST_YARN_EXT)


def _stub_attr(name):
    if name.startswith("__"):  # module and object protocols (__file__, __spec__, ...) stay missing
        raise AttributeError(name)
    return _Stub()


class _Stub:
    """Any attribute, call, decorator or subscript: enough for triton at import time."""
    def __getattr__(self, name):
        return _stub_attr(name)

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return _Stub()

    def __getitem__(self, key):
        return _Stub()


def import_trainer_modules():
    """The loss and candidate modules with triton and the nvrtc kernel compile stubbed out."""
    if "triton" not in sys.modules:
        for name in ("triton", "triton.language", "triton.tools", "triton.tools.tensor_descriptor", "triton.runtime",
                     "triton.runtime.errors", "triton.experimental"):
            module = types.ModuleType(name)
            module.__getattr__ = _stub_attr
            sys.modules[name] = module
        sys.modules["triton"].language = sys.modules["triton.language"]
        sys.modules["triton"].__version__ = "stub"

    class FakeKernel:
        def set_shared_memory_config(self, _):
            pass

    torch.cuda._compile_kernel = lambda *args, **kwargs: FakeKernel()
    softmax = importlib.import_module("track_1_short.sampled_softmax")
    loss = importlib.import_module("track_1_short.perf.kernels.stratified_cplm")
    cplm = importlib.import_module("track_1_short.perf.kernels.cplm")
    head = importlib.import_module("track_1_short.perf.kernels.sampled_head")
    return softmax, loss, cplm, head


# ---------------------------------------------------------------------------------------------------------------------
# The host builder (numpy only)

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
        out = [None if a is None else a.copy() for a in builder.build(targets, prefix_table)]
        return builder, targets, prefix_table, counts, out

    def test_defaults_are_the_x11136_setting(self):
        self.assertTrue(strat.ENABLED)
        self.assertEqual((strat.EXACT_IDS, strat.TAIL_IDS, strat.WIDTH, strat.CHUNK_ROWS), (11136, 2048, 13184, 16384))

    def test_every_chunk_holds_its_targets_and_copy_exactly_in_an_ascending_set(self):
        _, targets, _, _, (candidates, target_pos, _, col_logw) = self.build()
        self.assertEqual(candidates.shape, (3 * strat.WIDTH,))
        self.assertEqual(col_logw.dtype, np.float32)
        for k in range(3):
            cand = candidates[k * strat.WIDTH:(k + 1) * strat.WIDTH]
            logw = col_logw[k * strat.WIDTH:(k + 1) * strat.WIDTH]
            rows = slice(k * strat.CHUNK_ROWS, (k + 1) * strat.CHUNK_ROWS)
            self.assertTrue(np.all(np.diff(cand) > 0))  # ascending, distinct
            self.assertTrue(0 <= cand[0] and cand[-1] < V)
            np.testing.assert_array_equal(cand[target_pos[rows]], targets[rows])  # every target, at its position
            self.assertTrue((logw[target_pos[rows]] == 0).all())  # targets are exact columns
            copy = np.flatnonzero(cand == COPY_TOKEN_ID)
            self.assertEqual(copy.size, 1)
            self.assertEqual(logw[copy[0]], 0.0)  # <copy> is an exact column

    def test_exact_part_is_targets_copy_and_most_frequent_and_tail_is_weighted(self):
        builder, targets, _, counts, (candidates, _, _, col_logw) = self.build()
        order = np.argsort(-counts, kind="stable")
        for k in range(3):
            cols = slice(k * strat.WIDTH, (k + 1) * strat.WIDTH)
            cand, logw = candidates[cols], col_logw[cols]
            forced = np.union1d(targets[k * strat.CHUNK_ROWS:(k + 1) * strat.CHUNK_ROWS], [COPY_TOKEN_ID])
            exact, tail = cand[logw == 0], cand[logw != 0]
            self.assertEqual(exact.size, strat.EXACT_IDS)
            self.assertEqual(tail.size, strat.TAIL_IDS)
            self.assertTrue(np.isin(forced, exact).all())
            fill = np.setdiff1d(exact, forced)
            expected = order[~np.isin(order, forced)][:strat.EXACT_IDS - forced.size]
            np.testing.assert_array_equal(np.sort(fill), np.sort(expected))
            # w = (V - exact) / tail = 39168 / 2048 = 19.125
            np.testing.assert_allclose(logw[logw != 0], math.log(19.125), rtol=1e-6)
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
            self.assertTrue((pos[~keep] == -1).all())  # no prefix, outside the set, or only a tail column
            np.testing.assert_array_equal(cand[pos[keep]], wanted[keep])
            self.assertGreater(keep.sum(), 0)

    def test_no_prefix_table_means_no_prefix_positions(self):
        *_, (_, _, prefix_pos, _) = self.build(prefix=False)
        self.assertIsNone(prefix_pos)

    def test_reset_repeats_the_draws_and_ranks_draw_differently(self):
        rng = np.random.default_rng(5)
        targets = zipf_targets(rng, 3 * strat.CHUNK_ROWS)
        a = strat.StratifiedBuilder(V, 3 * strat.CHUNK_ROWS, rank=3)
        first = [x.copy() for x in a.build(targets, None) if x is not None]
        a.observe(targets)
        second = a.build(targets, None)[0].copy()  # counts and RNG moved on
        a.reset()
        self.assertEqual(int(a.counts.sum()), 0)
        for x, y in zip(first, (x for x in a.build(targets, None) if x is not None)):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(np.array_equal(second, first[0]))
        b = strat.StratifiedBuilder(V, 3 * strat.CHUNK_ROWS, rank=4)
        other = b.build(targets, None)
        self.assertFalse(np.array_equal(other[0], first[0]))  # own tail stream per rank
        # Same counts and targets: the exact parts agree, only the tails differ.
        for k in range(3):
            cols = slice(k * strat.WIDTH, (k + 1) * strat.WIDTH)
            np.testing.assert_array_equal(other[0][cols][other[3][cols] == 0], first[0][cols][first[2][cols] == 0])

    def test_many_distinct_targets_grow_the_exact_part_and_a_full_chunk_fails_loudly(self):
        builder = strat.StratifiedBuilder(V, strat.CHUNK_ROWS, rank=0)
        targets = np.arange(strat.CHUNK_ROWS, dtype=np.int64) % 12000  # 12000 + <copy> > EXACT_IDS
        candidates, target_pos, _, col_logw = builder.build(targets, None)
        self.assertEqual(builder.grown_chunks, 1)
        self.assertEqual(int((col_logw == 0).sum()), 12001)
        tail = strat.WIDTH - 12001
        np.testing.assert_allclose(col_logw[col_logw != 0], math.log((V - 12001) / tail), rtol=1e-6)
        np.testing.assert_array_equal(candidates[target_pos], targets)
        with self.assertRaises(AssertionError):  # a chunk that leaves less than MIN_TAIL_IDS fails loudly
            builder.build(np.arange(strat.CHUNK_ROWS, dtype=np.int64) % 13000, None)

    def test_weighted_normalizer_is_unbiased(self):
        rng = np.random.default_rng(7)
        builder = strat.StratifiedBuilder(V, strat.CHUNK_ROWS, rank=0)
        builder.observe(zipf_targets(rng, 8 * strat.CHUNK_ROWS))
        targets = zipf_targets(rng, strat.CHUNK_ROWS)
        mass = np.exp(rng.normal(0.0, 1.5, size=V))  # exp(z) of one row over the whole vocabulary
        estimates = []
        for _ in range(300):
            candidates, _, _, col_logw = builder.build(targets, None)
            estimates.append(float((mass[candidates] * np.exp(col_logw.astype(np.float64))).sum()))
        self.assertAlmostEqual(np.mean(estimates) / mass.sum(), 1.0, delta=0.005)


# ---------------------------------------------------------------------------------------------------------------------
# Knob, widths, schedule mapping, kernel source

class KnobAndScheduleTests(unittest.TestCase):
    def env_import(self, **env):
        code = ("import sys; sys.path.insert(0, '.'); from track_1_short import stratified_softmax as s; "
                "print(s.ENABLED, s.EXACT_IDS, s.WIDTH)")
        full = {k: v for k, v in os.environ.items() if not k.startswith("STRATIFIED_")}
        full.update(env)
        return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=full, capture_output=True, text=True)

    def test_the_knob_is_read_at_import(self):
        self.assertEqual(self.env_import().stdout.split(), ["True", "11136", "13184"])
        self.assertEqual(self.env_import(STRATIFIED_SOFTMAX="0").stdout.split(), ["False", "11136", "13184"])
        self.assertEqual(self.env_import(STRATIFIED_EXACT_IDS="10240").stdout.split(), ["True", "10240", "12288"])
        for bad in (dict(STRATIFIED_SOFTMAX="2"), dict(STRATIFIED_SOFTMAX="0", STRATIFIED_EXACT_IDS="10240"),
                    dict(STRATIFIED_EXACT_IDS="12288")):  # 12288 + 2048 = 14336 is a record width
            result = self.env_import(**bad)
            self.assertNotEqual(result.returncode, 0, bad)
            self.assertIn("AssertionError", result.stderr)

    def test_widths_are_checked(self):
        self.assertEqual(strat.width_of(11136), 13184)
        self.assertEqual(strat.width_of(6144), 8192)
        for bad in (4096, 11000, 12288, 22528):  # too small, not 128-aligned, a record width, not narrower
            with self.assertRaises(AssertionError):
                strat.width_of(bad)

    def test_only_the_widest_record_steps_are_replaced_and_off_is_the_record(self):
        record = [10240] * 5 + [14336] * 4 + [24576] * 3 + [0] * 2
        self.assertEqual(strat.stratified_counts(record), [10240] * 5 + [14336] * 4 + [13184] * 3 + [0] * 2)
        self.assertEqual(strat.stratified_counts(record, enabled=False), record)

    def test_414s_widest_steps_are_845_to_969_at_49152_rows_per_rank(self):
        schedule = schedule_1049()
        self.assertEqual(schedule.total_steps, 1049)
        softmax, *_ = import_trainer_modules()
        counts = [softmax.candidate_count_at(schedule, s) for s in range(schedule.total_steps + 1)]
        widest = [s for s, p in enumerate(counts) if p == 24576]
        self.assertEqual((widest[0], widest[-1], len(widest)), (845, 969, 125))
        self.assertEqual({schedule.lookup(s)[0].batch_size // 8 for s in widest}, {3 * strat.CHUNK_ROWS})
        self.assertEqual({len(schedule.lookup(s)[0].mtp_weights_start) for s in widest}, {1})  # one MTP target

    def test_the_kernel_guards_the_partial_last_pass_at_13184(self):
        tree = ast.parse(source("track_1_short/perf/kernels/cross_entropy.py"))
        ce = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and getattr(n.targets[0], "id", "") == "CE_KERNEL_SOURCE")
        self.assertEqual(ce.count("if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {"), 2)
        # The guarded 8-wide loads of 256 threads over CEIL_DIV(WIDTH, 2048) passes cover exactly [0, WIDTH).
        width, block, vec = strat.WIDTH, 256, 8
        self.assertNotEqual(width % (block * vec), 0)
        self.assertEqual(width % vec, 0)
        full, loads = width // (block * vec), -(-width // (block * vec))
        idx = [i * block * vec + t * vec for i in range(loads) for t in range(block)]
        covered = sorted(j for i, x in enumerate(idx) if (i // block) < full or x < width for j in range(x, x + vec))
        self.assertEqual(covered, list(range(width)))


class KernelSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.softmax, cls.loss, cls.cplm, cls.head = import_trainer_modules()

    def test_weighted_kernel_is_414s_cplm_kernel_plus_column_weights(self):
        from track_1_short.perf.kernels.cross_entropy import CE_KERNEL_SOURCE
        weighted = self.loss.kernel_source()
        plain = self.cplm.cplm_source(CE_KERNEL_SOURCE)
        self.assertEqual(weighted.count("col_logw"), 4)  # the parameter and three exp() sites
        stripped = (weighted.replace("    const float* __restrict__ col_logw,\n", "")
                    .replace(" + col_logw[idx + k]", "").replace(" + col_logw[idx + j + t]", "")
                    .replace(" + col_logw[target]", ""))
        self.assertEqual(stripped, plain)
        with self.assertRaises(AssertionError):  # an upstream edit of the kernel fails loudly
            strat.weighted_kernel_source(CE_KERNEL_SOURCE.replace("thread_sum += __expf(tmp - A);", ""))

    def test_launch_arguments_follow_the_kernel_signature(self):
        weighted = self.loss.kernel_source()
        signature = re.search(r"cplm_ce_fwd_bwd_kernel\((.*?)\)\s*\{", weighted, re.S).group(1)
        params = [re.split(r"[\s*]+", p.strip())[-1] for p in signature.split(",")]
        self.assertEqual(params, ["logits", "targets", "mtp_weights", "prefix_targets", "prefix_weight_ptr", "col_logw",
                                  "losses", "grad_input", "batch_size", "n_predict", "A_param", "B_param", "C_param",
                                  "grad_s_param", "p_copy_ptr", "a_sink_ptr", "d_pc_ptr", "d_as_ptr", "copy_col_ptr"])
        tree = ast.parse(source("track_1_short/perf/kernels/stratified_cplm.py"))
        op = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stratified_cplm_ce_fwd_bwd")
        call = next(n for n in ast.walk(op) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "KERNEL")
        launch = [ast.unparse(e) for e in call.args[2].elts]
        self.assertEqual(launch, ["logits", "targets", "mtp_weights", "prefix_targets", "prefix_weight", "col_logw",
                                  "losses", "grad_input", "n_rows", "n_predict", "A", "B", "C", "grad_s", "p_copy",
                                  "a_sink", "d_pc", "d_as", "copy_col"])


# ---------------------------------------------------------------------------------------------------------------------
# The fast class order and the prep thread's build queue

class ClassOrderTests(unittest.TestCase):
    def test_class_order_is_a_prefix_of_the_full_stable_order(self):
        rng = np.random.default_rng(2)
        cases = [np.zeros(V, np.int64), rng.integers(0, 3, V), np.full(V, 7, np.int64),
                 np.bincount(zipf_targets(rng, 400_000), minlength=V)]
        for counts in cases:
            full = np.argsort(-counts, kind="stable")
            for k in (1, 13184, V - 1, V):
                order = strat.class_order(counts, k)
                self.assertGreaterEqual(order.shape[0], k)
                np.testing.assert_array_equal(order, full[:order.shape[0]])

    def test_builder_sets_are_unchanged_by_the_fast_order(self):
        rng = np.random.default_rng(4)
        prefix_table = np.full(V, -1, dtype=np.int64)
        prefix_table[:REAL_V] = rng.integers(-1, REAL_V, size=REAL_V)
        steps = [zipf_targets(rng, 49152) for _ in range(40)]
        steps.insert(3, rng.integers(0, 22000, 49152))  # ~11.5k distinct per chunk: a grown exact part
        outputs = []
        for order_fn in (strat.class_order, lambda counts, k: np.argsort(-counts, kind="stable")):
            saved, strat.class_order = strat.class_order, order_fn
            try:
                b = strat.StratifiedBuilder(V, 49152, rank=5)
                out = []
                for t in steps:
                    out.append(tuple(a.copy() for a in b.build(t, prefix_table)))
                    b.observe(t)
                out.append((b.rng.bit_generator.state["state"]["state"], b.grown_chunks))
                outputs.append(out)
            finally:
                strat.class_order = saved
        self.assertGreater(outputs[0][-1][1], 0)
        for a, b in zip(*outputs):
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)

    def test_candidate_staging_queues_builds_in_step_order(self):
        from concurrent.futures import ThreadPoolExecutor
        overlap = importlib.import_module("track_1_short.perf.sampled_softmax_overlap")
        staging = object.__new__(overlap.CandidateStaging)  # no CUDA: only the queue
        staging.prep, staging.pending = ThreadPoolExecutor(max_workers=1), {}
        ran = []
        for step in (5, 6, 7):
            staging.submit(step, lambda s: ran.append(s) or s, step)
        self.assertIsNone(staging.take(4))  # nothing queued for 4
        self.assertEqual([staging.take(s) for s in (5, 6)], [5, 6])
        with self.assertRaises(AssertionError):
            staging.submit(6, int)  # out of order behind 7
        with self.assertRaises(AssertionError):
            staging.take(8)  # 7 was never taken
        self.assertEqual(staging.take(7), 7)
        self.assertEqual(ran, [5, 6, 7])
        staging.reset()

    def test_lookahead_knob(self):
        self.assertEqual(strat.PREP_LOOKAHEAD, 2)
        code = ("import os; os.environ['STRATIFIED_PREP_LOOKAHEAD'] = '4'; "
                "import track_1_short.stratified_softmax")
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("STRATIFIED_PREP_LOOKAHEAD must be 1-3", result.stderr)


# ---------------------------------------------------------------------------------------------------------------------
# SampledSoftmax wiring on the CPU (fake staging: no pinned memory, streams or threads)

class FakeStaging:
    def __init__(self, max_candidates, max_rows, device, weights=False):
        self.max_candidates, self.weights, self.pending = max_candidates, weights, {}
        self.submitted = []  # every submitted step, in order (the prep thread's queue)

    def reset(self):
        assert not self.pending

    def fill_slot(self, candidates, target_pos, prefix_pos, col_logw=None):
        assert candidates.shape[0] <= self.max_candidates
        assert col_logw is None or self.weights
        return tuple(None if a is None else torch.from_numpy(a.copy()) for a in (candidates, target_pos, prefix_pos, col_logw))

    def submit(self, step, build, *args):
        # The real one queues on one worker thread; running the build now keeps the same order.
        assert step not in self.pending and all(s < step for s in self.pending)
        self.submitted.append(step)
        self.pending[step] = build(*args)

    def take(self, step):
        if not self.pending:
            return None
        first = next(iter(self.pending))
        assert first >= step
        return self.pending.pop(step) if first == step else None

    def upload(self, staged, candidates, target_pos, prefix_pos, col_logw=None):
        assert (col_logw is None) == (staged[3] is None)
        for dst, src in zip((candidates, target_pos, prefix_pos, col_logw), staged):
            if src is not None:
                dst[:src.numel()].copy_(src)

    def wait_uploaded(self, staged):
        pass

    def mark_readers_done(self):
        pass


class WiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.softmax, *_ = import_trainer_modules()
        cls.schedule = schedule_1049()
        cls.softmax.CandidateStaging = FakeStaging
        cls.softmax.transpose_copy = lambda src, dst: dst.copy_(src.T)

    def make(self, dim=16, rank=3, enabled=True):
        return self.softmax.SampledSoftmax(self.schedule, V, model_dim=dim, max_rows=49152, rank=rank, world_size=8,
                                           device=torch.device("cpu"), enabled=enabled)

    def cache(self, rng, dim=16):
        cache = torch.empty_strided((dim, V), (1, dim), dtype=torch.float8_e4m3fn)
        cache.view(torch.uint8).copy_(torch.from_numpy(rng.integers(0, 120, size=(dim, V)).astype(np.uint8)))
        return cache

    def test_steps_845_to_969_are_stratified_in_three_chunks(self):
        sampled = self.make()
        self.assertEqual(sorted(sampled.stratified_steps), list(range(845, 970)))
        self.assertEqual(sampled.chunks, 3)
        self.assertEqual({sampled.counts[s] for s in range(845, 970)}, {13184})
        self.assertEqual([sampled.counts[s] for s in (0, 594, 595, 844, 970, 1048)], [10240, 10240, 14336, 14336, 0, 0])
        self.assertEqual(sampled.count_change_steps(), [595, 845, 970])
        self.assertIsInstance(sampled.loss_inputs[13184], self.softmax.ChunkedSampledLoss)
        self.assertNotIn(24576, sampled.loss_inputs)
        self.assertEqual(sampled.loss_inputs[13184].width, 13184)
        self.assertEqual(sampled.loss_inputs[14336].width, 14336)
        self.assertEqual(sampled.staging.max_candidates, 3 * 13184)
        names = [name for name, _ in sampled.loss_inputs[13184].named_tensors()]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(sampled.describe(), "on: steps 845-969 (125) run P=13184 (11136 exact incl. <copy> + 2048 "
                                             "weighted tail, w=19.12) per 16384-row chunk, 3 chunks per rank, rank 3 of 8")

    def test_knob_off_keeps_414s_sets_buffers_and_census(self):
        sampled = self.make(enabled=False)
        record = [self.softmax.candidate_count_at(self.schedule, s) for s in range(self.schedule.total_steps + 1)]
        self.assertEqual(sampled.counts, record)
        self.assertEqual(sampled.stratified_steps, frozenset())
        self.assertIsNone(sampled.stratified)
        self.assertEqual(sorted(sampled.loss_inputs), [10240, 14336, 24576])
        self.assertTrue(all(type(x) is self.softmax.SampledLoss for x in sampled.loss_inputs.values()))
        self.assertFalse(sampled.staging.weights)
        self.assertEqual((sampled.staging.max_candidates, sampled.candidates.numel(), sampled.arange.numel()),
                         (24576, 24576, 24576))
        # The census names of a SampledLoss are its dataclass fields, as #414's census spelled them.
        import dataclasses
        inputs = sampled.loss_inputs[24576]
        self.assertEqual([n for n, _ in inputs.named_tensors()], [f.name for f in dataclasses.fields(inputs)])
        self.assertTrue(sampled.describe().startswith("off"))
        # The step's set is #414's CandidateBuilder output, untouched.
        rng = np.random.default_rng(3)
        targets = torch.from_numpy(zipf_targets(rng, 49152))
        reference = self.softmax.CandidateBuilder(V, 24576, 49152)
        reference.reset(3, 8)
        sampled.upload(900, targets)
        sampled.gather(900, self.cache(rng))
        cand, pos, _ = reference.build(24576, targets.numpy(), None)
        np.testing.assert_array_equal(sampled.candidates[:24576].numpy(), cand)
        np.testing.assert_array_equal(sampled.loss_inputs[24576].target_pos[:49152].numpy(), pos)

    def test_a_stratified_step_uploads_and_gathers_one_set_per_chunk(self):
        dim = 16
        sampled = self.make(dim)
        rng = np.random.default_rng(11)
        prefix_table = np.full(V, -1, dtype=np.int64)
        prefix_table[:REAL_V] = rng.integers(-1, REAL_V, size=REAL_V)
        sampled.set_prefix_table(prefix_table)
        cache = self.cache(rng, dim)
        head_rows = cache.T.view(torch.uint8)  # (V, dim)

        # A record step first (prefetched), then a stratified one: the ranking has counted the first.
        early = torch.from_numpy(zipf_targets(rng, 49152))
        sampled.prefetch(700, early)
        sampled.upload(700, early)
        record_inputs = sampled.gather(700, cache)
        self.assertIsInstance(record_inputs, self.softmax.SampledLoss)
        np.testing.assert_array_equal(sampled.stratified.counts, np.bincount(early.numpy(), minlength=V))
        targets = torch.from_numpy(zipf_targets(rng, 49152))
        sampled.prefetch(845, targets)
        sampled.upload(845, targets)
        inputs = sampled.gather(845, cache)
        self.assertIs(inputs, sampled.loss_inputs[13184])
        self.assertEqual(inputs.chunks, 3)
        np.testing.assert_array_equal(sampled.stratified.counts,
                                      np.bincount(early.numpy(), minlength=V) + np.bincount(targets.numpy(), minlength=V))
        self.assertEqual(sampled.served, 3)
        for k in range(3):
            cand = sampled.candidates[k * 13184:(k + 1) * 13184]
            rows, rows_t, vocab_pos = inputs.slabs[3 * k:3 * k + 3]
            chunk = slice(k * 16384, (k + 1) * 16384)
            self.assertTrue(torch.equal(cand[inputs.target_pos[chunk]], targets[chunk]))
            self.assertTrue(torch.equal(rows.view(torch.uint8), head_rows[cand]))
            self.assertTrue(torch.equal(rows_t.view(torch.uint8), head_rows[cand].T))
            self.assertTrue(torch.equal(vocab_pos[cand].long(), torch.arange(13184)))
            self.assertEqual(int((vocab_pos >= 0).sum()), 13184)
            self.assertEqual(int(cand[vocab_pos[COPY_TOKEN_ID]]), COPY_TOKEN_ID)  # each chunk's own <copy> column
            logw = inputs.col_logw[k * 13184:(k + 1) * 13184]
            self.assertEqual(int((logw > 0).sum()), 2048)
            self.assertEqual(float(logw[vocab_pos[COPY_TOKEN_ID]]), 0.0)
            prefix = inputs.prefix_pos[chunk]
            kept = prefix >= 0
            self.assertTrue(torch.equal(cand[prefix[kept]], torch.from_numpy(prefix_table)[targets[chunk]][kept]))
            self.assertTrue((logw[prefix[kept]] == 0).all())
        self.assertFalse(torch.equal(sampled.candidates[:13184], sampled.candidates[13184:26368]))
        self.assertIn("served=3 chunk sets on rank 3", sampled.stratified_summary())

    def test_per_rank_counts_and_draws_are_deterministic(self):
        rng = np.random.default_rng(21)
        steps = [(700, zipf_targets(rng, 49152)), (845, zipf_targets(rng, 49152)), (846, zipf_targets(rng, 49152)),
                 (970, zipf_targets(rng, 40960))]

        def run(rank):
            sampled = self.make(rank=rank)
            cache = self.cache(np.random.default_rng(0))
            sets = []
            for step, targets in steps:
                sampled.upload(step, torch.from_numpy(targets))
                sampled.gather(step, cache)
                sets.append(sampled.candidates.clone())
            return sampled, sets

        a, sets_a = run(3)
        b, sets_b = run(3)
        c, sets_c = run(4)
        for x, y in zip(sets_a, sets_b):
            self.assertTrue(torch.equal(x, y))
        self.assertFalse(torch.equal(sets_a[1], sets_c[1]))  # rank 4 draws its own tail
        # Counted: every sampled step (700, 845, 846), not the full-softmax step 970.
        expected = sum(np.bincount(t, minlength=V) for s, t in steps if s < 970)
        np.testing.assert_array_equal(a.stratified.counts, expected)
        a.reset()
        self.assertEqual((int(a.stratified.counts.sum()), a.served), (0, 0))
        _, sets_again = run(3)
        self.assertTrue(torch.equal(sets_again[2], sets_a[2]))

    def test_prefetch_runs_two_steps_ahead_only_near_the_stratified_window(self):
        for enabled in (True, False):
            sampled = self.make(enabled=enabled)
            rng = np.random.default_rng(5)
            batches = {s: types.SimpleNamespace(targets_cpu=torch.from_numpy(zipf_targets(rng, 49152)))
                       for s in range(830, 990)}
            sampled.prefetched_through = 829  # as if prefetch_ahead had run every step before 830
            horizons = {}
            for step in range(830, 985):
                sampled.prefetch_ahead(step, batches.__getitem__)
                horizons[step] = sampled.prefetched_through
                if sampled.counts[step]:
                    sampled.upload(step, batches[step].targets_cpu)
                    sampled.uploaded = None  # skip the gather: only the queue is under test
            submitted = sampled.staging.submitted
            self.assertEqual(submitted, sorted(set(submitted)))  # each step once, in order
            self.assertEqual(submitted, [s for s in range(831, 986) if sampled.counts[s]])  # 830 itself: inline
            for step, h in horizons.items():
                near = enabled and any(s in sampled.stratified_steps for s in (step + 1, step + 2))
                self.assertEqual(h, step + 2 if near else step + 1, f"step {step}")
            if enabled:
                self.assertEqual((horizons[842], horizons[843], horizons[968], horizons[969]), (843, 845, 970, 970))

    def test_prefetching_ahead_builds_the_same_sets_as_one_step_ahead(self):
        rng = np.random.default_rng(9)
        prefix_table = np.full(V, -1, dtype=np.int64)
        prefix_table[:REAL_V] = rng.integers(-1, REAL_V, size=REAL_V)
        batches = {s: types.SimpleNamespace(targets_cpu=torch.from_numpy(zipf_targets(rng, 49152)))
                   for s in range(838, 852)}
        sets = []
        for lookahead in (1, 2):
            sampled = self.make()
            sampled.set_prefix_table(prefix_table)
            built = []
            for step in range(838, 850):
                if lookahead == 1:
                    sampled.prefetch(step + 1, batches[step + 1].targets_cpu)
                else:
                    sampled.prefetch_ahead(step, batches.__getitem__)
                staged = sampled.staging.take(step + 1)
                self.assertIsNotNone(staged)
                built.append((step + 1, tuple(None if a is None else a.clone() for a in staged)))
            sets.append(dict(built))
        self.assertEqual(sorted(sets[0]), sorted(sets[1]))
        for step in sets[0]:
            for a, b in zip(sets[0][step], sets[1][step]):
                self.assertTrue((a is None and b is None) or torch.equal(a, b), f"step {step}")


# ---------------------------------------------------------------------------------------------------------------------
# The chunked loss's plumbing, against a direct fp64 reference

class ChunkedLossPlumbingTests(unittest.TestCase):
    """StratifiedCPLMCrossEntropy with the GEMMs, the weighted CPLM kernel, the sampled dW and densify replaced by exact
    fp64 references: its loss and the gradients of x, the lm_head weight, p_copy and a_sink must equal autograd on the
    weighted CPLM mixture loss written out directly. Catches a wrong row slice, set, <copy> column, saved tensor or
    misplaced gradient; also which dW path runs."""

    @classmethod
    def setUpClass(cls):
        cls.softmax, cls.loss, cls.cplm, cls.head = import_trainer_modules()

    def run_case(self, min_rows):
        loss_module, head_module = self.loss, self.head
        torch.manual_seed(0)
        chunks, R, P, D = 3, 8, 16, 5
        x_s, w_s, grad_s = 0.25, 0.125, 0.5
        A, B, C = loss_module.SOFTCAP_A, loss_module.SOFTCAP_B, loss_module.SOFTCAP_C
        exact_grads, calls = {}, []

        def mixture_total(logits, target_pos, mtp_weights, prefix_pos, prefix_weight, col_logw, p_copy, a_sink, copy_col):
            z = A * torch.sigmoid((logits + B) / C)
            lse = torch.logsumexp(z + col_logw.double(), dim=1)
            rows = torch.arange(logits.shape[0])
            pl = torch.exp(z[rows, target_pos] - lse)
            al = torch.exp(z[:, copy_col] - lse)
            r = 1.0 / (1.0 - al).clamp_min(1e-6)
            pmix = pl * (1.0 + al * a_sink * r) + al * p_copy
            total = -torch.log(pmix + 1e-9) * mtp_weights[0].double()
            for k in range(1, mtp_weights.shape[0]):
                term = (lse - z[rows, target_pos.roll(-k)]) * mtp_weights[k].double()
                total = total + torch.cat([term[:-k], term.new_zeros(k)])
            has_prefix = prefix_pos >= 0
            total = total + torch.where(has_prefix, prefix_weight.double() * (lse - z[rows, prefix_pos.clamp(min=0)]),
                                        torch.zeros((), dtype=torch.float64))
            return total

        def ce(logits, targets, mtp_weights, prefix_targets, prefix_weight, col_logw, p_copy, a_sink, copy_col,
               losses, grad_input, d_pc, d_as, n_rows, n_predict, a, b, c, gs):
            with torch.enable_grad():  # a Function's forward runs with grad off
                lg = logits.detach().double().clone().requires_grad_(True)
                pc = p_copy.detach().double().clone().requires_grad_(True)
                asn = a_sink.detach().double().clone().requires_grad_(True)
                total = mixture_total(lg, targets, mtp_weights, prefix_targets, prefix_weight, col_logw, pc, asn,
                                      int(copy_col[0]))
                g_l, g_pc, g_as = torch.autograd.grad(total.sum(), (lg, pc, asn))
            losses.copy_(total.detach())
            d_pc.copy_(g_pc)
            d_as.copy_(g_as)
            exact_grads[grad_input.data_ptr()] = g_l

        def logit_gemm(x_f8, w_col, xs, ws):
            return (x_f8.double() * xs) @ (w_col.double() * ws)

        def backward_gemms(grad_input, rows_t, x_f8, xs, ws, gs):
            calls.append(("dense", None))
            grad = exact_grads[grad_input.data_ptr()]
            return grad @ (rows_t.double() * ws).T, (x_f8.double() * xs).T @ grad

        def sampled_backward(grad_input, rows_t, x_f8, xs, ws, gs, n_predict, copy_col, tpos, ppos):
            calls.append(("sampled", (int(copy_col[0]), x_f8.shape[0], tpos.clone(), ppos.clone())))
            grad = exact_grads[grad_input.data_ptr()]  # the reference is the exact dW: the sampled one is unbiased
            return grad @ (rows_t.double() * ws).T, (x_f8.double() * xs).T @ grad

        def densify(src, pos, dst):
            dst.copy_(torch.where(pos >= 0, src[:, pos.clamp(min=0).long()], torch.zeros((), dtype=src.dtype)))

        originals = {name: getattr(loss_module, name) for name in
                     ("_ce_logit_gemm", "stratified_cplm_ce_fwd_bwd", "_ce_backward_gemms", "sampled_densify")}
        head_originals = {"ce_backward": head_module.ce_backward, "MIN_ROWS": head_module.MIN_ROWS}
        loss_module._ce_logit_gemm, loss_module.stratified_cplm_ce_fwd_bwd = logit_gemm, ce
        loss_module._ce_backward_gemms, loss_module.sampled_densify = backward_gemms, densify
        head_module.ce_backward, head_module.MIN_ROWS = sampled_backward, min_rows
        try:
            e4m3 = torch.float8_e4m3fn
            head = torch.randn(V, D).div(w_s).to(e4m3)  # (V, D) fp8 lm_head rows
            x = torch.randn(chunks * R, D, dtype=torch.float32, requires_grad=True)
            lm_head_weight = torch.zeros(D, V, dtype=torch.float64, requires_grad=True)
            mtp_weights = torch.tensor([1.0, 0.5], dtype=torch.float32)
            prefix_weight = torch.tensor([0.25])
            p_copy = (torch.rand(chunks * R) * 0.5).requires_grad_(True)
            a_sink = torch.rand(chunks * R).requires_grad_(True)
            slabs, sets, copy_cols = [], [], []
            target_pos = torch.empty(chunks * R, dtype=torch.int64)
            prefix_pos = torch.randint(-1, P, (chunks * R,))
            col_logw = torch.zeros(chunks * P)
            # Sets over the padded vocabulary (ids above <copy> included), so <copy> sits at a different column per chunk.
            others = torch.cat([torch.arange(COPY_TOKEN_ID - 200, COPY_TOKEN_ID), torch.arange(COPY_TOKEN_ID + 1, V)])
            for k in range(chunks):
                draw = others[torch.randperm(others.numel())[:P - 1]]
                cand = torch.cat([draw, torch.tensor([COPY_TOKEN_ID])]).sort().values
                sets.append(cand)
                vocab_pos = torch.full((V,), -1, dtype=torch.int32)
                vocab_pos[cand] = torch.arange(P, dtype=torch.int32)
                copy_cols.append(int(vocab_pos[COPY_TOKEN_ID]))
                self.assertNotIn(copy_cols[-1], copy_cols[:-1])  # the seed puts <copy> at three different columns
                rows = head.view(torch.uint8)[cand].view(e4m3)  # fp8 has no CPU index kernel: move the bytes
                slabs += [rows, rows.view(torch.uint8).T.contiguous().view(e4m3), vocab_pos]
                not_copy = torch.tensor([p for p in range(P) if p != copy_cols[-1]])
                target_pos[k * R:(k + 1) * R] = not_copy[torch.randint(0, P - 1, (R,))]
                tail = not_copy[P // 2:]
                col_logw[k * P + tail] = 1.0 + k  # each chunk its own tail weight; <copy> stays exact
            prefix_pos[col_logw.view(chunks, P)[torch.arange(chunks * R) // R, prefix_pos.clamp(min=0)] != 0] = -1

            losses = loss_module.StratifiedCPLMCrossEntropy.apply(
                x, mtp_weights, target_pos, prefix_pos, prefix_weight, lm_head_weight, col_logw, x_s, w_s, grad_s,
                p_copy, a_sink, *slabs)
            grad_x, grad_w, grad_pc, grad_as = torch.autograd.grad(losses.sum(), (x, lm_head_weight, p_copy, a_sink))

            # The same loss, written directly on the quantized operands the function reads.
            xq = (x.detach().div(x_s).to(e4m3).double() * x_s).requires_grad_(True)
            wq = (head.double() * w_s).requires_grad_(True)  # (V, D)
            pc = p_copy.detach().double().requires_grad_(True)
            asn = a_sink.detach().double().requires_grad_(True)
            reference = []
            for k in range(chunks):
                rows = slice(k * R, (k + 1) * R)
                logits = xq[rows] @ wq[sets[k]].T
                reference.append(mixture_total(logits, target_pos[rows], mtp_weights, prefix_pos[rows], prefix_weight,
                                               col_logw[k * P:(k + 1) * P], pc[rows], asn[rows], copy_cols[k]))
            reference = torch.cat(reference)
            ref_x, ref_w, ref_pc, ref_as = torch.autograd.grad(reference.sum(), (xq, wq, pc, asn))

            self.assertEqual(losses.shape, (chunks * R,))
            self.assertTrue(torch.allclose(losses.double(), reference.detach(), rtol=1e-5, atol=1e-5))
            self.assertTrue(torch.allclose(grad_x.double(), ref_x, rtol=1e-5, atol=1e-7))
            self.assertEqual(grad_w.shape, (D, V))
            self.assertTrue(torch.allclose(grad_w.double(), ref_w.T, rtol=1e-6, atol=1e-8))
            self.assertTrue(torch.allclose(grad_pc.double(), ref_pc, rtol=1e-5, atol=1e-7))
            self.assertTrue(torch.allclose(grad_as.double(), ref_as, rtol=1e-5, atol=1e-7))
            return calls, copy_cols, target_pos, prefix_pos, R
        finally:
            for name, fn in originals.items():
                setattr(loss_module, name, fn)
            for name, value in head_originals.items():
                setattr(head_module, name, value)

    def test_sampled_dw_is_decided_by_the_rank_rows_not_the_chunk_rows(self):
        # 24 rows per "rank", 8 per chunk: a threshold above the chunk's rows but at the rank's still samples.
        calls, copy_cols, target_pos, prefix_pos, R = self.run_case(min_rows=24)
        self.assertEqual([kind for kind, _ in calls], ["sampled"] * 3)
        for k, (_, (copy_col, rows, tpos, ppos)) in enumerate(calls):
            self.assertEqual((copy_col, rows), (copy_cols[k], R))  # the chunk's own <copy> column and rows
            self.assertTrue(torch.equal(tpos, target_pos[k * R:(k + 1) * R]))
            self.assertTrue(torch.equal(ppos, prefix_pos[k * R:(k + 1) * R]))

    def test_below_min_rows_the_dense_dw_runs(self):
        calls, *_ = self.run_case(min_rows=25)
        self.assertEqual([kind for kind, _ in calls], ["dense"] * 3)


# ---------------------------------------------------------------------------------------------------------------------
# Wiring in cplm.py, step_graphs.py and train_gpt.py; the record folder's pool statistics

class WiringSourceTests(unittest.TestCase):
    def test_cplm_loss_dispatches_chunked_sets_to_the_stratified_loss(self):
        tree = ast.parse(source("track_1_short/perf/kernels/cplm.py"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cplm_loss")
        branch = next(n for n in ast.walk(fn) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == "isinstance(sampled_loss, ChunkedSampledLoss)")
        call = next(n for n in ast.walk(branch) if isinstance(n, ast.Call)
                    and ast.unparse(n.func) == "StratifiedCPLMCrossEntropy.apply")
        self.assertEqual([ast.unparse(a) for a in call.args], [
            "xf", "mtp_weights", "sampled_loss.target_pos[:n]", "sampled_loss.prefix_pos[:n]", "prefix_weight",
            "m.lm_head.weight", "sampled_loss.col_logw", "m.lm_head.x_s", "m.lm_head.w_s", "m.lm_head.grad_s",
            "p_copy", "a_sink", "*sampled_loss.slabs"])
        # ... and the forward takes them in that order (12 named + the slabs).
        loss_tree = ast.parse(source("track_1_short/perf/kernels/stratified_cplm.py"))
        cls = next(n for n in loss_tree.body if isinstance(n, ast.ClassDef) and n.name == "StratifiedCPLMCrossEntropy")
        forward = next(m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "forward")
        self.assertEqual([a.arg for a in forward.args.args][1:], [
            "x", "mtp_weights", "target_pos", "prefix_pos", "prefix_weight", "lm_head_weight", "col_logw", "x_s", "w_s",
            "grad_s", "p_copy", "a_sink"])
        self.assertEqual(forward.args.vararg.arg, "slabs")
        # The stratified branch comes before #414's own sampled branch.
        training = next(n for n in fn.body if isinstance(n, ast.If) and ast.unparse(n.test) == "m.training")
        self.assertIs(training.body[0], branch)

    def test_step_graph_key_and_census_cover_the_chunked_buffers(self):
        text = source("track_1_short/perf/cuda_graphs/step_graphs.py")
        self.assertIn("candidates=0 if cfg.sampled_loss is None else cfg.sampled_loss.width,", text)
        self.assertIn("for name, tensor in cs.cfg.sampled_loss.named_tensors():", text)

    def test_train_gpt_checks_the_kernel_before_compile_and_prints_the_proof_lines(self):
        text = source("train_gpt.py")
        init, check, compile_ = (text.index(s) for s in ("stratified_cplm.init()", "stratified_cplm.check_weighted_kernel()",
                                                         "torch.compile(model"))
        self.assertLess(init, check)
        self.assertLess(check, compile_)
        self.assertIn('assert problem is None, f"[stratified] {problem}"', text)
        self.assertIn('print0(f"STRATIFIED_SOFTMAX {sampled_softmax.describe()}"', text)
        self.assertIn('print0(f"STRATIFIED_SOFTMAX run {sampled_softmax.stratified_summary()}", console=True)', text)

    def test_pool_statistics_reads_the_printed_lines_and_not_the_source(self):
        spec = importlib.util.spec_from_file_location("pool_statistics_414", RECORD / "pool_statistics.py")
        stats = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stats)
        self.assertEqual(stats.EXPECTED_STEPS, 1049)
        softmax, *_ = import_trainer_modules()
        softmax.CandidateStaging = FakeStaging
        sampled = softmax.SampledSoftmax(schedule_1049(), V, model_dim=8, max_rows=49152, rank=0, world_size=8,
                                         device=torch.device("cpu"), enabled=True)
        sampled.served = 375
        on_line = f"STRATIFIED_SOFTMAX {sampled.describe()}; weighted CPLM CE kernel self-check passed"
        run_line = f"STRATIFIED_SOFTMAX run {sampled.stratified_summary()}"
        self.assertEqual(stats.STRATIFIED_ON.search(on_line)["width"], "13184")
        self.assertEqual(stats.SERVED.search(run_line)["served"], "375")
        code = "".join(source(p) for p in ("train_gpt.py", "track_1_short/sampled_softmax.py"))
        for pattern in (stats.STRATIFIED_ON, stats.STRATIFIED_ANY, stats.SERVED):
            self.assertIsNone(pattern.search(code))  # the log's leading source code never matches
        run_pool = (RECORD / "run_pool.sh").read_text(encoding="utf-8")
        self.assertIn("record_commit=5df6c1688a602d153bfb8a8f84302d095c483c44", run_pool)
        for script in ("node.sh", "run_pool.sh"):
            text = (RECORD / script).read_text(encoding="utf-8")
            self.assertIn("2026-12-01_StratifiedX11136On414", text)


if __name__ == "__main__":
    unittest.main()
