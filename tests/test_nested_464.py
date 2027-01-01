"""CPU checks for the #464 port's nested stage 2a/b experiment (RTX_NESTED=1, RTX_NESTED_WIDTH 8192 or 12288)."""
import ast
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key, value in dict(PORTABLE="1", TAPER_BATCH_UNITS="20", NUM_SCHEDULED_ITERATIONS="1455",
                       SPEC_LARGE="1", SPEC_SMALL="1", FILTER_POWER="1024", FILTER_BANKS="vo_bank").items():
    os.environ.setdefault(key, value)

from tools import run_nested_464
from track_1_short.config import (COPY_TOKEN_ID, LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE,
                                  TRAINING_STAGES, WS_POST_YARN_EXT, Hyperparameters)
from track_1_short.portable import nested
from track_1_short.schedule import TrainingSchedule

# Use the actual host builders. The only Triton function here is replaced at the gather boundary.
triton = types.ModuleType("triton")
triton.jit = lambda f: f
triton.language = types.SimpleNamespace(constexpr=int)
with patch.dict(sys.modules, {"triton": triton, "triton.language": triton.language}):
    from track_1_short.portable import sampled

WIDTHS = (8192, 12288)


def schedule():
    hp = Hyperparameters()
    return TrainingSchedule(TRAINING_STAGES, hp.num_scheduled_iterations, hp.num_extension_iterations,
                            device="cpu", cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE,
                            ws_post_yarn_ext=WS_POST_YARN_EXT)


@contextlib.contextmanager
def arm(width):
    """The sampler reads NESTED and nested.WIDTH at call time, so both stay patched while an arm is used."""
    with patch.object(sampled, "NESTED", True), patch.object(nested, "WIDTH", width):
        yield


@contextlib.contextmanager
def control():
    with patch.object(sampled, "NESTED", False):
        yield


def make_sampler(sched, width=None):
    with (arm(width) if width else control()):
        return sampled.PortableSampledSoftmax(sched, 50304, 8, 49152, torch.device("cpu"))


def warmup_steps(sched, sampler):
    """train_gpt_rtx.main's warmup steps (stage starts, window changes, count changes, the embed split)."""
    transitions = sorted({a for a, _ in sched.boundaries[1:]} | set(sched.window_change_steps())
                         | set(sampler.count_change_steps()))
    return sorted({0, 1} | {s + o for s in transitions for o in (-2, -1, 0, 1) if s + o >= 2}
                  | {sched.split_step + o for o in (1, 2, 3) if sched.split_step + o < sched.total_steps})


def fake_gather(_, cand, rows, rows_t, vocab_pos):
    vocab_pos.fill_(-1)
    vocab_pos[cand] = torch.arange(len(cand), dtype=torch.int32)


class TestPort(unittest.TestCase):
    def test_schedule_and_warmup(self):
        sched = schedule()
        base = make_sampler(sched)
        with control():
            base_warm = warmup_steps(sched, base)
        self.assertEqual(sched.total_steps, 1495)
        self.assertEqual(sum(sched.lookup(s)[0].batch_size for s in range(sched.total_steps)), 409993216)
        for width in WIDTHS:
            with self.subTest(width=width), arm(width):
                s = make_sampler(sched, width)
                changed = [i for i, (a, b) in enumerate(zip(base.counts, s.counts)) if a != b]
                self.assertEqual(changed, list(range(883, 1254)))
                self.assertEqual({(base.counts[i], s.counts[i]) for i in changed}, {(14336, width)})
                self.assertEqual(s.stratified_steps, base.stratified_steps)
                self.assertEqual((s.counts[1254], s.counts[-1]), (12288, 0))
                self.assertEqual(len(changed) * 8 * 2, 5936)
                # The nested sets have their own loss input; the per-width inputs are the control's, less 14,336.
                self.assertEqual(set(s.loss_inputs), set(base.loss_inputs) - {14336})
                self.assertIs(type(s.nested_inputs), sampled.NestedSampledLoss)
                self.assertEqual((s.nested_inputs.width, s.nested_inputs.slabs[0].shape[0]), (width, width))
                self.assertIs(type(s.loss_inputs[12288]), sampled.ChunkedSampledLoss)
                # Both ends of the block are warmed up at both widths, with the control's warmup steps.
                self.assertTrue({883, 1254}.issubset(s.count_change_steps()))
                warm = warmup_steps(sched, s)
                self.assertEqual(warm, base_warm)
                self.assertTrue({882, 883, 1253, 1254}.issubset(warm))
                s.assert_warmup_covers(warm)
        self.assertIsNone(base.nested_inputs)

    def test_parent_sweep_history_and_late_parity(self):
        sched = schedule()
        prefix = (np.arange(50304, dtype=np.int64) + 531) % 50304
        for width in WIDTHS:
            base, s = make_sampler(sched), make_sampler(sched, width)
            for sampler in (base, s):
                sampler.set_prefix_table(prefix)
            for step in (0, 882, 883, 884, 1253, 1254, 1439, 1474):
                rows = sched.lookup(step)[0].batch_size // 8
                targets = np.random.default_rng(step).integers(0, 5000, size=rows)
                with control():
                    base.build_rank(step, 3, targets, 2 if rows > 24576 else 1)
                with arm(width):
                    s.build_rank(step, 3, targets, 2 if rows > 24576 else 1)
                with self.subTest(width=width, step=step):
                    self.assertEqual(base.builders[3].sweep_offset, s.builders[3].sweep_offset)
                    np.testing.assert_array_equal(base.stratified[3].counts, s.stratified[3].counts)
                    if step in nested.STEPS:
                        self.assertEqual(s.built[3].size, 2 * width)
                        self.assertTrue(np.isin(s.built[3], base.built[3]).all())
                        self.assertIsNone(s.built[5])
                    else:
                        for a, b in zip(base.built, s.built):
                            np.testing.assert_array_equal(a, b)

    def test_microbatch_upload_and_reset(self):
        targets = np.concatenate([np.arange(24576) % 6200, np.arange(24576) % 4100 + 5000])
        for width in WIDTHS:
            with self.subTest(width=width), arm(width):
                s = make_sampler(schedule(), width)
                s.build_rank(883, 7, targets, 2)
                original = s.built[3].copy()
                s.nested_inputs.prefix_pos.fill_(44)  # stale stage-1 prefix indices in the shared buffer
                with patch.object(s, "_gather_rows", side_effect=fake_gather):
                    for m, target in enumerate(targets.reshape(2, -1)):
                        inputs = s.microbatch(883, m, 2, None)
                        self.assertIs(inputs, s.nested_inputs)
                        inverse = inputs.slabs[2].numpy()
                        exact, weight = inputs.tail_meta[0].tolist()
                        self.assertEqual(exact, [6208, 6144][m])
                        self.assertAlmostEqual(weight, (14336 - exact) / (width - exact), places=5)
                        pos = inputs.target_pos[:24576].numpy()
                        np.testing.assert_array_equal(inverse[target], pos)
                        self.assertTrue((pos >= 0).all() and (pos < exact).all())
                        self.assertTrue(0 <= inverse[COPY_TOKEN_ID] < exact)
                        self.assertTrue((inputs.prefix_pos[:24576] == -1).all().item())
                        self.assertEqual(np.count_nonzero(inverse >= 0), width)
                self.assertEqual((s.nested_chunks, s.nested_grown), (2, 1))
                s.reset()
                self.assertEqual((s.nested_chunks, s.nested_grown), (0, 0))
                s.build_rank(883, 7, targets, 2)
                np.testing.assert_array_equal(original, s.built[3])
                with self.assertRaisesRegex(ValueError, "microbatches"):
                    s.build_rank(883, 7, targets, 1)

    def test_late_set_at_12288_is_not_nested(self):
        # 12,288 is also the late stratified width: the late steps keep their own input, and are not counted.
        targets = np.random.default_rng(5).integers(0, 5000, size=49152)
        with arm(12288):
            s = make_sampler(schedule(), 12288)
            with patch.object(s, "_gather_rows", side_effect=fake_gather):
                s.build_rank(1254, 0, targets, 2)  # no prefix table yet: prefix_pos is None here too
                for m in range(2):
                    self.assertIs(type(s.microbatch(1254, m, 2, None)), sampled.ChunkedSampledLoss)
                self.assertEqual(s.nested_chunks, 0)
                s.build_rank(1253, 0, targets, 2)
                self.assertIs(type(s.microbatch(1253, 0, 2, None)), sampled.NestedSampledLoss)
                self.assertEqual(s.nested_chunks, 1)


class TestNested(unittest.TestCase):
    def setUp(self):
        self.parent = np.append(np.arange(14335) * 3, COPY_TOKEN_ID)
        self.pos = np.arange(49152) % 4000
        self.counts = np.arange(50304)

    def build(self, width, pos=None, step=883, rank=2):
        with patch.object(nested, "WIDTH", width):
            return nested.build_nested(self.parent, self.pos if pos is None else pos, self.counts, step, rank)

    def test_exact_frequent_and_tail(self):
        for width in WIDTHS:
            with self.subTest(width=width):
                a, pos, meta = self.build(width)
                np.testing.assert_allclose(meta, [[6144, 8192 / (width - 6144)]] * 2, rtol=1e-6)
                for i, ids in enumerate(a.reshape(2, -1)):
                    self.assertEqual(len(np.unique(ids)), width)
                    self.assertTrue(np.isin(ids, self.parent).all())
                    np.testing.assert_array_equal(ids[:6144], np.r_[self.parent[:4000], self.parent[-2144:]])
                    rows = slice(i * 24576, (i + 1) * 24576)
                    np.testing.assert_array_equal(ids[pos[rows]], self.parent[self.pos[rows]])
                self.assertFalse(np.array_equal(a[:width], a[width:]))
                for step, rank in ((884, 2), (883, 3)):
                    self.assertFalse(np.array_equal(a, self.build(width, step=step, rank=rank)[0]))

    def test_weighted_normalizer_is_unbiased(self):
        # 8,192: four equally likely, disjoint tail quarters of the 8,192 non-exact ids cover each id once.
        # 12,288: the tail is 3 of the 4 quarters, so each id is drawn in 3 of the 4 equally likely draws.
        mass = np.exp(np.random.default_rng(42).standard_normal(50304))
        expected = mass[self.parent].sum()
        for width in WIDTHS:
            estimates = []
            for quarter in range(4):
                if width == 8192:
                    draw = lambda rest, size, replace, q=quarter: np.split(rest, 4)[q]
                else:
                    draw = lambda rest, size, replace, q=quarter: np.concatenate(
                        [part for i, part in enumerate(np.split(rest, 4)) if i != q])
                rng = Mock()
                rng.choice.side_effect = draw
                with patch.object(np.random, "default_rng", return_value=rng):
                    ids, _, meta = self.build(width, rank=0)
                self.assertEqual(rng.choice.call_args.kwargs, {"size": width - 6144, "replace": False})
                exact, weight = int(meta[0, 0]), meta[0, 1]
                estimates.append(mass[ids[:exact]].sum() + weight * mass[ids[exact:width]].sum())
            with self.subTest(width=width):
                self.assertAlmostEqual(np.mean(estimates) / expected, 1, places=6)

    def test_capacity_limit_and_missing_copy(self):
        for width, fits in ((8192, 7935), (12288, 12031)):
            with self.subTest(width=width):
                meta = self.build(width, pos=np.arange(49152) % fits, rank=0)[2]
                np.testing.assert_allclose(meta, [[fits + 1, (14336 - fits - 1) / 256]] * 2)
                with self.assertRaisesRegex(ValueError, "overflow"):
                    self.build(width, pos=np.arange(49152) % (fits + 1), rank=0)
        self.parent[-1] -= 1
        with self.assertRaisesRegex(ValueError, "copy"):
            self.build(8192, rank=0)

    def test_width_knob(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("RTX_")}
        code = "import track_1_short.portable.config as c; print(c.NESTED, c.NESTED_WIDTH)"
        for extra, passes, text in (({}, True, "False 8192"), ({"RTX_NESTED": "1"}, True, "True 8192"),
                                    ({"RTX_NESTED": "1", "RTX_NESTED_WIDTH": "12288"}, True, "True 12288"),
                                    ({"RTX_NESTED": "1", "RTX_NESTED_WIDTH": "10240"}, False, "must be 8192 or 12288"),
                                    ({"RTX_NESTED_WIDTH": "12288"}, False, "needs RTX_NESTED=1")):
            with self.subTest(**extra):
                run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=dict(env, **extra),
                                     capture_output=True, text=True)
                self.assertIn(text, run.stdout + run.stderr)
                self.assertEqual(run.returncode == 0, passes)


class TestKernelPaths(unittest.TestCase):
    SOURCE = (ROOT / "track_1_short/perf/kernels/cplm.py").read_text(encoding="utf-8")

    @classmethod
    def node(cls, name, owner=None):
        tree = ast.parse(cls.SOURCE)
        body = tree.body
        if owner:
            body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == owner).body
        return next(n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)

    @classmethod
    def function(cls, name, namespace, owner=None):
        fn = cls.node(name, owner)
        if isinstance(fn, ast.FunctionDef):
            fn.decorator_list.clear()
        exec(compile(ast.Module([fn], []), "cplm.py", "exec"), namespace)
        return namespace[name]

    def test_lut_dispatch_uses_live_width(self):
        kernels = {8192: Mock(), 12288: Mock()}
        fn = self.function("stratified_cplm_ce_fwd_bwd_lut",
                           dict(Tensor=torch.Tensor, STRATIFIED_CPLM_LUT_KERNELS=kernels,
                                CE_KERNEL_BLOCK_SIZE=256, STRATIFIED_CE_LUT_SMEM=123))
        for width in (8192, 12288, 8192):
            logits, meta = torch.empty(8, width), torch.tensor([6144., 4.])
            fn(logits, *([None] * 7), meta, *([None] * 4), 8, 1, 1., 2., 3., 4.)
            self.assertIs(kernels[width].call_args.args[2][0], logits)
            self.assertIs(kernels[width].call_args.args[2][-1], meta)
        self.assertEqual([k.call_count for k in kernels.values()], [2, 1])

    def test_backward_direct_by_type_not_width(self):
        head = Mock()
        densify = Mock(side_effect=lambda src, idx, dst: dst.fill_(3))
        backward = self.function("backward", dict(torch=torch, sampled_head=head, sampled_densify=densify,
                                                  COPY_TOKEN_ID=COPY_TOKEN_ID), owner="StratifiedCPLMCrossEntropy")
        inverse = torch.arange(50304, dtype=torch.int32)
        inverse[COPY_TOKEN_ID] = 6143
        x, ones = torch.zeros(8, 2), torch.ones(8)
        for direct, width in ((True, 8192), (True, 12288), (False, 12288)):
            densify.reset_mock()
            saved = (x, ones, ones * 2, ones, ones, ones[:1],
                     torch.empty(8, width), torch.empty(2, width), inverse)
            ctx = types.SimpleNamespace(chunks=1, saved_tensors=saved, n_predict=1, scales=(1., 2., 3.), direct=direct)
            head.ce_backward.return_value = (x, torch.full((2, 50304 if direct else width), 3.))
            grads = backward(ctx, 2 * ones)
            with self.subTest(direct=direct, width=width):
                self.assertIs(head.ce_backward.call_args.kwargs["vocab_pos"], inverse if direct else None)
                self.assertEqual(len(grads), 15)
                self.assertEqual(grads[5].shape, (2, 50304))
                self.assertTrue(torch.equal(grads[10], 2 * ones))
                self.assertTrue(torch.equal(grads[11], 4 * ones))
                self.assertEqual(densify.call_count, int(not direct))

    def test_forwards_set_the_backward_path(self):
        class Ctx(types.SimpleNamespace):
            def save_for_backward(self, *tensors):
                self.saved = tensors

        ns = dict(torch=torch, COPY_TOKEN_ID=COPY_TOKEN_ID, SOFTCAP_A=1., SOFTCAP_B=0., SOFTCAP_C=1.,
                  _ce_logit_gemm=lambda x, w, xs, ws: torch.zeros(x.shape[0], w.shape[1]),
                  stratified_cplm_ce_fwd_bwd_lut=lambda *args: None)
        forward = self.function("forward", ns, owner="StratifiedCPLMCrossEntropy")
        width, rows = 12288, 8
        slabs = (torch.zeros(width, 4, dtype=torch.float8_e4m3fn), torch.zeros(4, width, dtype=torch.float8_e4m3fn),
                 torch.zeros(50304, dtype=torch.int32))
        args = (torch.randn(rows, 4), torch.ones(1), torch.zeros(rows, dtype=torch.int64),
                torch.full((rows,), -1, dtype=torch.int64), torch.zeros(1), None, torch.tensor([[6144., 1.33]]),
                1., 1., 1., torch.zeros(rows), torch.zeros(rows), *slabs)
        ctx = Ctx()
        self.assertEqual(forward(ctx, *args).shape, (rows,))
        self.assertEqual((ctx.direct, ctx.chunks), (False, 1))
        # The nested subclass runs the same forward, then picks the direct densify.
        class Base:
            pass
        Base.forward = staticmethod(forward)
        ns_sub = dict(StratifiedCPLMCrossEntropy=Base, __name__="cplm")
        exec(compile(ast.Module([self.node("NestedCPLMCrossEntropy")], []), "cplm.py", "exec"), ns_sub)
        nested_fn = ns_sub["NestedCPLMCrossEntropy"]
        self.assertTrue(issubclass(nested_fn, Base))
        ctx = Ctx()
        self.assertEqual(nested_fn.forward(ctx, *args).shape, (rows,))
        self.assertEqual((ctx.direct, ctx.chunks), (True, 1))

    def test_model_picks_the_loss_by_type(self):
        self.assertIn("loss_fn = NestedCPLMCrossEntropy if isinstance(sampled_loss, NestedSampledLoss) "
                      "else StratifiedCPLMCrossEntropy", self.SOURCE)
        self.assertTrue(issubclass(sampled.NestedSampledLoss, sampled.ChunkedSampledLoss))
        loss = sampled.NestedSampledLoss(slabs=(), target_pos=None, prefix_pos=None, tail_meta=None, chunks=1, width=1)
        self.assertFalse(hasattr(loss, "__dict__"))  # slots only, like its parent


class TestTrainerWiring(unittest.TestCase):
    def test_run_end_check_keeps_numbers_but_no_result(self):
        # A miscounted run prints final_val_loss (numbers kept in the log), then fails before SCREEN_RESULT.
        src = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        order = [src.index(s) for s in ('print0(f"final_val_loss=', 'print0(f"NESTED complete chunks=',
                                        'raise RuntimeError(f"Incomplete nested sampling', "screening.record(")]
        self.assertEqual(order, sorted(order))
        self.assertEqual(src.count("NESTED complete chunks="), 1)


class TestPool(unittest.TestCase):
    NLL = {None: 3.30, 8192: 3.3005, 12288: 3.3002}
    MS = {None: 850000, 8192: 833000, 12288: 844000}

    @classmethod
    def launch(cls, command, cwd, env, check):
        out = Path(env["TRACK1_OUTPUT_DIR"])
        seed = int(env["RTX_SEEDS"])
        label = f"{env['RTX_LABEL']}_s{seed}"
        width = int(env["RTX_NESTED_WIDTH"]) if env["RTX_NESTED"] == "1" else None
        result = dict(label=label, seed=seed, steps=1495, tokens=409993216, env=dict(gains=[0.25, 1]),
                      nll=cls.NLL[width], ms=cls.MS[width])
        data = json.dumps(result)
        (out / f"{label}.json").write_text(data)
        log = "MULTIRATE run (PR #464 cadence): ...\n"
        if width:
            log += (f"NESTED run parent=14336 width={width} steps=883-1253 lut=pass\n"
                    "NESTED warmup chunks=40\nNESTED complete chunks=5936 grown=762\n")
        (out / "console.txt").write_text(log + f"step:1495/1495 val_loss:3.3\nSCREEN_RESULT {data}\n")

    @patch.dict(os.environ, RTX_NESTED="1", RTX_NESTED_WIDTH="12288", RTX_MAX_STEPS="2", SCREEN_SETTINGS="stale",
                TRAIN_SEED="99")
    def test_fresh_rotating_triplets(self):
        with tempfile.TemporaryDirectory() as d, \
                patch.object(run_nested_464.subprocess, "run", side_effect=self.launch) as call:
            for seed in (1400, 1401, 1402):
                run_nested_464.run_seed(Path(d), seed)
                summary = json.loads((Path(d) / f"seed-{seed}.json").read_text())
                self.assertAlmostEqual(summary["deltas"]["nested8192"]["loss_delta"], .0005)
                self.assertAlmostEqual(summary["deltas"]["nested8192"]["time_change_percent"], -2)
                self.assertAlmostEqual(summary["deltas"]["nested12288"]["loss_delta"], .0002)
                self.assertAlmostEqual(summary["deltas"]["nested12288"]["time_change_percent"], 100 * (844 / 850 - 1))
            envs = [c.kwargs["env"] for c in call.call_args_list]
        self.assertEqual([e["RTX_LABEL"] for e in envs],
                         ["nested12288", "pr464", "nested8192", "pr464", "nested8192", "nested12288",
                          "nested8192", "nested12288", "pr464"])
        for e in envs:
            width = run_nested_464.ARMS[e["RTX_LABEL"]]
            self.assertEqual(e["RTX_NESTED"], "1" if width else "0")
            self.assertEqual(e.get("RTX_NESTED_WIDTH"), str(width) if width else None)
            self.assertFalse({"TRAIN_SEED", "SCREEN_SETTINGS", "RTX_MAX_STEPS"}.intersection(e))

    def test_incomplete_or_wrong_arm_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self.launch([], ROOT, dict(TRACK1_OUTPUT_DIR=d, RTX_SEEDS="1400", RTX_LABEL="nested12288", RTX_NESTED="1",
                                       RTX_NESTED_WIDTH="12288"), True)
            run_nested_464.read_result(out, "nested12288", 1400)
            with self.assertRaisesRegex(ValueError, "control"):
                run_nested_464.read_result(out, "pr464", 1400)
            log = out / "console.txt"
            original = log.read_text()
            for before, after in (("5936", "5935"), ("step:1495", "step:2"), ("SCREEN_RESULT", "MISSING"),
                                  ("409993216", "409993217"), ("lut=pass", "lut=fail"), ("width=12288", "width=8192")):
                log.write_text(original.replace(before, after))
                with self.subTest(change=after), self.assertRaises(ValueError):
                    run_nested_464.read_result(out, "nested12288", 1400)
