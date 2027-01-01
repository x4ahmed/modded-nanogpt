"""CPU checks for the #464 port's nested stage 2a/b experiment."""
import ast
import json
import os
from pathlib import Path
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


def schedule():
    hp = Hyperparameters()
    return TrainingSchedule(TRAINING_STAGES, hp.num_scheduled_iterations, hp.num_extension_iterations,
                            device="cpu", cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE,
                            ws_post_yarn_ext=WS_POST_YARN_EXT)


def make_sampler(sched, enabled):
    with patch.object(sampled, "NESTED", enabled):
        return sampled.PortableSampledSoftmax(sched, 50304, 8, 49152, torch.device("cpu"))


class TestPort(unittest.TestCase):
    def test_schedule(self):
        sched = schedule()
        base = make_sampler(sched, False)
        arm = make_sampler(sched, True)
        self.assertEqual(sched.total_steps, 1495)
        self.assertEqual(sum(sched.lookup(s)[0].batch_size for s in range(sched.total_steps)), 409993216)
        changed = [i for i, (a, b) in enumerate(zip(base.counts, arm.counts)) if a != b]
        self.assertEqual(changed, list(range(883, 1254)))
        self.assertEqual({(base.counts[s], arm.counts[s]) for s in changed}, {(14336, 8192)})
        self.assertEqual(arm.stratified_steps, base.stratified_steps)
        self.assertEqual(arm.counts[1254], 12288)
        self.assertEqual(arm.counts[-1], 0)
        self.assertEqual(len(changed) * 8 * 2, 5936)


    def test_parent_sweep_history_and_late_parity(self):
        sched = schedule()
        base, arm = [make_sampler(sched, enabled) for enabled in (False, True)]
        prefix = (np.arange(50304, dtype=np.int64) + 531) % 50304
        for sampler in (base, arm):
            sampler.set_prefix_table(prefix)
        for step in (0, 882, 883, 884, 1253, 1254, 1439, 1474):
            rows = sched.lookup(step)[0].batch_size // 8
            targets = np.random.default_rng(step).integers(0, 5000, size=rows)
            for s, switch in ((base, False), (arm, True)):
                with patch.object(sampled, "NESTED", switch):
                    s.build_rank(step, 3, targets, 2 if rows > 24576 else 1)
            self.assertEqual(base.builders[3].sweep_offset, arm.builders[3].sweep_offset)
            np.testing.assert_array_equal(base.stratified[3].counts, arm.stratified[3].counts)
            if step in nested.STEPS:
                self.assertTrue(np.isin(arm.built[3], base.built[3]).all())
                self.assertIsNone(arm.built[5])
            else:
                for a, b in zip(base.built, arm.built):
                    np.testing.assert_array_equal(a, b)

    @patch.object(sampled, "NESTED", True)
    def test_microbatch_upload_and_reset(self):
        def gather(_, cand, rows, rows_t, vocab_pos):
            vocab_pos.fill_(-1)
            vocab_pos[cand] = torch.arange(len(cand), dtype=torch.int32)
        arm = make_sampler(schedule(), True)
        targets = np.concatenate([np.arange(24576) % 6200, np.arange(24576) % 4100 + 5000])
        arm.build_rank(883, 7, targets, 2)
        original = arm.built[3].copy()
        arm.loss_inputs[8192].prefix_pos.fill_(44)
        with patch.object(arm, "_gather_rows", side_effect=gather):
            for m, target in enumerate(targets.reshape(2, -1)):
                inputs = arm.microbatch(883, m, 2, None)
                self.assertIsInstance(inputs, sampled.ChunkedSampledLoss)
                inverse = inputs.slabs[2].numpy()
                exact, weight = inputs.tail_meta[0].tolist()
                self.assertEqual(exact, [6208, 6144][m])
                self.assertAlmostEqual(weight, (14336 - exact) / (8192 - exact), places=5)
                pos = inputs.target_pos[:24576].numpy()
                np.testing.assert_array_equal(inverse[target], pos)
                self.assertTrue((pos >= 0).all() and (pos < exact).all())
                self.assertTrue(0 <= inverse[COPY_TOKEN_ID] < exact)
                self.assertTrue((inputs.prefix_pos[:24576] == -1).all().item())
                self.assertEqual(np.count_nonzero(inverse >= 0), 8192)
        self.assertEqual((arm.nested_chunks, arm.nested_grown), (2, 1))
        arm.reset()
        self.assertEqual((arm.nested_chunks, arm.nested_grown), (0, 0))
        arm.build_rank(883, 7, targets, 2)
        np.testing.assert_array_equal(original, arm.built[3])
        with self.assertRaisesRegex(ValueError, "microbatches"):
            arm.build_rank(883, 7, targets, 1)


class TestNested(unittest.TestCase):
    def setUp(self):
        self.parent = np.append(np.arange(14335) * 3, COPY_TOKEN_ID)
        self.pos = np.arange(49152) % 4000
        self.counts = np.arange(50304)

    def test_exact_frequent_and_tail(self):
        a, pos, meta = nested.build_nested(self.parent, self.pos, self.counts, 883, 2)
        np.testing.assert_array_equal(meta, [[6144, 4], [6144, 4]])
        for i, ids in enumerate(a.reshape(2, -1)):
            self.assertEqual(len(np.unique(ids)), 8192)
            self.assertTrue(np.isin(ids, self.parent).all())
            np.testing.assert_array_equal(ids[:6144], np.r_[self.parent[:4000], self.parent[-2144:]])
            rows = slice(i * 24576, (i + 1) * 24576)
            np.testing.assert_array_equal(ids[pos[rows]], self.parent[self.pos[rows]])
        self.assertFalse(np.array_equal(a[:8192], a[8192:]))
        for step, rank in ((884, 2), (883, 3)):
            b = nested.build_nested(self.parent, self.pos, self.counts, step, rank)[0]
            self.assertFalse(np.array_equal(a, b))

    def test_weighted_normalizer_over_four_disjoint_draws(self):
        # Four equally likely, disjoint tail quarters cover the whole nonconstant parent once.
        mass = np.exp(np.random.default_rng(42).standard_normal(50304))
        expected = mass[self.parent].sum()
        estimates = []
        for quarter in range(4):
            rng = Mock()
            rng.choice.side_effect = lambda rest, size, replace: np.split(rest, 4)[quarter]
            with patch.object(np.random, "default_rng", return_value=rng):
                ids, _, meta = nested.build_nested(self.parent, self.pos, self.counts, 883, 0)
            self.assertEqual(rng.choice.call_args.kwargs, {"size": 2048, "replace": False})
            exact, weight = int(meta[0, 0]), meta[0, 1]
            estimates.append(mass[ids[:exact]].sum() + weight * mass[ids[exact:8192]].sum())
        self.assertAlmostEqual(np.mean(estimates) / expected, 1, places=13)

    def test_capacity_limit_and_missing_copy(self):
        for size in (7935, 7936):
            pos = np.arange(49152) % size
            if size == 7935:
                meta = nested.build_nested(self.parent, pos, self.counts, 883, 0)[2]
                np.testing.assert_array_equal(meta, [[7936, 25], [7936, 25]])
            else:
                with self.assertRaisesRegex(ValueError, "overflow"):
                    nested.build_nested(self.parent, pos, self.counts, 883, 0)
        self.parent[-1] -= 1
        with self.assertRaisesRegex(ValueError, "copy"):
            nested.build_nested(self.parent, self.pos, self.counts, 883, 0)


class TestKernelPaths(unittest.TestCase):
    @staticmethod
    def function(name, namespace):
        tree = ast.parse((ROOT / "track_1_short/perf/kernels/cplm.py").read_text(encoding="utf-8"))
        if name == "backward":
            tree = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                        and n.name == "StratifiedCPLMCrossEntropy")
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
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

    def test_backward_only_nested_uses_direct_densify(self):
        head = Mock()
        densify = Mock(side_effect=lambda src, idx, dst: dst.fill_(3))
        backward = self.function("backward", dict(torch=torch, sampled_head=head, sampled_densify=densify,
                                                  STRATIFIED_WIDTH=12288, COPY_TOKEN_ID=COPY_TOKEN_ID))
        inverse = torch.arange(50304, dtype=torch.int32)
        inverse[COPY_TOKEN_ID] = 6143
        x, ones = torch.zeros(8, 2), torch.ones(8)
        for width in (8192, 12288):
            saved = (x, ones, ones * 2, ones, ones, ones[:1],
                     torch.empty(8, width), torch.empty(2, width), inverse)
            ctx = types.SimpleNamespace(chunks=1, saved_tensors=saved, n_predict=1, scales=(1., 2., 3.))
            head.ce_backward.return_value = (x, torch.full((2, 50304 if width == 8192 else width), 3.))
            grads = backward(ctx, 2 * ones)
            self.assertIs(head.ce_backward.call_args.kwargs["vocab_pos"], inverse if width == 8192 else None)
            self.assertEqual(len(grads), 15)
            self.assertEqual(grads[5].shape, (2, 50304))
            self.assertTrue(torch.equal(grads[10], 2 * ones))
            self.assertTrue(torch.equal(grads[11], 4 * ones))
            self.assertEqual(densify.call_count, int(width == 12288))


class TestTrainerWiring(unittest.TestCase):
    def test_run_end_check_keeps_numbers_but_no_result(self):
        # A miscounted run prints final_val_loss (numbers kept in the log), then fails before SCREEN_RESULT.
        src = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        order = [src.index(s) for s in ('print0(f"final_val_loss=', 'print0(f"NESTED complete chunks=',
                                        'raise RuntimeError(f"Incomplete nested sampling', "screening.record(")]
        self.assertEqual(order, sorted(order))
        self.assertEqual(src.count("NESTED complete chunks="), 1)


class TestPair(unittest.TestCase):
    @staticmethod
    def launch(command, cwd, env, check):
        out = Path(env["TRACK1_OUTPUT_DIR"])
        seed = int(env["RTX_SEEDS"])
        label = f"{env['RTX_LABEL']}_s{seed}"
        nested_on = int(env["RTX_NESTED"])
        result = dict(label=label, seed=seed, steps=1495, tokens=409993216, env=dict(gains=[0.25, 1]),
                      nll=3.30 + nested_on * .0005, ms=850000 - nested_on * 17000)
        data = json.dumps(result)
        (out / f"{label}.json").write_text(data)
        log = "MULTIRATE run (PR #464 cadence): ...\n"
        if nested_on:
            log += ("NESTED run parent=14336 width=8192 steps=883-1253 lut=pass\n"
                    "NESTED warmup chunks=8\nNESTED complete chunks=5936 grown=34\n")
        (out / "console.txt").write_text(log + f"step:1495/1495 val_loss:3.3\nSCREEN_RESULT {data}\n")

    @patch.dict(os.environ, RTX_NESTED="1", RTX_MAX_STEPS="2", SCREEN_SETTINGS="stale", TRAIN_SEED="99")
    def test_fresh_matched_pair_both_orders(self):
        with tempfile.TemporaryDirectory() as d, patch.object(run_nested_464.subprocess, "run", side_effect=self.launch) as call:
            for seed in (1400, 1401):
                run_nested_464.run_pair(Path(d), seed)
                summary = json.loads((Path(d) / f"seed-{seed}.json").read_text())
                self.assertAlmostEqual(summary["loss_delta"], .0005)
                self.assertAlmostEqual(summary["time_change_percent"], -2)
            envs = [c.kwargs["env"] for c in call.call_args_list]
            self.assertEqual([e["RTX_NESTED"] for e in envs], ["0", "1", "1", "0"])
            self.assertEqual([e["RTX_SEEDS"] for e in envs], ["1400", "1400", "1401", "1401"])
            self.assertTrue(all(not {"TRAIN_SEED", "SCREEN_SETTINGS", "RTX_MAX_STEPS"}.intersection(e) for e in envs))

    def test_incomplete_or_wrong_arm_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self.launch([], ROOT, dict(TRACK1_OUTPUT_DIR=d, RTX_SEEDS="1400", RTX_LABEL="nested464", RTX_NESTED="1"), True)
            log = out / "console.txt"
            original = log.read_text()
            with self.assertRaisesRegex(ValueError, "control"):
                run_nested_464.read_result(out, "pr464", 1400)
            for before, after in (("5936", "5935"), ("step:1495", "step:2"), ("SCREEN_RESULT", "MISSING"),
                                  ("409993216", "409993217"), ("lut=pass", "lut=fail")):
                log.write_text(original.replace(before, after))
                with self.assertRaises(ValueError):
                    run_nested_464.read_result(out, "nested464", 1400)
