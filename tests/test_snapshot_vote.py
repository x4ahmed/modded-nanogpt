"""CPU tests of the snapshot-vote experiment (RTX_SNAPSHOT_STEPS, experiment/snapshot-vote).

Saving (track_1_short/portable/snapshots.py, train_gpt_rtx.py): the knob parses strictly and unknown or
out-of-range steps are rejected; with the knob off the trainer is the frozen baseline's statement for
statement (AST with the snapshot statements removed == git show 5be1ba0) and the gate's environment is the
baseline gate's; files round-trip bit for bit; the saver captures the values at the capture point (a later
in-place update does not reach the file, also through the CUDA async path when a GPU is present), writes
step-n, final-preavg and final, the key-window CRC and the meta; the smoke gate keeps the knob.

Voting (track_1_short/portable/snapshot_vote.py): every combiner against an fp64 reference; no combiner reads
the target (each combined distribution sums to 1 over the vocabulary, which a target-reading oracle fails;
the evaluation tool feeds the choosers context-only arguments); keys, k-means, quantiles and the low-rank
energy against references. GPU integration: tests/check_rtx5090.py with RTX_SNAPSHOT_STEPS=1, then
tools/eval_snapshots.py on that run (it checks final.snap against the run's final_val_loss to 1e-5).
"""
import ast
import functools
import gc
import importlib
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

import numpy as np
import torch

from track_1_short.portable import snapshot_vote as sv
from track_1_short.portable import snapshots

ROOT = Path(__file__).resolve().parents[1]
BASELINE_COMMIT = "5be1ba0ca09293a007997cdce51c036bca3e89ae"
KNOB = "RTX_SNAPSHOT_STEPS"


@functools.lru_cache(maxsize=None)
def baseline_source(path):
    return subprocess.run(["git", "show", f"{BASELINE_COMMIT}:{path}"], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout


def load_module(name, path=None, source=None, env=None, file=None):
    """A fresh module from a file or a source string, imported under `env` (the knob unset unless given)."""
    with patch.dict(os.environ, env or {}):
        if env is None or KNOB not in env:
            os.environ.pop(KNOB, None)
        if source is None:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        else:
            module = SimpleNamespace(__file__=str(file or ROOT / name))
            exec(compile(source, name, "exec"), module.__dict__)
        return module


def load_config(value=None):
    env = {} if value is None else {KNOB: value}
    return load_module("portable_config_under_test", ROOT / "track_1_short/portable/config.py", env=env)


# ---------------------------------------------------------------------------------------------------
# The knob

class KnobTests(unittest.TestCase):
    def test_off_values(self):
        self.assertEqual(load_config().SNAPSHOT_STEPS, ())
        self.assertEqual(load_config("").SNAPSHOT_STEPS, ())

    def test_lists_parse_sorted(self):
        self.assertEqual(load_config("900,925,950,960,1000,1050,1100,1150,1180").SNAPSHOT_STEPS,
                         (900, 925, 950, 960, 1000, 1050, 1100, 1150, 1180))
        self.assertEqual(load_config("960,900").SNAPSHOT_STEPS, (900, 960))
        self.assertEqual(load_config("1").SNAPSHOT_STEPS, (1,))

    def test_invalid_lists_rejected(self):
        for value in ("abc", "0", "-5", "1.5", "900,900", " 900", "900,", ",900", "900;925", "0900", "9e2", "900 925"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_config(value)

    def test_range_checked_against_the_run(self):
        snapshots.check_steps((1, 1193), 1194)
        for steps, total in (((1194,), 1194), ((1200,), 1194), ((900,), 2), ((2,), 2), ((0,), 10)):
            with self.subTest(steps=steps, total=total), self.assertRaises(ValueError):
                snapshots.check_steps(steps, total)

    def test_other_settings_unchanged(self):
        base = load_module("baseline_config", source=baseline_source("track_1_short/portable/config.py"))
        for value in (None, "900,925"):
            mine = load_config(value)
            for name in ("PORTABLE", "VIRTUAL_WORLD", "MICROBATCH_TOKENS", "NGRAM_DIVISOR", "VAL_SEQ_LEN",
                         "EVAL_CE_SLAB_ROWS", "WARMUP_MICROBATCHES", "MAX_STEPS"):
                self.assertEqual(getattr(mine, name), getattr(base, name), name)

    def test_key_window(self):
        self.assertEqual(snapshots.key_window(900), (875, 900))
        self.assertEqual(snapshots.key_window(960), (935, 960))
        self.assertEqual(snapshots.key_window(10), (0, 10))
        self.assertEqual(snapshots.KEY_STEPS, 25)


# ---------------------------------------------------------------------------------------------------
# Knob off = the baseline trainer and gate

def _is_snapshot_stmt(node):
    """A statement that exists only for the knob: the import, `snapshots = ...`, `if ... snapshots/SNAPSHOT_STEPS`."""
    if isinstance(node, ast.ImportFrom) and node.module == "track_1_short.portable.snapshots":
        return True
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "snapshots" for t in node.targets):
        return True
    if isinstance(node, ast.If):
        names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(node.test) if isinstance(n, ast.Attribute)}
        return "snapshots" in names or "SNAPSHOT_STEPS" in attrs
    return False


class _Strip(ast.NodeTransformer):
    def generic_visit(self, node):
        super().generic_visit(node)
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(node, field, None)
            if isinstance(stmts, list):
                setattr(node, field, [s for s in stmts if not _is_snapshot_stmt(s)])
        return node


class OffIsBaselineTests(unittest.TestCase):
    def test_trainer_without_snapshot_statements_is_the_baseline(self):
        mine = ast.parse((ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8"))
        base = ast.parse(baseline_source("train_gpt_rtx.py"))
        self.assertEqual(ast.dump(_Strip().visit(mine)), ast.dump(base))

    def test_every_snapshot_statement_is_guarded(self):
        """Every use of `snapshots` sits under an `if snapshots is not None` / `if rtx.SNAPSHOT_STEPS` (so the
        off path never touches it), and the hooks are where the spec puts them."""
        tree = ast.parse((ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8"))
        guarded = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and _is_snapshot_stmt(node):
                guarded |= {id(n) for n in ast.walk(node)}
        uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "snapshots"]
        assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and _is_snapshot_stmt(n)]
        assigned = {id(t) for a in assigns for t in a.targets}
        for n in uses:
            self.assertTrue(id(n) in guarded or id(n) in assigned, f"unguarded use at line {n.lineno}")
        source = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        for hook in ("snapshots.observe(step, batches)", "snapshots.after_update(step + 1,",
                     "snapshots.capture_state(FINAL_PREAVG,", "snapshots.capture_state(FINAL,", "snapshots.close()"):
            self.assertEqual(source.count(hook), 1, hook)
        # final-preavg before the tail averages ship; the step capture after the optimizer step.
        self.assertLess(source.index("capture_state(FINAL_PREAVG"), source.index("tail_averages.ship()"))
        self.assertLess(source.index("trainer.train_step(step, batches, tables)"), source.index("snapshots.after_update("))
        self.assertLess(source.index("final_val_loss={val_loss.item()"), source.index("capture_state(FINAL,"))

    def test_gate_off_environment_is_the_baselines(self):
        base = load_module("baseline_gate", source=baseline_source("tests/check_rtx5090.py"),
                           file=ROOT / "tests/check_rtx5090.py")
        mine = load_gate()
        for gate in (base, mine):
            with patch.dict(os.environ, RTX_STALE_FLAG="1"):
                os.environ.pop(KNOB, None)
                gate.configure(SimpleNamespace(seed=999, val_seq_len=65536))
                env = dict(os.environ)
            if gate is base:
                base_env = env
        base_env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"  # dc97aff's gate fix, carried on purpose
        self.assertEqual(env, base_env)


def load_gate():
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        sys.modules.pop("check_rtx5090", None)
        return importlib.import_module("check_rtx5090")
    finally:
        sys.path.remove(str(ROOT / "tests"))


class GateTests(unittest.TestCase):
    """tests/check_rtx5090.py wipes RTX_*: the knob must survive, or the gate silently checks the record."""

    def configure(self, **env):
        with patch.dict(os.environ, RTX_STALE_FLAG="1", **env):
            if KNOB not in env:
                os.environ.pop(KNOB, None)
            steps = load_gate().configure(SimpleNamespace(seed=999, val_seq_len=65536))
            return steps, dict(os.environ)

    def test_knob_survives_the_wipe(self):
        steps, env = self.configure(**{KNOB: "1"})
        self.assertEqual((steps, env[KNOB]), ("1", "1"))
        self.assertNotIn("RTX_STALE_FLAG", env)
        self.assertEqual(env["RTX_MAX_STEPS"], "2")

    def test_off_without_the_knob(self):
        steps, env = self.configure()
        self.assertEqual(steps, "")
        self.assertNotIn(KNOB, env)

    def test_gate_checks_the_proof_line_and_the_files(self):
        source = (ROOT / "tests/check_rtx5090.py").read_text(encoding="utf-8")
        self.assertIn('f"SNAPSHOT_STEPS run steps=', source)
        self.assertIn("len(snapshot_steps.split(\",\")) + 2", source)
        line = snapshots.proof_line((1,), Path("logs/snapshots/x"), 123)
        self.assertTrue(line.startswith("SNAPSHOT_STEPS run steps=1 "))


# ---------------------------------------------------------------------------------------------------
# File format and saver

def sample_tensors():
    g = torch.Generator().manual_seed(0)
    return {
        "model.bank": torch.randn(3, 5, 7, generator=g).bfloat16(),
        "model.scalars": torch.randn(9, generator=g),
        "model.zero_dim": torch.tensor(0.1 + 0.2),
        "model.ints": torch.arange(-5, 6, dtype=torch.int64),
        "model.empty": torch.empty(0, 4),
        "ngram_table": torch.randn(257, 13, generator=g).bfloat16(),
        "canon_mask": torch.randint(0, 256, (17, 3), dtype=torch.uint8, generator=g),
        "yarn.yarn.angular_freq": torch.rand(64, generator=g),
    }


class FileFormatTests(unittest.TestCase):
    def test_round_trip_is_exact(self):
        tensors = sample_tensors()
        meta = dict(final_val_loss=3.2948572123456789, attn=[0.1 + 0.2, 1e-300, -0.0], step=900, name="x")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "step-900.snap"
            nbytes = snapshots.write_snapshot(path, tensors, meta)
            self.assertEqual(nbytes, path.stat().st_size)
            self.assertFalse(path.with_name(path.name + ".tmp").exists())
            got, got_meta = snapshots.read_snapshot(path)
            self.assertEqual(got_meta, meta)
            self.assertEqual(list(got), list(tensors))
            for name, t in tensors.items():
                self.assertEqual((got[name].dtype, got[name].shape), (t.dtype, t.shape), name)
                self.assertTrue(torch.equal(got[name].reshape(-1).view(torch.uint8), t.reshape(-1).view(torch.uint8)), name)
            for name in ("ngram_table", "model.zero_dim", "canon_mask"):
                self.assertTrue(torch.equal(snapshots.map_tensor(path, name), tensors[name]), name)
            rows = torch.tensor([5, 0, 256, 5])
            self.assertTrue(torch.equal(snapshots.map_tensor(path, "ngram_table").index_select(0, rows),
                                        tensors["ngram_table"].index_select(0, rows)))
            gc.collect()  # Windows keeps a mapped file open until its map is gone
            some, _ = snapshots.read_snapshot(path, names={"canon_mask"})
            self.assertEqual(list(some), ["canon_mask"])
            with self.assertRaises(KeyError):
                snapshots.read_snapshot(path, names={"nope"})

    def test_bad_files_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.snap"
            path.write_bytes(b"not a snapshot")
            with self.assertRaises(ValueError):
                snapshots.read_header(path)
            snapshots.write_snapshot(path, {"a": torch.ones(1000)}, {})
            data = path.read_bytes()
            path.write_bytes(data[:-2000])
            with self.assertRaises(ValueError):
                snapshots.read_snapshot(path)

    def test_file_bytes_estimate(self):
        tensors = sample_tensors()
        with tempfile.TemporaryDirectory() as d:
            n = snapshots.write_snapshot(Path(d) / "a.snap", tensors, {"x": 1})
        self.assertGreaterEqual(snapshots.file_bytes(tensors, {"x": 1}), n)
        self.assertLessEqual(snapshots.file_bytes(tensors, {"x": 1}) - n, 2 * snapshots.ALIGN)


class ToyYarn:
    def __init__(self, scale, n):
        self.angular_freq = torch.linspace(0, 1, n)
        self.attn_scale = scale


class ToyModel(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(6, 4, device=device).bfloat16())
        self.s = torch.nn.Parameter(torch.tensor(0.5, device=device))
        self.register_buffer("pool", torch.ones(3, device=device))
        self.register_buffer("cache", torch.zeros(2, device=device), persistent=False)
        self.yarn, self.yarn_paired_head, self.yarn_wide = (ToyYarn(s, 8) for s in (0.13, 0.13, 0.085))
        for y in (self.yarn, self.yarn_paired_head, self.yarn_wide):
            y.angular_freq = y.angular_freq.to(device)


class ToyManager:
    def get_forward_args(self):
        return SimpleNamespace(ws_short=640, ws_long=1408, train_max_seq_len=2560)


def toy_batches(step, n=2):
    return [SimpleNamespace(inputs_cpu=np.arange(step * 10 + i, step * 10 + i + 5, dtype=np.int32)) for i in range(n)]


class SaverTests(unittest.TestCase):
    def run_saver(self, device="cpu", steps=(3, 5), total=8):
        torch.manual_seed(0)
        model = ToyModel(device)
        table = torch.randn(10, 4, device=device).bfloat16()
        lines, expected = [], {}
        with tempfile.TemporaryDirectory() as d:
            saver = snapshots.SnapshotSaver(steps, total, Path(d) / "run", snapshots.model_tensors(model, table),
                                            dict(run_id="run"), lambda s, console=False: lines.append(s))
            manager = ToyManager()
            for step in range(total):
                saver.observe(step, toy_batches(step))
                with torch.no_grad():
                    model.w.add_(1)  # the "optimizer step"
                    table.add_(1)
                saver.after_update(step + 1, model, table, manager)
                if step + 1 in steps:
                    expected[f"step-{step + 1}"] = (model.w.detach().cpu().clone(), table.cpu().clone())
                    with torch.no_grad():  # in-place, right after the capture, on the same stream
                        model.w.mul_(-7)
                        model.w.div_(-7)
            saver.capture_state(snapshots.FINAL_PREAVG, total, model, table, manager, total, tail_averaged=False)
            expected[snapshots.FINAL_PREAVG] = (model.w.detach().cpu().clone(), table.cpu().clone())
            with torch.no_grad():
                model.w.mul_(0.5)  # "tail averaging"
            saver.capture_state(snapshots.FINAL, total, model, table, manager, total,
                                extra=dict(canon_mask=torch.ones(4, 2, dtype=torch.uint8)), final_val_loss=3.25,
                                tail_averaged=True)
            expected[snapshots.FINAL] = (model.w.detach().cpu().clone(), table.cpu().clone())
            saver.close()
            files = sorted(p.name for p in (Path(d) / "run").iterdir())
            read = {p.name.removesuffix(".snap"): snapshots.read_snapshot(p) for p in (Path(d) / "run").iterdir()}
        return lines, files, read, expected

    def check(self, device):
        lines, files, read, expected = self.run_saver(device)
        self.assertEqual(files, ["final-preavg.snap", "final.snap", "step-3.snap", "step-5.snap"])
        self.assertTrue(lines[0].startswith("SNAPSHOT_STEPS run steps=3,5 finals=final-preavg,final "))
        saved = [l for l in lines if l.startswith("SNAPSHOT saved")]
        self.assertEqual(sorted(l.split()[2] for l in saved),
                         sorted(["step=3", "step=5", "step=final-preavg", "step=final"]))
        self.assertTrue(lines[-1].startswith("SNAPSHOT done files=4 "))
        for label, (w, table) in expected.items():
            tensors, meta = read[label]
            self.assertTrue(torch.equal(tensors["model.w"], w), label)
            self.assertTrue(torch.equal(tensors["ngram_table"], table), label)
            self.assertEqual(set(tensors) - {"canon_mask"},
                             {"model.w", "model.s", "model.pool", "ngram_table", "yarn.yarn.angular_freq",
                              "yarn.yarn_paired_head.angular_freq", "yarn.yarn_wide.angular_freq"})
            self.assertEqual(meta["label"], label)
            self.assertEqual(meta["yarn"]["yarn_wide"]["attn_scale"], 0.085)
            self.assertEqual(meta["forward"]["ws_long"], 1408)
        _, meta = read["step-5"]
        self.assertEqual((meta["step"], meta["forward"]["schedule_step"], meta["key_window"]), (5, 4, [0, 5]))
        crc = 0
        for step in range(0, 5):
            for b in toy_batches(step):
                crc = zlib.crc32(b.inputs_cpu, crc)
        self.assertEqual(meta["data_crc32"], crc)
        self.assertEqual(read["final"][1]["final_val_loss"], 3.25)
        self.assertTrue(torch.equal(read["final"][0]["canon_mask"], torch.ones(4, 2, dtype=torch.uint8)))
        self.assertNotIn("canon_mask", read["step-3"][0])

    def test_cpu(self):
        self.check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_cuda_async_copies(self):
        """Pinned non_blocking copies + events: a later in-place update on the stream never reaches the file."""
        self.check("cuda")
        with tempfile.TemporaryDirectory() as d:
            template = {"a": torch.zeros(3, 5, device="cuda").bfloat16(), "b": torch.zeros((), device="cuda")}
            saver = snapshots.SnapshotSaver((1,), 4, Path(d), template, {}, lambda *a, **k: None)
            buffers = saver.free.queue[0]
            self.assertTrue(all(b.is_pinned() and not b.is_cuda for b in buffers.values()))
            self.assertEqual({k: (b.dtype, b.shape) for k, b in buffers.items()},
                             {k: (t.dtype, t.shape) for k, t in template.items()})
            saver.close()
            self.assertFalse(buffers["a"].is_pinned())

    def test_template_mismatch_and_disk_space(self):
        with tempfile.TemporaryDirectory() as d:
            saver = snapshots.SnapshotSaver((1,), 4, Path(d), {"a": torch.zeros(3)}, {}, lambda *a, **k: None)
            with self.assertRaises(RuntimeError):
                saver.capture("x", 1, {"a": torch.zeros(4)}, {})
            with self.assertRaises(RuntimeError):
                saver.capture("x", 1, {"b": torch.zeros(3)}, {})
            saver.close()
            with patch.object(snapshots.shutil, "disk_usage", return_value=SimpleNamespace(free=10)):
                with self.assertRaises(RuntimeError):
                    snapshots.SnapshotSaver((1,), 4, Path(d), {"a": torch.zeros(3)}, {}, lambda *a, **k: None)
            with self.assertRaises(ValueError):
                snapshots.SnapshotSaver((4,), 4, Path(d), {"a": torch.zeros(3)}, {}, lambda *a, **k: None)

    def test_writer_error_surfaces(self):
        with tempfile.TemporaryDirectory() as d:
            saver = snapshots.SnapshotSaver((1,), 4, Path(d), {"a": torch.zeros(3)}, {}, lambda *a, **k: None)
            with patch.object(snapshots, "write_snapshot", side_effect=OSError("disk full")):
                saver.capture("x", 1, {"a": torch.zeros(3)}, {})
                saver.work.put(None)
                saver.thread.join()
            with self.assertRaises(RuntimeError):
                saver.poll()


# ---------------------------------------------------------------------------------------------------
# Voting math

def random_logp(K=4, n=40, V=29, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(K, n, V, generator=g, dtype=torch.float64) * 3
    return torch.log_softmax(logits, dim=-1), torch.randint(0, V, (n,), generator=g)


class MathTests(unittest.TestCase):
    def test_context_features_and_targets(self):
        logp, t = random_logp(K=1)
        p = logp[0].exp().numpy()
        maxlp, ent = sv.context_features(logp[0])
        np.testing.assert_allclose(maxlp.numpy(), np.log(p.max(-1)), rtol=1e-12)
        np.testing.assert_allclose(ent.numpy(), -(p * np.log(p)).sum(-1), rtol=1e-12)
        np.testing.assert_allclose(sv.at_targets(logp[0], t).numpy(), np.log(p[np.arange(len(t)), t.numpy()]), rtol=1e-12)
        logits = torch.randn(5, 11)
        np.testing.assert_allclose(sv.log_probs(logits).double().exp().sum(-1).numpy(), 1, rtol=1e-6)

    def test_prob_vote(self):
        logp, t = random_logp()
        lp = logp.gather(-1, t[None, :, None].expand(4, -1, 1))[..., 0]
        w = [0.1, 0.2, 0.3, 0.4]
        ref = np.log(sum(wk * np.exp(lp[k].numpy()) for k, wk in enumerate(w)))
        np.testing.assert_allclose(sv.prob_vote(lp, w).numpy(), ref, rtol=1e-12)
        np.testing.assert_allclose(sv.prob_vote(lp, [1, 0, 0, 0]).numpy(), lp[0].numpy(), rtol=1e-12)
        with self.assertRaises(AssertionError):
            sv.prob_vote(lp, [0.5, 0.5, 0.5, -0.5])

    def test_prob_vote_float32_all_weights(self):
        # Regression (seed-999 GPU eval): final 0.7 + 10 snapshots at 0.03 each crashed on a float32 sum check.
        lp = torch.randn(11, 64, dtype=torch.float32) - 5
        w = [0.7] + [(1 - 0.7) / 10] * 10
        ref = np.log(sum(wk * np.exp(lp[k].double().numpy()) for k, wk in enumerate(w)))
        np.testing.assert_allclose(sv.prob_vote(lp, w).double().numpy(), ref, rtol=1e-5)

    def test_loglinear(self):
        logp, t = random_logp()
        w = [0.4, 0.2, 0.2, 0.2]
        z = sum(wk * logp[k].numpy() for k, wk in enumerate(w))
        ref = z[np.arange(len(t)), t.numpy()] - np.log(np.exp(z).sum(-1))
        np.testing.assert_allclose(sv.loglinear(list(logp), w, t).numpy(), ref, rtol=1e-12)
        # The evaluation's streamed "final + all": final weight wf, then the running mean of the others.
        rest = sum(logp[k] for k in range(1, 4)) / 3
        np.testing.assert_allclose(sv.loglinear([logp[0], rest], [0.4, 0.6], t).numpy(), ref, rtol=1e-10)

    def test_switch_and_soft(self):
        logp, t = random_logp()
        lp = logp.gather(-1, t[None, :, None].expand(4, -1, 1))[..., 0]
        maxlp, ent = zip(*(sv.context_features(logp[k]) for k in range(4)))
        maxlp, ent = torch.stack(maxlp), torch.stack(ent)
        got, choice = sv.switch(lp, maxlp)
        for i in range(lp.shape[1]):
            k = int(np.argmax(maxlp[:, i].numpy()))
            self.assertEqual((int(choice[i]), float(got[i])), (k, float(lp[k, i])))
        for score in (maxlp.exp(), -ent):
            for beta in (0.0, 1.0, 10.0):
                s = score.numpy() * beta
                w = np.exp(s - s.max(0)) / np.exp(s - s.max(0)).sum(0)
                ref = np.log((w * np.exp(lp.numpy())).sum(0))
                np.testing.assert_allclose(sv.soft_vote(lp, score, beta).numpy(), ref, rtol=1e-12)

    def test_route(self):
        logp, t = random_logp(K=4)
        lp = logp.gather(-1, t[None, :, None].expand(4, -1, 1))[..., 0]
        sims = torch.rand(3, lp.shape[1], generator=torch.Generator().manual_seed(1), dtype=torch.float64) * 2 - 1
        for tau, thr, eps in ((10.0, -2.0, 0.0), (30.0, 0.2, 0.0), (5.0, -2.0, 0.3), (10.0, 0.5, 0.1)):
            out, fb, top = sv.route(lp[0], lp[1:], sims, tau, thr, eps)
            for i in range(lp.shape[1]):
                s = sims[:, i].numpy()
                order = np.argsort(-s)
                fallback = s[order[0]] < thr or s[order[0]] - s[order[1]] < eps
                w = np.exp(tau * s - (tau * s).max()); w /= w.sum()
                ref = lp[0, i].item() if fallback else math.log((w * np.exp(lp[1:, i].numpy())).sum())
                self.assertEqual((bool(fb[i]), int(top[i])), (fallback, int(order[0])))
                self.assertAlmostEqual(float(out[i]), ref, places=12)
        one, fb, _ = sv.route(lp[0], lp[1:2], sims[:1], 10.0, -2.0, 0.5)  # one snapshot: no tie
        self.assertFalse(bool(fb.any()))
        np.testing.assert_allclose(one.numpy(), lp[1].numpy(), rtol=1e-12)


class LeakageTests(unittest.TestCase):
    """A rule that never reads the target gives, at each position, a distribution over the vocabulary: score
    every entry v with the same context features and the probabilities sum to 1. Choosing by the target
    (an oracle) sums to more than 1."""
    K, N, V = 5, 30, 23

    def setUp(self):
        self.logp, _ = random_logp(self.K, self.N, self.V, seed=3)
        feats = [sv.context_features(self.logp[k]) for k in range(self.K)]
        self.maxlp = torch.stack([f[0] for f in feats])
        self.ent = torch.stack([f[1] for f in feats])
        self.sims = torch.rand(self.K - 1, self.N, generator=torch.Generator().manual_seed(4), dtype=torch.float64)

    def total(self, rule):
        """sum over v of exp(rule(lp of entry v)), per position."""
        return sum(rule(self.logp[:, :, v], torch.full((self.N,), v)).exp() for v in range(self.V))

    def assert_distribution(self, rule):
        np.testing.assert_allclose(self.total(rule).numpy(), 1.0, rtol=1e-10)

    def test_every_variant_sums_to_one(self):
        self.assert_distribution(lambda lp, t: sv.prob_vote(lp, [0.2] * 5))
        self.assert_distribution(lambda lp, t: sv.loglinear(list(self.logp), [0.5, 0.125, 0.125, 0.125, 0.125], t))
        self.assert_distribution(lambda lp, t: sv.switch(lp, self.maxlp)[0])
        for score in (self.maxlp.exp(), -self.ent):
            self.assert_distribution(lambda lp, t: sv.soft_vote(lp, score, 10.0))
        best, gap = sv.best_and_gap(self.sims)
        for thr, eps in ((float("-inf"), 0.0), (sv.lower_quantile(best, 0.5), sv.lower_quantile(gap, 0.25))):
            self.assert_distribution(lambda lp, t: sv.route(lp[0], lp[1:], self.sims, 30.0, thr, eps)[0])

    def test_an_oracle_fails_the_check(self):
        oracle = lambda lp, t: lp.max(dim=0).values  # picks the model that likes the scored entry best
        self.assertTrue(bool((self.total(oracle) > 1 + 1e-6).all()))

    def test_features_do_not_depend_on_the_target(self):
        """context_features, cosine_sims and best_and_gap take no target; the tool only passes lp's target row."""
        import inspect
        for fn in (sv.context_features, sv.cosine_sims, sv.best_and_gap, sv.lower_quantile, sv.spherical_kmeans):
            self.assertFalse({"t", "target", "targets"} & set(inspect.signature(fn).parameters), fn.__name__)

    def test_eval_tool_feeds_choosers_context_only(self):
        """In tools/eval_snapshots.py, the choosers' non-lp arguments are built from context-only names."""
        tree = ast.parse((ROOT / "tools/eval_snapshots.py").read_text(encoding="utf-8"))
        allowed = {"maxlp", "ent", "idx", "s", "score", "beta", "tau", "thr", "eps", "best", "gap", "tq", "eq",
                   "hs", "keys", "kind", "sims"}
        checked = set()
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "sv"):
                continue
            name = node.func.attr
            context_args = {"switch": node.args[1:], "soft_vote": node.args[1:], "route": node.args[2:],
                            "context_features": node.args, "cosine_sims": node.args, "best_and_gap": node.args,
                            "lower_quantile": node.args}.get(name)
            if context_args is None:
                continue
            used = {n.id for a in context_args for n in ast.walk(a) if isinstance(n, ast.Name)}
            if name == "context_features":
                used -= {"logp"}  # the model's whole distribution, not the target
            self.assertLessEqual(used, allowed, f"sv.{name} at line {node.lineno} reads {used - allowed}")
            checked.add(name)
        self.assertEqual(checked, {"switch", "soft_vote", "route", "context_features", "cosine_sims",
                                   "best_and_gap", "lower_quantile"})


class KeyAndRankTests(unittest.TestCase):
    def test_cosine_sims(self):
        g = torch.Generator().manual_seed(0)
        h, keys = torch.randn(7, 5, generator=g), torch.randn(3, 2, 5, generator=g)
        got = sv.cosine_sims(h, keys)
        for j in range(3):
            for i in range(7):
                ref = max(float(torch.dot(h[i], keys[j, c]) / (h[i].norm() * keys[j, c].norm())) for c in range(2))
                self.assertAlmostEqual(float(got[j, i]), ref, places=5)

    def test_spherical_kmeans_finds_clusters(self):
        g = torch.Generator().manual_seed(0)
        centers = torch.nn.functional.normalize(torch.randn(3, 16, generator=g), dim=-1)
        x = torch.cat([c + 0.05 * torch.randn(200, 16, generator=g) for c in centers])
        got = sv.spherical_kmeans(x, 3, seed=1)
        self.assertTrue(bool(((got @ centers.T).max(dim=0).values > 0.99).all()))
        self.assertTrue(torch.equal(got, sv.spherical_kmeans(x, 3, seed=1)))

    def test_sq_singular_values_and_energy(self):
        g = torch.Generator().manual_seed(0)
        for shape in ((50, 8), (8, 50), (300, 12)):
            a, b = torch.randn(*shape, generator=g), torch.randn(*shape, generator=g)
            ref = torch.linalg.svdvals((a - b).double()) ** 2
            got = sv.sq_singular_values(a.bfloat16(), b.bfloat16(), chunk_rows=7)
            ref = torch.linalg.svdvals((a.bfloat16().double() - b.bfloat16().double())) ** 2
            np.testing.assert_allclose(got.numpy(), ref.numpy(), rtol=1e-9, atol=1e-9)
        sq = torch.tensor([4.0, 3.0, 2.0, 1.0], dtype=torch.float64)
        self.assertEqual(sv.energy_kept(sq, [1, 2, 4, 10]), [0.4, 0.7, 1.0, 1.0])

    def test_lower_quantile(self):
        x = torch.tensor([5.0, 1.0, 4.0, 2.0, 3.0])
        self.assertEqual([sv.lower_quantile(x, q) for q in (0, 0.25, 0.5, 1)], [1.0, 2.0, 3.0, 5.0])


class EvalToolTests(unittest.TestCase):
    def test_imports_without_gpu_and_heldout_margin(self):
        tool = load_module("eval_snapshots_under_test", ROOT / "tools/eval_snapshots.py")
        self.assertEqual(tool.CHECK_TOL, 1e-5)
        with tempfile.TemporaryDirectory() as d:
            for i, n in enumerate((100, 100, 100, 1000)):
                header = np.zeros(256, dtype=np.int32)
                header[:3] = (20240520, 1, n)
                (Path(d) / f"fineweb_train_{i:06d}.bin").write_bytes(header.tobytes() + np.zeros(n, np.uint16).tobytes())
            fm = dict(train_files=str(Path(d) / "fineweb_train_*.bin"), total_steps=3)
            sched = SimpleNamespace(lookup=lambda s: (SimpleNamespace(batch_size=50), 0.0))  # 150 trained tokens
            args = SimpleNamespace(heldout_tokens=64, heldout_file="")
            calls = []
            batches, note = tool._heldout(args, fm, sched, 64, None, lambda *a: calls.append(a) or iter([1]))
            self.assertEqual((batches, len(calls)), ([1], 1))  # 300 tokens before the last shard >= 2 x 150
            args.heldout_file = str(Path(d) / "fineweb_train_000001.bin")  # 100 tokens before: too close
            batches, note = tool._heldout(args, fm, sched, 64, None, lambda *a: iter([1]))
            self.assertEqual(batches, [])
            self.assertIn("skipped", note)


if __name__ == "__main__":
    unittest.main()
