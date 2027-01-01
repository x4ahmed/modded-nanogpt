"""CPU checks for the nested-block profile (RTX_PROFILE_STEPS, portable/nested_profile.py, tools/profile_nested_464.*)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from torch.autograd import DeviceType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key, value in dict(PORTABLE="1", TAPER_BATCH_UNITS="20", NUM_SCHEDULED_ITERATIONS="1455",
                       SPEC_LARGE="1", SPEC_SMALL="1", FILTER_POWER="1024", FILTER_BANKS="vo_bank").items():
    os.environ.setdefault(key, value)

from tools import profile_nested_464
from track_1_short.config import (LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, WS_POST_YARN_EXT,
                                  Hyperparameters)
from track_1_short.portable import nested, nested_profile
from track_1_short.portable.nested_profile import NestedProfile, busy_union, classify_gemm, parse_steps
from track_1_short.schedule import TrainingSchedule

triton = types.ModuleType("triton")
triton.jit = lambda f: f
triton.language = types.SimpleNamespace(constexpr=int)
with patch.dict(sys.modules, {"triton": triton, "triton.language": triton.language}):
    from track_1_short.portable import sampled

R, D = 24576, 512


def schedule():
    hp = Hyperparameters()
    return TrainingSchedule(TRAINING_STAGES, hp.num_scheduled_iterations, hp.num_extension_iterations, device="cpu",
                            cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE,
                            ws_post_yarn_ext=WS_POST_YARN_EXT)


def counts(width=None):
    with patch.object(sampled, "NESTED", width is not None), patch.object(nested, "WIDTH", width or 8192):
        return sampled.PortableSampledSoftmax(schedule(), 50304, 8, 49152, torch.device("cpu")).counts


class FakeEvent:
    clock = 0

    def record(self):
        FakeEvent.clock += 1
        self.t = FakeEvent.clock

    def elapsed_time(self, end):
        return 0.5 * (end.t - self.t)  # 0.5 ms per phase


def ev(name, start, end, cuda=True, shapes=None, device_us=None):
    return types.SimpleNamespace(name=name, device_type=DeviceType.CUDA if cuda else DeviceType.CPU,
                                 time_range=types.SimpleNamespace(start=start, end=end), input_shapes=shapes,
                                 device_time_total=device_us)


def microbatch_events(t, width):
    """One microbatch's lm_head events at time t (us): kernels back to back with a 100 us gap, and the CPU ops."""
    return [
        ev("stratified_cplm_ce_fwd_bwd_lut_kernel" if width == 8192 else "cplm_ce_fwd_bwd_lut_kernel", t, t + 1000),
        ev("_gather_dual_fp8_kernel", t + 1000, t + 1100),
        ev("triton_poi_fused_add_7", t + 1200, t + 1500),  # after a 100 us idle gap
        ev("nanogpt::selected_lt", t, t + 10, cuda=False, shapes=[[R, D], [D, width], [], [], [], []], device_us=2000),
        ev("nanogpt::selected_lt", t, t + 10, cuda=False, shapes=[[R, width], [width, D], [], [], [], []],
           device_us=1500),
        ev("nanogpt::selected_lt", t, t + 10, cuda=False, shapes=[[width, R // 4], [R // 4, D], [], [], [], []],
           device_us=500),
        ev("nanogpt::selected_lt", t, t + 10, cuda=False, shapes=[[R, D], [D, 3 * D], [], [], [], []], device_us=900),
        ev("nanogpt::sampled_head_wg_densify", t, t + 10, cuda=False, device_us=800),
        ev("cudaStreamSynchronize", t + 20, t + 220, cuda=False),
        ev("cudaLaunchKernel", t + 20, t + 25, cuda=False),
    ]


class FakeProfiler:
    def __init__(self, events):
        self._events = events

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def events(self):
        return self._events


class TestPieces(unittest.TestCase):
    def test_parse_steps(self):
        self.assertEqual(parse_steps("1000:1016"), (1000, 1016))
        self.assertIsNone(parse_steps(""))
        for bad in ("5:5", "9:3", "-1:4"):
            with self.assertRaises(ValueError):
                parse_steps(bad)

    def test_classify_gemm(self):
        for width in (8192, 14336):
            self.assertEqual(classify_gemm([[R, D], [D, width], []], width), "logit")
            self.assertEqual(classify_gemm([[R, width], [width, D], []], width), "dx")
            self.assertEqual(classify_gemm([[width, R // 4], [R // 4, D], []], width), "dw")
            self.assertIsNone(classify_gemm([[R, D], [D, 3 * D], []], width))  # an MLP GEMM
            self.assertIsNone(classify_gemm([[R, D]], width))
            self.assertIsNone(classify_gemm(None, width))

    def test_busy_union(self):
        self.assertEqual(busy_union([]), 0)
        self.assertEqual(busy_union([(0, 10), (5, 12), (20, 25), (21, 22)]), 17)


class TestWindowChecks(unittest.TestCase):
    def test_windows_are_checked(self):
        sched, c = schedule(), counts()
        self.assertEqual(NestedProfile("1000:1016", 1032, None, None, {}, counts=c, schedule=sched).width, 14336)
        self.assertEqual(NestedProfile("1000:1016", 1032, None, None, {}, counts=counts(8192), schedule=sched).width,
                         8192)
        for spec, max_steps, text in (("1000:1016", None, "RTX_MAX_STEPS"), ("1000:1016", 1031, "RTX_MAX_STEPS"),
                                      ("870:886", 902, "candidate count"), ("1120:1136", 1152, "stage")):
            with self.subTest(spec=spec, max_steps=max_steps), self.assertRaisesRegex(ValueError, text):
                NestedProfile(spec, max_steps, None, None, {}, counts=c, schedule=sched)
        off = NestedProfile.disabled()
        off.before_step(1000)
        self.assertIsInstance(off.phase("forward"), type(nested_profile.contextlib.nullcontext()))


class TestReport(unittest.TestCase):
    def run_windows(self, width, out):
        events = []
        for i in range(16 * 16):
            events += microbatch_events(10000 * i, width)
        printed = []
        prof = NestedProfile("1000:1016", 1032, out, lambda s, console=False: printed.append(s),
                             dict(label="x", nested=width == 8192, width=width if width == 8192 else None),
                             counts=counts(8192 if width == 8192 else None), schedule=schedule(),
                             event=FakeEvent, sync=lambda: None, profiler=lambda: FakeProfiler(events))
        for step in range(1000, 1033):
            # The traced window takes 40 ms/step, unlike the 10 ms/step clean window.
            now = (min(step, 1016) - 1000) * .010 + max(0, step - 1016) * .040
            with patch.object(nested_profile, "time", types.SimpleNamespace(perf_counter=lambda: now)):
                prof.before_step(step)
            if step == 1032:
                break
            for _ in range(8):
                with prof.phase("build"):
                    pass
                for _ in range(2):
                    for name in ("upload", "forward", "backward"):
                        with prof.phase(name):
                            pass
        return prof, printed

    def test_report_per_step(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "profile-x.json"
            prof, printed = self.run_windows(8192, out)
            result = json.loads(out.read_text())
        self.assertEqual(prof.state, "done")
        self.assertEqual(result["microbatches_per_step"], {"clean": 16, "kernels": 16})
        self.assertEqual((result["clean_steps"], result["kernel_steps"]), ([1000, 1016], [1016, 1032]))
        self.assertEqual(result["width"], 8192)
        clean = result["clean"]
        self.assertEqual(clean["gpu_ms"], {"upload": 8.0, "forward": 8.0, "backward": 8.0})  # 16 x 0.5 ms
        self.assertAlmostEqual(sum(clean["host_ms"].values()), clean["wall_ms"], places=6)
        kern = result["kernels"]
        # Per step: 16 microbatches; busy 1.1 + 0.3 ms each (the 100 us gap is idle).
        self.assertAlmostEqual(kern["busy_ms"], 16 * 1.4)
        self.assertNotIn("gpu_idle_ms", clean)
        self.assertAlmostEqual(kern["uncovered_ms"], 40 - 16 * 1.4)
        self.assertEqual(kern["lm_head_ms"], {"dw_gemm": 8.0, "dw_op": 12.8, "dx_gemm": 24.0, "logit_gemm": 32.0,
                                              "row_gather": 1.6, "weighted_ce": 16.0})
        self.assertEqual(set(kern["calls_per_step"].values()), {16})
        self.assertAlmostEqual(kern["host_sync_ms"], 16 * 0.2)
        self.assertEqual(kern["top_kernels_ms"][0][0], "stratified_cplm_ce_fwd_bwd_lut_kernel")
        self.assertAlmostEqual(dict(kern["top_kernels_ms"])["triton_poi_fused_add"], 16 * 0.3)  # numbers dropped
        self.assertTrue(printed and printed[-1].startswith("PROFILE_SUMMARY "))
        summary = json.loads(printed[-1].removeprefix("PROFILE_SUMMARY "))
        self.assertNotIn("idle", summary)
        self.assertAlmostEqual(summary["profiled_uncovered_ms"], 17.6)
        # A trace whose activity exceeds the wall interval cannot measure the gap.
        self.assertIsNone(prof.report(100.0)["kernels"]["uncovered_ms"])

    def test_compare_old_json_uses_profiled_wall_and_counts_dw_once(self):
        def old(wall, traced, busy, head, group):
            return dict(clean_steps=[1000, 1016], kernel_steps=[1016, 1032], microbatches_per_step={},
                        clean=dict(wall_ms=wall, gpu_idle_ms=wall-busy),
                        kernels=dict(wall_ms=traced, busy_ms=busy,
                                     lm_head_ms=dict(zip(profile_nested_464.CALLS, head)),
                                     top_kernels_ms=[["shared", group], [str(group), 90.]]))
        base = old(628.51, 1768.90, 1569.71, [15.54, 17.28, 4.01, 6.31, 7.47, 0.13], 100.)
        cand = old(665.88, 1825.26, 1609.29, [9.93, 9.09, 2.50, 4.05, 4.23, 0.08], 109.)
        table = profile_nested_464.compare(base, cand)
        self.assertRegex(table, r"uncovered.*199\.19\s+215\.97\s+\+16\.78")
        self.assertRegex(table, r"lm_head: sum.*46\.73\s+27\.38\s+-19\.35")
        self.assertNotIn("-941.20", table)
        self.assertRegex(table, r"shared\s+100\.00\s+109\.00\s+\+9\.00")
        self.assertNotIn("90.00", table)  # missing from the other top 30 does not mean zero
        cand["kernels"]["busy_ms"] = 2000.
        self.assertRegex(profile_nested_464.compare(base, cand), r"uncovered.*199\.19\s+-\s+-")

    def test_compare_table(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_windows(14336, Path(d) / "a.json")
            self.run_windows(8192, Path(d) / "b.json")
            run = subprocess.run([sys.executable, str(ROOT / "tools/profile_nested_464.py"), str(Path(d) / "a.json"),
                                  str(Path(d) / "b.json")], capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(run.returncode, 0, run.stderr)
        text = run.stdout
        self.assertIn("control", text)
        self.assertIn("nested8192", text)
        self.assertRegex(text, r"lm_head: weighted CE kernel\s+16\.00\s+16\.00\s+\+0\.00")
        self.assertIn("calls per step (control/candidate, expect 16): logit_gemm=16.0/16.0", text)


class TestWiring(unittest.TestCase):
    SOURCE = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")

    def test_phases_and_hooks(self):
        for snippet in ('with prof.phase("build"):\n                self.sampled.build_rank(',
                        'with prof.phase("upload"):\n                    sampled_loss = self.sampled.microbatch(',
                        'with prof.phase("forward"):\n                    loss = model(',
                        'with prof.phase("backward"):\n                    loss.backward()',
                        "for step in range(total_steps + 1):\n            trainer.profile.before_step(step)",
                        "trainer.profile = NestedProfile.disabled()\n        gc.enable()"):
            self.assertIn(snippet, self.SOURCE)
        # A bad window fails before the warmup, and the profile is armed only for the timed loop.
        self.assertLess(self.SOURCE.index("schedule=schedule)  # a bad RTX_PROFILE_STEPS fails here"),
                        self.SOURCE.index("Compiling model and warming up kernels"))
        self.assertLess(self.SOURCE.index("Compiling model and warming up kernels"),
                        self.SOURCE.index("trainer.profile = NestedProfile(\n"))

    def test_knob(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("RTX_")}
        code = "import track_1_short.portable.config as c; print(repr(c.PROFILE_STEPS))"
        for extra, text in (({}, "''"), ({"RTX_PROFILE_STEPS": "1000:1016"}, "'1000:1016'")):
            run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=dict(env, **extra), capture_output=True,
                                 text=True)
            self.assertIn(text, run.stdout, run.stderr)
