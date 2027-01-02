"""CPU checks for the FP8-overhead investigation (analysis/fp8-overhead-466, docs/fp8-overhead-466.md): the RTX_QKV_IMPL
knob, the direct / cached / bf16 projections on torch stand-ins of the kernels against fp64, the cached path's shape
selection against selected_lt's own tables, the selected_lt audit run against selected_lt.run's real source, the
profiler accounting, the step-bench protocol, the summary's weighting and the trainer wiring. The GPU side:
tests/check_fp8_overhead.py."""
import ast
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
os.environ.setdefault("PORTABLE", "1")
os.environ.pop("RTX_QKV_IMPL", None)

from track_1_short.portable import lt_audit, qkv_impl, step_bench, trace_stats  # noqa: E402
import fp8_overhead_bench as bench  # noqa: E402
import fp8_overhead_summary as summary  # noqa: E402

E4M3_U = 2.0 ** -4
BF16_U = 2.0 ** -8
SELECTED_LT = (ROOT / "track_1_short/perf/kernels/selected_lt.py").read_text(encoding="utf-8")


def lt_tables():
    """selected_lt's choices and long_cfg as the module builds them (dict literals, .update()s, the long pops),
    without importing it (it loads libcublasLt)."""
    choices, long_cfg, v4 = {}, {}, {}
    for node in ast.parse(SELECTED_LT).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("choices", "long_cfg", "_v4_long"):
                {"choices": choices, "long_cfg": long_cfg, "_v4_long": v4}[name].update(ast.literal_eval(node.value))
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            f = node.value.func
            if isinstance(f, ast.Attribute) and f.attr == "update" and isinstance(f.value, ast.Name):
                if f.value.id == "choices":
                    choices.update(ast.literal_eval(node.value.args[0]))
                elif f.value.id == "long_cfg":
                    long_cfg.update(v4 if isinstance(node.value.args[0], ast.Name) else
                                    ast.literal_eval(node.value.args[0]))
        elif isinstance(node, ast.For):
            for k in v4:
                choices.pop(k, None)
    return choices, long_cfg


class Emulated(qkv_impl.EmulatedKernels):
    calls = []


def small(paired, key_offset, seed=0, tokens=24):
    return qkv_impl.make_inputs(heads=4, qk_dim=16, v_dim=16 if key_offset else 32, dim=64, tokens=tokens,
                                paired=paired, key_offset=key_offset, rotary_dim=8, seed=seed)


SHAPES = ((True, False), (False, False), (False, True))   # narrow paired, half-V, wide with the key offset


class TestKnob(unittest.TestCase):
    def test_default_and_values(self):
        self.assertEqual(qkv_impl.parse_impl(None), "orig")
        self.assertEqual(qkv_impl.parse_impl(""), "orig")
        for impl in qkv_impl.IMPLS:
            self.assertEqual(qkv_impl.parse_impl(impl), impl)
        with self.assertRaises(ValueError):
            qkv_impl.parse_impl("fp16")
        self.assertEqual(qkv_impl.IMPL, "orig")          # RTX_QKV_IMPL unset: the original path
        self.assertTrue(qkv_impl.uses_fp8_input())
        self.assertFalse(qkv_impl.uses_fp8_input("bf16"))

    def test_set_impl(self):
        try:
            qkv_impl.set_impl("bf16")
            self.assertEqual(qkv_impl.IMPL, "bf16")
            with self.assertRaises(ValueError):
                qkv_impl.set_impl("x")
        finally:
            qkv_impl.set_impl("orig")


class TestProjections(unittest.TestCase):
    def setUp(self):
        self.saved = qkv_impl.KERNELS
        qkv_impl.KERNELS = Emulated
        Emulated.calls = []

    def tearDown(self):
        qkv_impl.KERNELS = self.saved

    def test_bf16_against_fp64(self):
        for paired, key_offset in SHAPES:
            inp = small(paired, key_offset)
            outs, grads = qkv_impl.run_projection("bf16", inp)
            errs = qkv_impl.accuracy(inp, outs, grads)
            for name in ("q", "k", "v", "dx", "d_qk_weight", "d_v_weight", "d_ssmax_s"):
                self.assertLessEqual(errs[name], 4 * BF16_U, (paired, key_offset, name, errs))
            self.assertLessEqual(errs["d_qkv_scale"], 4 * BF16_U, errs)
            self.assertEqual(Emulated.calls, [])         # no fp8 GEMM on the bf16 path

    def test_fp8_variants_against_fp64(self):
        for paired, key_offset in SHAPES:
            inp = small(paired, key_offset, seed=1)
            results = {}
            for impl in ("direct", "cached"):
                outs, grads = qkv_impl.run_projection(impl, inp)
                errs = qkv_impl.accuracy(inp, outs, grads)
                for name in ("q", "k", "v", "dx", "d_qk_weight", "d_v_weight"):
                    self.assertLessEqual(errs[name], 3 * E4M3_U, (impl, paired, key_offset, name, errs))
                results[impl] = (outs, grads)
            # direct and cached are the same arithmetic (only the GEMM's spelling differs)
            for a, b in zip(results["direct"][0], results["cached"][0]):
                self.assertTrue(torch.equal(a, b))
            for name in qkv_impl.GRAD_NAMES:
                self.assertTrue(torch.equal(results["direct"][1][name], results["cached"][1][name]), name)

    def test_gemm_calls_per_projection(self):
        for (paired, key_offset), per in zip(SHAPES, (4, 3, 3)):
            Emulated.calls = []
            qkv_impl.run_projection("direct", small(paired, key_offset))
            self.assertEqual(len(Emulated.calls), per)   # paired: QK and V forward GEMMs; then dW and dX
            self.assertEqual([c[4] for c in Emulated.calls], [True] * (per - 2) + [False, False])

    def test_bf16_grad_cast_is_the_fp8_kernels_input(self):
        """Emulated: the fp8 backward is the bf16 backward's gradient cast to e4m3 (qkv_impl_gpu's kernels are
        checked the same way, byte for byte, on the GPU)."""
        inp = small(False, True)
        T = inp["tokens"]
        qk = torch.randn(T, 8, 16, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
        args = (*inp["grads"], qk, inp["factor1"], inp["factor2"])
        tail = (4, 16, False, True, 8, inp["log_n"], inp["ssmax_s"].detach())
        g16, dss16 = Emulated.fused_backward_bf16(*args, *tail)
        row, col, dss = Emulated.fused_backward_fp8(*args, inp["grad_scale"], *tail)
        self.assertTrue(torch.equal((g16.float() / inp["grad_scale"]).to(torch.float8_e4m3fn).view(torch.uint8),
                                    row.view(torch.uint8)))
        self.assertTrue(torch.equal(row.T.contiguous().view(torch.uint8), col.view(torch.uint8)))
        self.assertTrue(torch.equal(dss16, dss))


class TestCachedShapes(unittest.TestCase):
    """Which QKV GEMMs selected_lt plans on the port (and so which ones the cached op can keep a plan for)."""

    def tuned(self, m, n, k, fast):
        choices, long_cfg = lt_tables()
        a = torch.empty(m, k, dtype=torch.float8_e4m3fn, device="meta")
        b = torch.empty(n, k, dtype=torch.float8_e4m3fn, device="meta").T
        return qkv_impl.lt_tuned(a, b, fast, choices, long_cfg, Emulated.codes)

    def test_port_inventory(self):
        got = {}
        for group in bench.layer_groups():
            for T in bench.TOKENS:
                for label, m, n, k, fast, _ in bench.gemm_specs(group, T):
                    got[(group["name"], T, label)] = self.tuned(m, n, k, fast)
        self.assertEqual({key for key, v in got.items() if v},
                         {("narrow", 16384, "fwd_qk"), ("narrow", 16384, "fwd_v"), ("half_v", 16384, "fwd"),
                          ("wide", 16384, "fwd"), ("half_v", 16384, "dW")})
        self.assertEqual(len(got), 30)

    def test_layout_rule(self):
        choices, long_cfg = lt_tables()
        a = torch.empty(16384, 512, dtype=torch.float8_e4m3fn, device="meta")
        w = torch.empty(768, 512, dtype=torch.float8_e4m3fn, device="meta")
        self.assertTrue(qkv_impl.lt_tuned(a, w.T, True, choices, long_cfg, Emulated.codes))
        self.assertFalse(qkv_impl.lt_tuned(a, w.T, False, choices, long_cfg, Emulated.codes))   # fast is in the key
        self.assertFalse(qkv_impl.lt_tuned(a.T.contiguous().T, w.T, True, choices, long_cfg, Emulated.codes))

    def test_emulated_path_selection(self):
        saved = qkv_impl.KERNELS
        qkv_impl.KERNELS = Emulated
        try:
            inp = small(False, False)
            Emulated.calls = []
            Emulated.choices = {(24, 256, 64, 28, 28, 14, 1): 0}
            qkv_impl.run_projection("cached", inp)
            self.assertEqual([c[1] for c in Emulated.calls], ["cached_lt", "scaled_mm", "scaled_mm"])
            Emulated.calls = []
            qkv_impl.run_projection("direct", inp)
            self.assertEqual({c[1] for c in Emulated.calls}, {"scaled_mm"})
        finally:
            Emulated.choices = {}
            qkv_impl.KERNELS = saved


def fake_selected_lt(choices, valid_ids, long_cfg=None):
    """A module with selected_lt.run's real source and fakes for its cuBLASLt calls."""
    fn = next(n for n in ast.parse(SELECTED_LT).body if isinstance(n, ast.FunctionDef) and n.name == "run")
    mod = types.ModuleType("fake_selected_lt")
    mod.launched = []

    def plan(handle, work, a, b, sa, sb, out, fast, limit=96, expand=None):
        def launch(j):
            mod.launched.append(j)
            out.copy_(torch.zeros_like(out))
        return launch, list(valid_ids), lambda: None

    types_ = {28: torch.float8_e4m3fn, 29: torch.float8_e5m2, 14: torch.bfloat16, 0: torch.float32}
    mod.__dict__.update(torch=torch, plan=plan, init=lambda name, *a: object(), choices=choices,
                        long_cfg=long_cfg or {}, verified={}, long_verified=set(), handle=None, workspace=None,
                        types=types_, codes={v: k for k, v in types_.items()})
    exec(compile(ast.Module([fn], []), "selected_lt.run", "exec"), mod.__dict__)
    return mod


def scaled_mm_zero(a, b, scale_a, scale_b, use_fast_accum, out_dtype, out=None):
    result = torch.zeros(a.size(0), b.size(1), dtype=out_dtype)
    if out is not None:
        out.copy_(result)
        return out
    return result


class TestLtAudit(unittest.TestCase):
    def setUp(self):
        self.p1 = mock.patch.object(torch, "_scaled_mm", scaled_mm_zero)
        self.p2 = mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False)
        self.p1.start()
        self.p2.start()
        self.a = torch.empty(16, 8, dtype=torch.float8_e4m3fn)
        self.b = torch.empty(4, 8, dtype=torch.float8_e4m3fn).T
        self.s = torch.ones(1)

    def tearDown(self):
        self.p1.stop()
        self.p2.stop()

    def call(self, lt, n=1, fast=True):
        for _ in range(n):
            lt.run(self.a, self.b, self.s, self.s, fast, 14)

    def test_paths_and_restore(self):
        key = (16, 4, 8, 28, 28, 14, 1)
        lt = fake_selected_lt({key: 3}, valid_ids=[0, 3])
        real_run, real_plan = lt.run, lt.plan
        audit = lt_audit.LtAudit(lt)
        audit.install()
        audit.audit = True
        self.call(lt, 3)
        self.call(lt, 2, fast=False)                      # untuned: not in the table
        rows = {(tuple(r["shape"]), r["path"]): r for r in audit.report()["run"]}
        self.assertEqual(rows[(key, "planned_first")]["calls"], 1)
        self.assertEqual(rows[(key, "planned")]["calls"], 2)
        self.assertEqual(rows[((16, 4, 8, 28, 28, 14, 0), "untuned")]["calls"], 2)
        self.assertEqual(lt.launched, [3, 3, 3])
        plans = audit.report()["plan"]
        self.assertEqual([(p["caller"], p["calls"], p["launched"]) for p in plans], [("run", 3, True)])
        audit.uninstall()
        self.assertIs(lt.run, real_run)
        self.assertIs(lt.plan, real_plan)

    def test_missing_and_rejected(self):
        key = (16, 4, 8, 28, 28, 14, 1)
        lt = fake_selected_lt({key: 5}, valid_ids=[0, 1])
        audit = lt_audit.LtAudit(lt)
        audit.install()
        audit.audit = True
        self.call(lt, 2)
        self.assertEqual({r["path"] for r in audit.report()["run"]}, {"missing"})
        self.assertEqual(lt.launched, [])
        lt2 = fake_selected_lt({key: 0}, valid_ids=[0])
        lt2.verified[(key, self.a.data_ptr() % 256, self.b.data_ptr() % 256, self.s.data_ptr() % 16,
                      self.s.data_ptr() % 16)] = False
        audit2 = lt_audit.LtAudit(lt2)
        audit2.install()
        audit2.audit = True
        self.call(lt2)
        self.assertEqual([r["path"] for r in audit2.report()["run"]], ["rejected"])

    def test_noplan_skips_planning(self):
        key = (16, 4, 8, 28, 28, 14, 1)
        lt = fake_selected_lt({key: 0}, valid_ids=[0])
        audit = lt_audit.LtAudit(lt)
        audit.install()
        audit.noplan = True
        self.call(lt, 3)
        self.assertEqual(lt.launched, [])
        audit.uninstall()
        self.call(lt)
        self.assertEqual(lt.launched, [0])

    def test_site_rule(self):
        rule = summary.site_rule()
        self.assertEqual(lt_audit.site_of((20480, 768, 512), **rule), "qkv")
        self.assertEqual(lt_audit.site_of((1536, 512, 24576), **rule), "qkv")
        self.assertEqual(lt_audit.site_of((24576, 512, 1024), **rule), "qkv")
        self.assertEqual(lt_audit.site_of((16384, 512, 2048), **rule), "mlp")
        self.assertEqual(lt_audit.site_of((16384, 50304, 512), **rule), "lm_head")


class TestTraceStats(unittest.TestCase):
    def test_union(self):
        self.assertEqual(trace_stats.union_us([(0, 10), (5, 15), (20, 30), (25, 26)]), 25)
        self.assertEqual(trace_stats.union_us([]), 0)

    def test_no_double_counting(self):
        events = [
            {"ph": "X", "cat": "gpu_user_annotation", "name": "CompiledFunction", "ts": 0, "dur": 100},
            {"ph": "X", "cat": "kernel", "name": "triton_poi_fused_0", "ts": 10, "dur": 30},
            {"ph": "X", "cat": "kernel", "name": "sm120_xmma_gemm", "ts": 20, "dur": 30},
            {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoD", "ts": 80, "dur": 5},
            {"ph": "X", "cat": "cpu_op", "name": "nanogpt::selected_lt", "ts": 0, "dur": 50, "tid": 1},
            {"ph": "X", "cat": "cpu_op", "name": "nanogpt::selected_lt", "ts": 5, "dur": 10, "tid": 1},
            {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 60, "dur": 10, "tid": 1},
        ]
        stats = trace_stats.summarize_events(events, window=(0, 100))
        self.assertEqual(stats["busy_us"], 45)            # [10, 50) and [80, 85); the annotation is not a kernel
        self.assertEqual(stats["kernels"], 2)
        self.assertAlmostEqual(stats["idle_frac"], 0.55)
        self.assertEqual(stats["by_kind"]["gemm"]["count"], 1)
        self.assertEqual(stats["cpu_ops"]["nanogpt::selected_lt"], {"calls": 1, "us": 50})

    def test_idle_in_range_with_overlap_beyond_window(self):
        events = [{"ph": "X", "cat": "kernel", "name": "k", "ts": t, "dur": 50} for t in (0, 10, 20, 90)]
        stats = trace_stats.summarize_events(events, window=(5, 60), iterations=1)
        self.assertEqual(stats["busy_us"], 55)
        self.assertGreaterEqual(stats["idle_frac"], 0.0)
        self.assertLessEqual(stats["idle_frac"], 1.0)

    def test_window_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.json"
            path.write_text(json.dumps({"traceEvents": [{"ph": "X", "cat": "user_annotation", "name": "fp8ovh_window",
                                                         "ts": 3, "dur": 7}]}))
            self.assertEqual(trace_stats.window_of(trace_stats.load_trace(path), "fp8ovh_window"), (3, 10))


WORKLOADS_CODE = r"""
import json, os, sys
from unittest import mock
sys.path[:0] = [sys.argv[1], sys.argv[1] + '/tools']
for m in ('triton', 'triton.language', 'triton.runtime', 'triton.language.extra', 'triton.language.extra.cuda',
          'triton.tools', 'triton.tools.tensor_descriptor'):
    sys.modules[m] = mock.MagicMock()   # the schedule code imports kernel modules; nothing here launches one
import fp8_overhead_bench as b
for k, v in b.launcher_env().items():
    os.environ.setdefault(k, v)
import torch
from track_1_short.config import LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, WS_POST_YARN_EXT, Hyperparameters
FP8_EXACT_SCALE_CALLS = int(b.gpt_constants()["FP8_EXACT_SCALE_CALLS"])   # gpt.py loads libcublasLt at import
from track_1_short.ngram_table import is_update_step
from track_1_short.sampled_softmax import candidate_count_at
from track_1_short.schedule import TrainingSchedule
from track_1_short.stratified_softmax import stratified_counts
from track_1_short.portable import step_bench
args = Hyperparameters()
sch = TrainingSchedule(TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations,
                       device=torch.device('cpu'), cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE,
                       ws_post_yarn_ext=WS_POST_YARN_EXT)
record = [candidate_count_at(sch, s) for s in range(sch.total_steps + 1)]
counts = stratified_counts(record)      # as portable/sampled.py builds them
stratified = {s for s, (rc, c) in enumerate(zip(record, counts)) if rc != c}
classes = step_bench.workloads(sch.total_steps, [tuple(x) for x in sch.boundaries], counts, stratified,
                               lambda s: s % 2 == 1, is_update_step, sch.split_step, sch.window_sizes,
                               FP8_EXACT_SCALE_CALLS)
print(json.dumps({'classes': classes, 'split': sch.split_step, 'exact': FP8_EXACT_SCALE_CALLS,
                  'boundaries': sch.boundaries, 'stratified': sorted(stratified),
                  'events': [s for s in range(sch.total_steps) if is_update_step(s)]}))
"""


def schedule_workloads():
    """step_bench.workloads on the real schedule at run_rtx.sh's settings (a fresh process, as test_schedule)."""
    import subprocess
    env = {k: v for k, v in os.environ.items() if k not in bench.launcher_env() and not k.startswith("RTX_")}
    out = subprocess.run([sys.executable, "-c", WORKLOADS_CODE, str(ROOT)], env=env, capture_output=True, text=True,
                         check=True).stdout.strip().splitlines()[-1]
    return json.loads(out)


class TestStepBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = schedule_workloads()

    def test_settings(self):
        cfg = step_bench.settings({})
        self.assertEqual(cfg["arms"], step_bench.ARMS)
        self.assertEqual((cfg["rounds"], cfg["prime"], cfg["classes"]), (5, 24, "all"))
        self.assertEqual(step_bench.settings({"RTX_STEP_BENCH_ARMS": "orig,bf16"})["arms"], ("orig", "bf16"))
        for bad in ("bf16,orig", "orig,orig", "orig,fp16", ""):
            with self.assertRaises(ValueError):
                step_bench.settings({"RTX_STEP_BENCH_ARMS": bad})
        for env in ({"RTX_STEP_BENCH_ROUNDS": "1"}, {"RTX_STEP_BENCH_PRIME": "0"}, {"RTX_STEP_BENCH_CLASSES": "some"},
                    {"RTX_STEP_BENCH_BLOCK": "4"}):
            with self.assertRaises(ValueError):
                step_bench.settings(env)
        self.assertFalse(step_bench.ENABLED)
        self.assertEqual(step_bench.arm_impl("noplan"), "orig")

    def test_every_step_in_one_class(self):
        classes = self.w["classes"]
        steps = sorted(s for c in classes for s in c["steps"])
        self.assertEqual(steps, list(range(1463)))
        self.assertEqual(sum(c["count"] for c in classes), 1463)
        self.assertEqual(len(classes), 39)
        for c in classes:
            self.assertIn(c["rep"], c["steps"])
            self.assertEqual(c["rep"], c["steps"][len(c["steps"]) // 2])
        self.assertEqual([c["rep"] for c in classes], sorted(c["rep"] for c in classes))

    def test_workloads_the_old_blocks_missed(self):
        """The review's findings: the stratified steps (181 in stage 2), table events in stages 2 and 3, the untied
        final stage and the fp8 bootstrap each have their own classes, weighted by their real step counts."""
        classes, stratified, events = self.w["classes"], set(self.w["stratified"]), set(self.w["events"])
        by = lambda **kw: [c for c in classes if all(c["key"][k] == v for k, v in kw.items())]  # noqa: E731
        self.assertEqual(sum(c["count"] for c in by(stratified=True)), len(stratified))
        self.assertEqual(sum(c["count"] for c in by(stratified=True, stage=2)), 181)
        self.assertEqual(sum(c["count"] for c in by(table_event=True)), len(events))
        for stage in (2, 3):
            self.assertGreater(sum(c["count"] for c in by(table_event=True, stage=stage)), 0)
        split = self.w["split"]
        self.assertEqual(sum(c["count"] for c in by(untied=True)), 1462 - split)
        self.assertEqual(sum(c["count"] for c in by(bootstrap=True)), self.w["exact"] - 1)
        for c in classes:
            k = c["key"]
            for s in c["steps"]:
                self.assertEqual(k["adam"], s % 2 == 1)
                self.assertEqual(k["table_event"], s in events)
                self.assertEqual(k["stratified"], s in stratified)
                self.assertEqual(k["untied"], s > split)

    def test_chains_reach_the_real_state(self):
        classes, split, exact = self.w["classes"], self.w["split"], self.w["exact"]
        plan = step_bench.chains(classes, 24, split, exact)
        by_id = {c["id"]: c for c in classes}
        self.assertEqual(len(plan), 39)
        for link in plan:
            c = by_id[link["id"]]
            self.assertLessEqual(link["start"], link["rep"])
            self.assertLessEqual(link["rep"] - link["start"], 24)
            if c["key"]["bootstrap"]:
                self.assertEqual(link["origin"], 0)
            else:
                self.assertGreaterEqual(link["rep"] - link["origin"] + 1, exact)   # delayed scaling
            if c["key"]["untied"]:
                self.assertLessEqual(link["origin"], split)                       # the split step ran
        self.assertLess(sum(link["rep"] - link["start"] for link in plan), 39 * 24)   # chains are shared
        with self.assertRaises(ValueError):
            step_bench.chains(classes, 8, split, exact)       # too short for the delayed-scaling regime
        last = [c for c in classes if c["key"]["untied"]]
        with self.assertRaises(ValueError):
            step_bench.chains(last, 5, split, 4)              # rep - 5 is past the split step: no untie

    def test_per_stage_subset(self):
        sub = step_bench.per_stage(self.w["classes"])
        self.assertEqual([c["key"]["stage"] for c in sub], [0, 1, 2, 3, 4])
        step_bench.chains(sub, 24, self.w["split"], self.w["exact"])

    def test_per_run_seconds(self):
        classes = [{"id": 0, "count": 10}, {"id": 1, "count": 5}]
        self.assertEqual(step_bench.per_run_seconds(classes, {0: 100.0, 1: 200.0}, 15), (2.0, 1.0, 2.0))
        self.assertEqual(step_bench.per_run_seconds(classes, {0: 100.0}, 15), (None, 10 / 15, 1.0))

    def test_compare(self):
        orig = [[1.0, 2.0, 3.0], [1.0, 2.0, 3.5], [1.0, 2.0, 2.5]]
        v = step_bench.compare(orig, [[1.0, 2.0, 3.2], [1.0, 2.0, 3.0]])
        self.assertEqual((v["status"], v["testable"]), ("pass", 2))
        self.assertEqual([c["testable"] for c in v["components"]], [True, True, False])
        self.assertEqual(step_bench.compare(orig, [[1.0, 2.0000001, 3.0]])["status"], "fail")   # bitwise component
        # inside orig's noise band (3 x its range of 1.0 beyond min/max) / far outside it
        self.assertEqual(step_bench.compare(orig, [[1.0, 2.0, 6.4]])["status"], "pass")
        self.assertEqual(step_bench.compare(orig, [[1.0, 2.0, 9.0]])["status"], "fail")
        # nothing orig reproduces: no bitwise statement, never a pass; a dramatic difference still fails
        noisy = [[1.0], [1.5]]
        self.assertEqual(step_bench.compare(noisy, [[1.2]])["status"], "inconclusive")
        self.assertEqual(step_bench.compare(noisy, [[9.0]])["status"], "fail")
        self.assertEqual(step_bench.compare(orig, [[float("nan"), 2.0, 3.0]])["status"], "fail")

    def test_arm_verdict(self):
        mk = lambda *s: {i: {"status": x} for i, x in enumerate(s)}  # noqa: E731
        self.assertEqual(step_bench.arm_verdict(mk("pass", "pass"))["status"], "pass")
        self.assertEqual(step_bench.arm_verdict(mk("pass", "inconclusive"))["status"], "inconclusive")
        self.assertEqual(step_bench.arm_verdict(mk("pass", "fail", "inconclusive")),
                         {"status": "fail", "pass": 1, "inconclusive": 1, "fail": 1})


class FakeState:
    """A repo object for the walker (it walks track_1_short.* instances only)."""


FakeState.__module__ = "track_1_short.fake"


class FakeSlots:
    __slots__ = ("a", "b")


FakeSlots.__module__ = "track_1_short.fake"


class TestSnapshot(unittest.TestCase):
    def make(self):
        import numpy as np
        m = torch.nn.Linear(4, 3)
        m.register_buffer("count", torch.zeros(2), persistent=False)
        st = FakeState()
        st.model = m
        st.flat = torch.arange(12, dtype=torch.float32)
        st.view = st.flat[4:8]                      # a view into the same storage
        st.n = 3
        st.hist = [1, 2]
        st.cache = {"k": torch.ones(2)}
        st.seen = {m.weight}
        st.arr = np.arange(5)
        st.gen = np.random.default_rng(0)
        st.tgen = torch.Generator().manual_seed(1)
        st.slots = FakeSlots()
        st.slots.a, st.slots.b = 7, torch.full((2,), 5.0)
        return st

    def test_round_trip(self):
        from track_1_short.portable.state_snapshot import Snapshot
        st = self.make()
        w0, b0 = st.model.weight.detach().clone(), st.model.bias.detach().clone()
        draw0, tdraw0 = st.gen.random(), torch.rand(1, generator=st.tgen)
        st.gen = st.gen   # the state after one draw is what gets captured below
        snap = Snapshot([st], pin=False).capture()
        import numpy as np
        import random
        gen_next, tgen_next, rng_next = st.gen.random(), torch.rand(1, generator=st.tgen), torch.rand(1)
        np_next, py_next = np.random.random(), random.random()
        with torch.no_grad():
            st.model.weight.add_(1.0)
            st.view.fill_(-1.0)
            st.model.count += 4
        old_cache = st.cache["k"]
        st.cache["k"] = torch.zeros(2)
        st.cache["new"] = 1
        st.n = 99
        st.hist.append(3)
        st.seen.clear()
        st.arr[:] = 0
        st.slots.a = 0
        st.slots.b.fill_(0)
        st.model.weight.grad = torch.ones_like(st.model.weight)
        snap.restore()
        self.assertTrue(torch.equal(st.model.weight, w0 + 0))
        self.assertTrue(torch.equal(st.model.bias, b0))
        self.assertTrue(torch.equal(st.flat, torch.arange(12, dtype=torch.float32)))
        self.assertTrue(torch.equal(st.model.count, torch.zeros(2)))
        self.assertIs(st.cache["k"], old_cache)
        self.assertEqual(st.cache["new"], 1)        # keys added after the snapshot are kept
        self.assertEqual((st.n, st.hist, st.slots.a), (3, [1, 2], 7))
        self.assertEqual(st.seen, {st.model.weight})
        self.assertEqual(list(st.arr), [0, 1, 2, 3, 4])
        self.assertTrue(torch.equal(st.slots.b, torch.full((2,), 5.0)))
        self.assertIsNone(st.model.weight.grad)
        self.assertEqual(st.gen.random(), gen_next)
        self.assertTrue(torch.equal(torch.rand(1, generator=st.tgen), tgen_next))
        self.assertTrue(torch.equal(torch.rand(1), rng_next))
        self.assertEqual((np.random.random(), random.random()), (np_next, py_next))
        self.assertGreater(snap.nbytes, 0)
        del draw0, tdraw0

    def test_resized_storage_fails(self):
        from track_1_short.portable.state_snapshot import Snapshot
        st = self.make()
        snap = Snapshot([st], pin=False).capture()
        st.flat.untyped_storage().resize_(4)
        with self.assertRaises(RuntimeError):
            snap.restore()

    def test_fingerprint(self):
        from track_1_short.portable.state_snapshot import fingerprint
        a = [torch.tensor([1.0, 2.0], dtype=torch.bfloat16), torch.tensor([3.0])]
        self.assertEqual(fingerprint(a, (torch.tensor([2.0, 2.0]),)), [6.0, 14.0, 4.0, 8.0])
        self.assertEqual(fingerprint([]), [0.0, 0.0, 0.0, 0.0])


class TestSsmaxVerdict(unittest.TestCase):
    """The bf16 fused backward's SSMax slope gradient is judged by the shared-QK study's bounds (the review of
    9649fba: offline SM120 builds of the two kernels reduce in different orders, so bit equality is not expected)."""

    def setUp(self):
        self.inp = small(False, False, seed=4)
        T = self.inp["tokens"]
        g = torch.Generator().manual_seed(5)
        self.qk = torch.randn(T, 8, 16, generator=g).to(torch.bfloat16)
        self.args = (self.qk, self.inp["grads"][0], self.inp["factor1"], self.inp["factor2"], 4, 8, False, False,
                     self.inp["log_n"], self.inp["ssmax_s"])

    def test_reference_matches_autograd(self):
        exact, magnitude = qkv_impl.ssmax_grad_reference(*self.args)
        _, dss = qkv_impl._norm_rope_backward_torch(self.qk, self.inp["grads"][0], self.inp["grads"][1],
                                                    self.inp["factor1"], self.inp["factor2"], 4, False, False, 8,
                                                    self.inp["log_n"], self.inp["ssmax_s"])
        ok, stats = qkv_impl.ssmax_grad_verdict(dss, dss.clone(), exact, magnitude, self.inp["tokens"], 16)
        self.assertTrue(ok and stats["bitwise"])
        ok, stats = qkv_impl.ssmax_grad_verdict(dss, exact.float(), exact, magnitude, self.inp["tokens"], 16)
        self.assertTrue(ok, stats)                  # fp32 autograd vs its fp64 value: inside both bounds
        self.assertTrue((magnitude > 0).all())

    def test_bounds(self):
        exact, magnitude = qkv_impl.ssmax_grad_reference(*self.args)
        T = self.inp["tokens"]
        depth = math.ceil(math.log2(T)) + math.ceil(math.log2(16))
        orig = exact.float()
        reordered = (exact + (depth + 2) * qkv_impl.U32 * magnitude).float()     # half the order bound
        ok, stats = qkv_impl.ssmax_grad_verdict(reordered, orig, exact, magnitude, T, 16)
        self.assertTrue(ok, stats)
        self.assertFalse(stats["bitwise"])
        off = (exact + 100 * (depth + 16) * qkv_impl.U32 * magnitude).float()   # 100x the accuracy bound
        self.assertFalse(qkv_impl.ssmax_grad_verdict(off, orig, exact, magnitude, T, 16)[0])

    def test_check_uses_the_verdict(self):
        src = (ROOT / "tests/check_fp8_overhead.py").read_text(encoding="utf-8")
        self.assertIn("qkv_impl.ssmax_grad_verdict(dss16, dss, exact, magnitude, T, group[\"qk_dim\"])", src)
        self.assertNotIn('"dss": same(dss16, dss)', src)


class TestBenchAndSummary(unittest.TestCase):
    def test_shapes_from_repo(self):
        groups = {g["name"]: g for g in bench.layer_groups()}
        self.assertEqual(groups["narrow"]["layers"], (0, 2, 5))
        self.assertTrue(groups["narrow"]["paired"] and not groups["narrow"]["key_offset"])
        self.assertEqual((groups["half_v"]["qk_dim"], groups["half_v"]["v_dim"]), (64, 64))
        self.assertTrue(groups["wide"]["key_offset"])
        self.assertEqual(bench.x_reusers(), (10,))
        self.assertEqual(bench.expected_cases(False), 36)
        self.assertEqual(bench.expected_cases(True), 12)

    def test_schedule(self):
        """At run_rtx.sh's settings (a fresh process: the config modules read the environment at import, and other
        test modules set theirs)."""
        import subprocess
        env = {k: v for k, v in os.environ.items() if k not in bench.launcher_env() and not k.startswith("RTX_")}
        code = ("import sys, json; sys.path[:0] = [sys.argv[1], sys.argv[1] + '/tools']; import fp8_overhead_bench as b; "
                "c, s, bd = b.schedule(); print(json.dumps([{str(k): v for k, v in c.items()}, s, bd]))")
        out = subprocess.run([sys.executable, "-c", code, str(ROOT)], env=env, capture_output=True, text=True,
                             check=True).stdout.strip().splitlines()[-1]
        counts, steps, boundaries = json.loads(out)
        self.assertEqual(counts, {"16384": 10720, "20480": 576, "24576": 8704})
        self.assertEqual(steps, 1463)
        self.assertEqual(boundaries[-1][1], 1463)

    def synthetic(self):
        groups = bench.layer_groups()
        cases = []
        for g in groups:
            for T in (16384, 20480, 24576):
                for impl, ms in (("orig", 2.0), ("bf16", 1.0)):
                    m = {"median": ms}
                    cases.append({"group": g["name"], "tokens": T, "impl": impl, "graph": m, "compiled": m,
                                  "split_compiled": {"host_fwd": 0.1, "host_bwd": 0.1}, "peak_mib": 10.0})
        return {"microbatches": {"16384": 10, "20480": 1, "24576": 5}, "x_reusers": [10], "groups": groups,
                "cases": cases, "x_quant": {str(T): {"graph": 0.5, "compiled": 0.5, "eager": 0.5}
                                            for T in (16384, 20480, 24576)}}

    def test_weighting(self):
        data = self.synthetic()
        # 7 layers x 16 microbatches x ms, minus layer 10's reused x quantize on the fp8 path
        self.assertAlmostEqual(summary.per_run_seconds(data, "orig", "graph"), (7 * 16 * 2.0 - 16 * 0.5) / 1000)
        self.assertAlmostEqual(summary.per_run_seconds(data, "bf16", "graph"), 7 * 16 * 1.0 / 1000)
        data["cases"].pop()
        self.assertIsNone(summary.per_run_seconds(data, "bf16", "graph"))   # missing, never filled in

    def test_markdown_runs(self):
        data = summary.build(self.synthetic() | {"gemms": [], "peaks": {}, "failures": []}, None, None)
        self.assertIn("| orig |", summary.markdown(data))

    def step_json(self, complete=True):
        key = {"stage": 0, "P": 6144, "stratified": False, "adam": True, "table_event": True, "untied": False,
               "windows": [1, 3], "bootstrap": False}
        classes = [{"id": 0, "count": 10, "rep": 5, "key": key, "steps": list(range(10))},
                   {"id": 1, "count": 5, "rep": 12, "key": key | {"adam": False}, "steps": list(range(10, 15))}]
        ms = {"0": {"median": 100.0, "cv": 0.01}, "1": {"median": 200.0, "cv": 0.02}}
        if not complete:
            ms.pop("1")
        arm = lambda s, **kw: {"ms_summary": ms, "seconds_per_run": s if complete else None,  # noqa: E731
                               "coverage": 1.0 if complete else 10 / 15, "covered_seconds": s, "peak_gib": 9.0, **kw}
        verdict = {"status": "inconclusive", "pass": 1, "inconclusive": 1, "fail": 0}
        return {"classes": classes, "failures": [], "refresh": {}, "profiles": {}, "snapshot_gib": 3.0,
                "fidelity": {"0": {"status": "pass"}, "1": {"status": "pass"}},
                "fidelity_verdict": {"status": "pass", "pass": 2, "inconclusive": 0, "fail": 0},
                "audit_per_step": {"0": {"run": [{"shape": [16384, 768, 512], "path": "planned", "calls": 3,
                                                  "host_us": 10.0, "plan_us": 8.0}], "plan": []}},
                "arms": {"orig": arm(2.0), "direct": arm(1.9, saved_s=0.1, covered_saved_s=0.1, verdict=verdict,
                                                         verification={"0": {"status": "pass"},
                                                                       "1": {"status": "inconclusive"}})}}

    def test_step_summary(self):
        data = summary.build(None, self.step_json(), None)
        self.assertEqual(data["audit_per_run"]["qkv/planned"]["calls"], 30)   # 3 per step x the class's 10 steps
        md = summary.markdown(data)
        self.assertIn("steps vs orig: inconclusive (1 pass, 1 inconclusive, 0 fail)", md)
        self.assertIn("| 0 | 10 | 5 | 0 | 6144 |", md)
        self.assertIn("step +0.10", md)
        part = summary.markdown(summary.build(None, self.step_json(complete=False), None))
        self.assertIn("partial: 2.00 over 67% of steps", part)
        self.assertNotIn("step +", part.split("## Training steps")[0].replace("step (covered classes) +", ""))


class TestWiring(unittest.TestCase):
    ATTENTION = (ROOT / "track_1_short/model/attention.py").read_text(encoding="utf-8")
    GPT = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
    TRAIN = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")

    def test_original_branch_verbatim(self):
        original = '''            weight_f8, weight_f8_t, weight_scale, x_scale, grad_scale, x_f8, x_f8_t = qkv_fp8
            q, k, v = PackedFP8QKV(
                x, qk_w.type_as(x), v_w.type_as(x),
                weight_f8, weight_f8_t, weight_scale, sa_lambdas[0],
                x_scale, grad_scale,
                yarn.factor1[:T], yarn.factor2[:T], H,
                self.paired, key_offset, Yarn.ROTARY_DIM, x_f8, x_f8_t,
                attn_args.log_n, attn_args.ssmax_s,
            )
            if batched:
                q, k, v = q[None], k[None], v[None]
        else:'''
        self.assertEqual(self.ATTENTION.count(original), 1)
        self.assertIn('if qkv_fp8 is not None and qkv_impl.IMPL != "orig":', self.ATTENTION)
        self.assertLess(self.ATTENTION.index('qkv_impl.IMPL != "orig"'), self.ATTENTION.index(original))
        self.assertIn("from track_1_short.portable import qkv_impl, qkv_impl_gpu", self.ATTENTION)

    def test_project_matches_the_original_call(self):
        """qkv_impl.project's orig branch passes PackedFP8QKV's arguments in attention.py's order."""
        seen = {}

        class K:
            @staticmethod
            def PackedFP8QKV(*args):
                seen["args"] = args
                return None, None, None
        saved = qkv_impl.KERNELS
        qkv_impl.KERNELS = K
        try:
            names = ["x", "qk", "v", "wf8", "wf8t", "ws", "sa", "xs", "gs", "f1", "f2", "H", "paired", "ko", "rot",
                     "xf8", "xf8t", "logn", "ss"]
            qkv_impl.project("orig", "x", "qk", "v", "sa", ("wf8", "wf8t", "ws", "xs", "gs", "xf8", "xf8t"), "f1", "f2",
                             "H", "paired", "ko", "rot", "logn", "ss")
        finally:
            qkv_impl.KERNELS = saved
        self.assertEqual(list(seen["args"]), names)

    def test_gpt_and_trainer(self):
        self.assertIn("if use_fp8 and portable_qkv_impl.uses_fp8_input():", self.GPT)
        self.assertIn("qkv_fp8 = ()  # RTX_QKV_IMPL=bf16", self.GPT)
        self.assertIn("if qkv_impl.uses_fp8_input():  # RTX_QKV_IMPL=bf16 reads no attention fp8 cache\n"
                      "            um.quantize_attn_fp8()", self.TRAIN)
        self.assertIn('print0(f"QKV_IMPL impl={qkv_impl.IMPL} step_bench={int(step_bench.ENABLED)}"', self.TRAIN)

    def test_step_reset_is_the_trial_reset(self):
        """reset_state's statements appear, in order, in the trial loop's reset (the seed re-init aside)."""
        tree = ast.parse(self.TRAIN)
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        reset = next(n for n in ast.walk(main) if isinstance(n, ast.FunctionDef) and n.name == "reset_state")
        mine = [ast.unparse(s) for s in reset.body]
        loop = next(n for n in main.body if isinstance(n, ast.For) and ast.unparse(n.target) == "rates")
        trial = [ast.unparse(s) for s in loop.body]
        position = -1
        for stmt in mine:
            self.assertIn(stmt, trial, stmt)
            self.assertGreater(trial.index(stmt), position, stmt)
            position = trial.index(stmt)
        self.assertEqual(len(mine), 16)


if __name__ == "__main__":
    unittest.main()
