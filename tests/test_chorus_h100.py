"""CPU checks of Chorus on #422 for 8xH100 (experiment/chorus-h100): track_1_short/chorus.py (proj and fp8 reads),
the CHORUS knob (config.py), its wiring in model/gpt.py, training.py and train_gpt.py, and the record folder's kit.

No GPU, no triton: chorus.py is pure torch (its fp8 GEMM is emulated in fp32 on the CPU); the wiring is checked in
the sources; _scaled_mm itself is checked on the node (records/.../gpu_check.py).

    python -m unittest discover -s tests -p 'test_chorus_h100.py' -v
"""
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from track_1_short import chorus  # noqa: E402

KIT = ROOT / "records/track_1_short/2026-12-28_ChorusOn422"
POOL = "records/track_1_short/2026-12-28_ChorusOn422/run_pool.sh"  # relative: bash on Windows reads no C:\ paths
BASH = shutil.which("bash")  # full path: on Windows a bare "bash" can start WSL
H, HD, DIM = 6, 128, 768
V_DIMS = (128, 64)  # layers 2 and 8


def stub(mode):
    model = torch.nn.Module()
    model.num_heads, model.ngram_dim, model.device = H, DIM, "cpu"
    chorus.init_read(model, mode, V_DIMS)
    return model


def reference(z, head, gate_w, weight, v_dim):
    """fp64 Eq. 4 with the value-embedding gate: per head g_h * (P z)_h, padded to 128 per head."""
    z, head, gate_w = z.double(), head.double(), gate_w.double()
    g = 2 * torch.sigmoid(torch.cat([head, z[..., :6]], -1) @ gate_w.T)          # [B, T, H]
    r = (z @ weight.double().T).view(*z.shape[:2], H, v_dim)
    r = torch.cat([r, r.new_zeros(*r.shape[:3], HD - v_dim)], -1)
    return g[..., None] * r


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def config_in(env):
    """track_1_short/config.py's CHORUS knob in a fresh interpreter with exactly this CHORUS environment."""
    code = "from track_1_short import config; print(config.CHORUS_MODE, config.CHORUS)"
    full = {k: v for k, v in os.environ.items() if k != "CHORUS"} | env
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=full, capture_output=True, text=True)


class ChorusReadTests(unittest.TestCase):
    def test_knob(self):
        self.assertEqual(config_in({}).stdout.split(), ["fp8", "True"])          # the branch default
        self.assertEqual(config_in({"CHORUS": "proj"}).stdout.split(), ["proj", "True"])
        self.assertEqual(config_in({"CHORUS": "off"}).stdout.split(), ["off", "False"])
        for bad in ("1", "lowrank", "FP8"):
            result = config_in({"CHORUS": bad})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("CHORUS must be off, proj or fp8", result.stderr)

    def test_init_is_zero_and_draws_no_rng(self):
        state = torch.random.get_rng_state()
        models = [stub("proj"), stub("fp8")]
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        for m in models:
            self.assertEqual(chorus.used_params(m), 884_880)
            self.assertEqual((tuple(m.chorus_proj.shape), tuple(m.chorus_gate.shape)), ((2, 768, 768), (2, 6, 12)))
            self.assertEqual((m.chorus_gate.dtype, m.chorus_proj.dtype), (torch.bfloat16, torch.bfloat16))
            self.assertEqual(sorted(chorus.weights(m)), [2, 8])
            self.assertEqual(chorus.startup_line(m), f"CHORUS mode={m.chorus_mode} layers=2,8 heads=6 params=884880")
        self.assertEqual(tuple(chorus.weights(models[0])[8][1].shape), (384, 768))   # layer 8: 6 heads x 64
        self.assertEqual(chorus.weights(models[1])[8][1][0], "fp8")
        with self.assertRaises(AssertionError):
            stub("lowrank")
        z, head = torch.randn(1, 16, DIM).bfloat16(), torch.randn(1, 16, 6).bfloat16()
        for m in models:  # step 0 = #422
            for g, r in chorus.weights(m).values():
                self.assertEqual(chorus.read(z, head, g, r, HD, chorus.prepare(m, z)).abs().max().item(), 0.0)

    def test_proj_matches_fp64(self):
        torch.manual_seed(0)
        z, head, gate_w = torch.randn(2, 17, DIM), torch.randn(2, 17, 6), 0.5 * torch.randn(H, 12)
        for v_dim in (128, 64):
            w = 0.05 * torch.randn(H * v_dim, DIM)
            got = chorus.read(z.double(), head.double(), gate_w.double(), w.double(), HD)
            torch.testing.assert_close(got, reference(z, head, gate_w, w, v_dim), rtol=1e-10, atol=1e-10)
            if v_dim == 64:
                self.assertEqual(got[..., 64:].abs().max().item(), 0.0)

    def test_quantize(self):
        zero, s = chorus.quantize(torch.zeros(4, 16, dtype=torch.bfloat16), chorus.E4M3)
        self.assertEqual((zero.float().abs().max().item(), zero.dtype), (0.0, chorus.E4M3))
        self.assertGreater(s.item(), 0)
        torch.manual_seed(5)
        x = torch.randn(64, 96)
        for fmt, bound in ((chorus.E4M3, 0.04), (chorus.E5M2, 0.08)):
            q, s = chorus.quantize(x, fmt)
            self.assertAlmostEqual(q.float().abs().max().item() * s.item(), x.abs().max().item(), places=4)
            self.assertLess(rel(q.float() * s, x), bound)

    def test_fp8_matches_fp64(self):
        """The fp8 path's CPU emulation (same quantization, fp32 product) against the fp64 read, with gradients."""
        torch.manual_seed(6)
        m = stub("fp8")
        self.assertIsNone(chorus.prepare(stub("proj"), torch.zeros(1, 4, DIM)))
        z, head, gate_w = torch.randn(1, 32, DIM), torch.randn(1, 32, 6), 0.5 * torch.randn(H, 12)
        for v_dim in (128, 64):
            w = 0.05 * torch.randn(H * v_dim, DIM)
            zb, wb = z.bfloat16().requires_grad_(), w.bfloat16().requires_grad_()
            got = chorus.read(zb, head.bfloat16(), gate_w.bfloat16(), ("fp8", wb), HD, chorus.prepare(m, zb))
            zr, wr = z.double().requires_grad_(), w.double().requires_grad_()
            ref = reference(zr, head, gate_w, wr, v_dim)
            self.assertLess(rel(got, ref), 0.06)
            seed = torch.randn(ref.shape, dtype=torch.float64)
            (got.double() * seed).sum().backward()
            (ref * seed).sum().backward()
            self.assertLess(rel(wb.grad, wr.grad), 0.1)
            self.assertLess(rel(zb.grad, zr.grad), 0.1)

    def test_gradients_at_init(self):
        """P gets a gradient at step 0 (layer 8: only its 384 used rows); the gate's starts at zero."""
        torch.manual_seed(2)
        z, head = torch.randn(1, 7, DIM).bfloat16(), torch.randn(1, 7, 6).bfloat16()
        for mode in ("proj", "fp8"):
            m = stub(mode)
            g, r = chorus.weights(m)[8]
            out = chorus.read(z, head, g, r, HD, chorus.prepare(m, z))
            (out.float() * torch.randn(out.shape)).sum().backward()
            self.assertGreater(m.chorus_proj.grad[1, :384].float().abs().sum().item(), 0)
            self.assertEqual(m.chorus_proj.grad[1, 384:].float().abs().sum().item(), 0)
            self.assertEqual(m.chorus_proj.grad[0].float().abs().sum().item(), 0)   # layer 2 not read here
            self.assertEqual(m.chorus_gate.grad.float().abs().sum().item(), 0)

    def test_check_learned(self):
        for mode in ("proj", "fp8"):
            m = stub(mode)
            with self.assertRaisesRegex(RuntimeError, "Inactive"):
                chorus.check_learned(m, print)
            with torch.no_grad():
                m.chorus_proj[:, :1].fill_(0.25)
            lines = []
            chorus.check_learned(m, lambda s, console=False: lines.append(s))
            self.assertEqual(lines[-1], f"CHORUS_CHECK learned=1 mode={mode} layers=2,8")
            self.assertTrue(lines[0].startswith("chorus L2_read_max=0.25 L2_gate_max=0 L8_read_max=0.25"))
            with torch.no_grad():
                m.chorus_gate[0, 0, 0] = float("nan")
            with self.assertRaisesRegex(RuntimeError, "nonfinite"):
                chorus.check_learned(m, print)

    def test_compiles_as_one_graph(self):
        """weights + prepare + read trace as one graph (fullgraph=True), as #422's compiled, CUDA-graphed step needs."""
        torch._dynamo.reset()
        for mode in chorus.MODES:
            with self.subTest(mode=mode):
                m = stub(mode)
                with torch.no_grad():
                    m.chorus_proj.normal_(std=0.05)

                def f(z, head):
                    prep = chorus.prepare(m, z)
                    return [chorus.read(z, head, *r, HD, prep) for r in chorus.weights(m).values()]

                z, head = torch.randn(1, 32, DIM).bfloat16(), torch.randn(1, 32, 6).bfloat16()
                with patch.object(torch._dynamo.config, "capture_scalar_outputs", True):
                    got = torch.compile(f, backend="eager", fullgraph=True)(z, head)
                for a, b in zip(got, f(z, head)):
                    torch.testing.assert_close(a, b)
                torch._dynamo.reset()


class WiringTests(unittest.TestCase):
    def test_model(self):
        gpt = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
        self.assertIn("from track_1_short.config import CHORUS, CHORUS_MODE, COPY_TOKEN_ID", gpt)
        init = gpt.index("chorus.init_read(self, CHORUS_MODE, [self.attn_v_dim(layer) for layer in chorus.LAYERS])")
        self.assertLess(gpt.index("self.init_cplm(model_dim)\n"), init)          # after the last RNG draw
        self.assertLess(init, gpt.index("# Auto-label parameters"))               # labels chorus_gate, chorus_proj
        self.assertIn("chorus_reads = chorus.weights(self) if CHORUS else {}", gpt)
        prep = gpt.index("chorus_prep = chorus.prepare(self, x0_bigram) if CHORUS else None")
        add = gpt.index("aux_v = aux_v + chorus.read(x0_bigram, ve_gate_head, *chorus_reads[i], self.head_dim, chorus_prep)")
        self.assertLess(gpt.index("x0_bigram = ngram_embedding("), prep)
        self.assertLess(prep, add)
        self.assertLess(gpt.index("elif ve[i] is not None:"), gpt.index("aux_v = ve_gate_out * ve_view"))
        self.assertLess(gpt.index("aux_v = ve_gate_out * ve_view"), add)
        self.assertEqual(gpt.count("chorus.read("), 1)
        gate_layers = re.search(r"^VALUE_EMBED_GATE_LAYERS = \((.*)\)", gpt, re.M)[1]
        self.assertEqual(tuple(int(x) for x in gate_layers.split(",")), (1, 2, 8))  # 2 and 8 have ve_gate_head
        self.assertEqual(re.search(r"^HALF_V_LAYERS = \((.*)\)", gpt, re.M)[1], "1, 8")  # layer 8's v is 64 wide

    def test_optimizer_and_trainer(self):
        training = (ROOT / "track_1_short/training.py").read_text(encoding="utf-8")
        self.assertIn('self.param_table["chorus_gate"] = dict(self.param_table["ve_gate_bank"])', training)
        self.assertIn('self.param_table["chorus_proj"] = dict(self.param_table["mudd_w1"])', training)
        self.assertIn('self.work_order.insert(self.work_order.index("moe_router"), label)', training)
        self.assertLess(training.index('if hasattr(model, "chorus_gate"):'),
                        training.index('self.work_order.remove("scalars")'))
        self.assertRegex(training, r'"ve_gate_bank": +\{"optim": "adam", +"comms": "replicated"')
        self.assertRegex(training, r'"mudd_w1": +\{"optim": "adam", "comms": "replicated"')
        trainer = (ROOT / "train_gpt.py").read_text(encoding="utf-8")
        self.assertIn("        print0(chorus.startup_line(model), console=True)", trainer)
        result = trainer.index('val_loss:{val_loss:.4f} train_time:{training_time_ms:.0f}ms')
        check = trainer.index("chorus.check_learned(uncompiled_model, print0)")
        self.assertLess(result, check)
        self.assertLess(check, trainer.index("# CPLM diagnostics"))
        self.assertLess(trainer.index("training_time_ms += 1000 * (time.perf_counter() - t0)"), check)  # off the clock


def fake_log(seed, loss, ms, mode=None, scheduled=981):
    steps = scheduled + 68
    lines = ["import torch", '    print0(f"CHORUS mode={model.chorus_mode} layers=...")',  # source, not printed
             "Running PyTorch 2.10.0+cu128 compiled for CUDA 12.8"] + ["|   0  NVIDIA H100 80GB HBM3 |"] * 8
    lines.append(f"[config] steps {scheduled} scheduled + 48 growth + 20 extension = {steps}; seed {seed}; train files x")
    if mode:
        lines.append(f"CHORUS mode={mode} layers=2,8 heads=6 params=884880")
    lines += [f"step:{steps}/{steps} train_time:{ms - 150}ms step_avg:26.41ms",
              f"step:{steps}/{steps} val_loss:{loss:.4f} train_time:{ms}ms step_avg:26.56ms"]
    if mode:
        lines += ["chorus L2_read_max=0.1 L2_gate_max=0.2 L8_read_max=0.1 L8_gate_max=0.2",
                  f"CHORUS_CHECK learned=1 mode={mode} layers=2,8"]
    return "\n".join(lines) + "\n"


class KitTests(unittest.TestCase):
    def test_files(self):
        for name in ("node.sh", "run_pool.sh", "pool_statistics.py", "gpu_check.py", "stage_time.py", "chorus_bench.py",
                     "README.md"):
            self.assertTrue((KIT / name).is_file(), name)
        pool = (KIT / "run_pool.sh").read_text()
        self.assertIn("record_commit=fc772cfb7ba811c417d8c83e88ffb8defc417359", pool)
        node = (KIT / "node.sh").read_text()
        self.assertIn("here=records/track_1_short/2026-12-28_ChorusOn422", node)
        self.assertIn('CHORUS=fp8 TRAIN_SEED=99 torchrun --standalone --nproc_per_node=8 train_gpt.py', node)
        self.assertIn('bash "$here/run_pool.sh" "$@"', node)
        self.assertIn("CHORUS=proj TRAIN_SEED=0 torchrun --standalone --nproc_per_node=8 train_gpt.py", node)
        self.assertIn('python "$here/chorus_bench.py"', node)

    def test_gpu_check_runs(self):
        """gpu_check.py end to end on the CPU (both paths emulated, so only the plumbing and the bounds are tested),
        and every path gets fresh leaf tensors: on a GPU, .to(cuda) of an input an earlier path set requires_grad on
        is a non-leaf whose .grad stays None (the first node smoke, 2026-12-29)."""
        source = (KIT / "gpu_check.py").read_text(encoding="utf-8")
        self.assertIn("zd, wd = z.to(dev).detach().requires_grad_(), w.to(dev).detach().requires_grad_()", source)
        check = runpy.run_path(str(KIT / "gpu_check.py"))["check"]
        self.assertEqual(check(torch.device("cpu"), tokens=256), [])

    def test_stage_time(self):
        """Per-stage split and the tokens/steps fit recover a synthetic cost: 0.2 ms per 16k tokens/rank + 0.1 ms/step."""
        bounds = [(0, 280), (280, 595), (595, 970), (970, 1029), (1029, 1049)]
        units = [1, 2, 3, 2.5, 1]
        stage_of = [i for i, (a, e) in enumerate(bounds) for _ in range(a, e)]

        def log(seed, extra_per_unit, extra_per_step):
            ms, lines = 0.0, [f"attention heads=6 seed={seed} steps=1049 stage boundaries={bounds} more",
                              f"[config] steps 981 scheduled + 48 growth + 20 extension = 1049; seed {seed}; train files x"]
            for k in range(1049):
                u = units[stage_of[k]]
                ms += 9.0 * u + 5.0 + extra_per_unit * u + extra_per_step
                if (k + 1) % 25 == 0:
                    lines.append(f"step:{k + 1}/1049 train_time:{ms:.0f}ms step_avg:1ms")
            lines.append(f"step:1049/1049 val_loss:3.2770 train_time:{ms:.0f}ms step_avg:1ms")
            return "\n".join(lines) + "\n"

        stage_time = runpy.run_path(str(KIT / "stage_time.py"))
        with tempfile.TemporaryDirectory() as tmp:
            kit = Path(tmp)
            for folder in ("baseline_422", "fp8", "proj"):
                (kit / folder).mkdir()
            for seed in (0, 1):
                (kit / "baseline_422" / f"b{seed}.txt").write_text(log(seed, 0, 0))
                (kit / "fp8" / f"f{seed}.txt").write_text(log(seed, 0.2, 0.1))
            (kit / "proj" / "p0.txt").write_text(log(0, 0.3, 0.0))
            import contextlib, io
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                stage_time["main"]("fp8", kit)
                stage_time["main"]("proj", kit)
            text = out.getvalue()
        self.assertIn("STAGE_TIME_H100 arm=fp8 pairs=2 seeds=0,1", text)
        self.assertIn("| 3 (batch 24) | 375 | 48k |", text)
        self.assertRegex(text, r"FIT extra_ms = \+0\.2\d\d\d ms per 16k tokens/rank \* units \+0\.(09|10|11)\d\d ms/step")
        self.assertIn("STAGE_TIME_H100 arm=proj pairs=1 seeds=0", text)
        self.assertRegex(text, r"arm=proj[\s\S]*FIT extra_ms = \+0\.(29|30|31)\d\d ms per 16k")

    def test_chorus_bench_runs(self):
        """chorus_bench.py's plumbing on the CPU (eager backend, tiny shapes; no CUDA kernels to time)."""
        import contextlib, io
        bench = runpy.run_path(str(KIT / "chorus_bench.py"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            bench["main"](["--device", "cpu", "--iters", "1", "--tokens", "64", "--backend", "eager"])
        text = out.getvalue()
        self.assertIn("| proj | 0k |", text)
        self.assertIn("| fp8 | 0k |", text)
        self.assertEqual(bench["group"]("void cutlass_80_tensorop_bf16_s16816gemm"), "GEMM")
        self.assertEqual(bench["group"]("sm90_xmma_gemm_e4m3e4m3_bf16f32"), "fp8 GEMM")
        self.assertEqual(bench["group"]("triton_red_fused_abs_amax_0"), "amax/reduce")

    @unittest.skipUnless(BASH, "needs bash")
    def test_pools(self):
        env = {k: v for k, v in os.environ.items() if k not in ("CHORUS", "NUM_SCHEDULED_ITERATIONS")}
        env["POOL_DRY_RUN"] = "1"

        def legs(*args, extra=None):
            out = subprocess.run([BASH, POOL, *args], cwd=ROOT, env=env | (extra or {}), capture_output=True, text=True)
            return out, re.findall(r"seed (\d+) (\w+) (.*)", out.stdout)

        out, got = legs("pool1")
        self.assertEqual(out.returncode, 0, out.stderr)
        b, f = ("baseline_422", "TRAIN_SEED={}"), ("fp8", "TRAIN_SEED={} CHORUS=fp8")
        order = [b, f, f, b, b, f, f, b]   # both arms per seed, alternating which goes first
        self.assertEqual(got, [(str(i // 2), name, env_.format(i // 2)) for i, (name, env_) in enumerate(order)])
        out, got = legs("pool2", "961")
        self.assertEqual(out.returncode, 0, out.stderr)
        names = [name for _, name, _ in got]
        self.assertEqual(names, (["fp8_cut"] * 2 + ["baseline_422"] + ["fp8_cut"] * 2) * 3)
        self.assertEqual([s for s, n, _ in got if n == "fp8_cut"], [str(100 + i) for i in range(12)])
        self.assertEqual([s for s, n, _ in got if n == "baseline_422"], ["201", "205", "209"])
        self.assertTrue(all(e == f"TRAIN_SEED={s} CHORUS=fp8 NUM_SCHEDULED_ITERATIONS=961"
                            for s, n, e in got if n == "fp8_cut"))
        self.assertTrue(all(e == f"TRAIN_SEED={s}" for s, n, e in got if n == "baseline_422"))  # #422 keeps 1049 steps
        _, got = legs("pool2", "961", "3", "12")   # time left: three more cut runs, seeds continue
        self.assertEqual([(s, n) for s, n, _ in got], [("112", "fp8_cut"), ("113", "fp8_cut"), ("213", "baseline_422"),
                                                       ("114", "fp8_cut")])
        for args, extra, message in ((("pool2", "981"), None, "scheduled must be"), (("pool2", "x"), None, "scheduled must be"),
                                     (("pool1",), {"CHORUS": "fp8"}, "unset CHORUS"),
                                     (("pool1",), {"NUM_SCHEDULED_ITERATIONS": "960"}, "unset NUM_SCHEDULED_ITERATIONS"),
                                     (("pool3",), None, "pool1 or pool2")):
            out, _ = legs(*args, extra=extra)
            self.assertNotEqual(out.returncode, 0, args)
            self.assertIn(message, out.stderr)

    def test_pool_statistics(self):
        try:
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("needs scipy")
        with tempfile.TemporaryDirectory() as tmp:
            kit = Path(tmp)
            shutil.copy(KIT / "pool_statistics.py", kit)
            for folder in ("baseline_422", "fp8", "fp8_cut"):
                (kit / folder).mkdir()

            def put(folder, seed, loss, ms, mode=None, scheduled=981):
                (kit / folder / f"{folder}-{seed}.txt").write_text(fake_log(seed, loss, ms, mode, scheduled))

            def stats():
                return subprocess.run([sys.executable, str(kit / "pool_statistics.py")], capture_output=True, text=True)

            for seed, (bl, fl) in enumerate(((3.2780, 3.2735), (3.2790, 3.2745), (3.2770, 3.2730), (3.2785, 3.2742))):
                put("baseline_422", seed, bl, 27840 + 5 * seed)
                put("fp8", seed, fl, 28040 + 5 * seed, "fp8")
            out = stats()
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("pool 1, fp8 vs #422 (seeds 0..3, n=4): loss -4.33 +/- 0.24 mnat (lower on 4/4", out.stdout)
            self.assertIn("time +0.200 +/- 0.000 s (+0.72%", out.stdout)
            # fp8 mean 3.2738, SD floor 1.3 mnat: bar 3.278980, SE 0.65 mnat, 0.223 mnat per 26.74 ms step -> 20 steps
            self.assertIn("rule-2 bar for 12 runs 3.278980 (SD 1.30 mnat), 26.74 ms and 0.223 mnat per cut step", out.stdout)
            self.assertIn("CUT k=20 steps: NUM_SCHEDULED_ITERATIONS=961 (1029 steps); predicted time -0.335 s", out.stdout)
            self.assertIn("pool 2: node.sh pool2 961", out.stdout)
            self.assertNotIn("pool 2, fp8 at", out.stdout)
            # Pool 2 at the cut, with one more #422 leg: rule 2 and faster.
            for i, loss in enumerate((3.2765, 3.2770, 3.2760, 3.2768)):
                put("fp8_cut", 100 + i, loss, 27500 + 3 * i, "fp8", 961)
            put("baseline_422", 201, 3.2778, 27843)
            out = stats()
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("pool 2, fp8 at 1029 steps (scheduled 961) vs every #422 run (n=4 vs 5): time -0.342 s", out.stdout)
            self.assertIn("RECORD CANDIDATE", out.stdout)
            # A cut run at another count, a baseline with a proof line, an fp8 log without its check: refused.
            put("fp8_cut", 104, 3.2765, 27500, "fp8", 960)
            self.assertIn("mixed step counts", stats().stderr)
            (kit / "fp8_cut" / "fp8_cut-104.txt").unlink()
            put("baseline_422", 9, 3.278, 27840, "fp8")
            self.assertIn("a Chorus run in the baseline pool", stats().stderr)
            (kit / "baseline_422" / "baseline_422-9.txt").unlink()
            (kit / "fp8" / "fp8-2.txt").write_text(fake_log(2, 3.273, 28050, "fp8").replace("CHORUS_CHECK", "X"))
            self.assertIn("CHORUS_CHECK learned=1 mode=fp8", stats().stderr)
            # Gain too small: no cut.
            for seed in range(4):
                put("fp8", seed, 3.2778, 28040, "fp8")
            shutil.rmtree(kit / "fp8_cut")
            out = stats()
            self.assertIn("NO CUT", out.stdout)


if __name__ == "__main__":
    unittest.main()
