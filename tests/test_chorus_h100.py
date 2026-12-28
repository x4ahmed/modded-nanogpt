"""CPU checks of Chorus on #422 for 8xH100 (experiment/chorus-h100): track_1_short/chorus.py (proj and fp8 reads),
the CHORUS knob (config.py), its wiring in model/gpt.py, training.py and train_gpt.py, and the record folder's kit.

No GPU, no triton: chorus.py is pure torch (its fp8 GEMM is emulated in fp32 on the CPU); the wiring is checked in
the sources; _scaled_mm itself is checked on the node (records/.../gpu_check.py).

    python -m unittest discover -s tests -p 'test_chorus_h100.py' -v
"""
import os
import re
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


def fake_log(seed, loss, ms, mode=None):
    lines = ["import torch", '    print0(f"CHORUS mode={model.chorus_mode} layers=...")',  # source, not printed
             "Running PyTorch 2.10.0+cu128 compiled for CUDA 12.8"] + ["|   0  NVIDIA H100 80GB HBM3 |"] * 8
    lines.append(f"[config] steps 981 scheduled + 48 growth + 20 extension = 1049; seed {seed}; train files x")
    if mode:
        lines.append(f"CHORUS mode={mode} layers=2,8 heads=6 params=884880")
    lines += [f"step:1049/1049 train_time:{ms - 150}ms step_avg:26.41ms",
              f"step:1049/1049 val_loss:{loss:.4f} train_time:{ms}ms step_avg:26.56ms"]
    if mode:
        lines += ["chorus L2_read_max=0.1 L2_gate_max=0.2 L8_read_max=0.1 L8_gate_max=0.2",
                  f"CHORUS_CHECK learned=1 mode={mode} layers=2,8"]
    return "\n".join(lines) + "\n"


class KitTests(unittest.TestCase):
    def test_files(self):
        for name in ("node.sh", "run_pool.sh", "pool_statistics.py", "gpu_check.py", "README.md"):
            self.assertTrue((KIT / name).is_file(), name)
        pool = (KIT / "run_pool.sh").read_text()
        self.assertIn("record_commit=fc772cfb7ba811c417d8c83e88ffb8defc417359", pool)
        node = (KIT / "node.sh").read_text()
        self.assertIn("here=records/track_1_short/2026-12-28_ChorusOn422", node)
        self.assertIn('CHORUS=fp8 TRAIN_SEED=0 torchrun --standalone --nproc_per_node=8 train_gpt.py', node)

    @unittest.skipUnless(BASH, "needs bash")
    def test_pool_order_and_refusal(self):
        env = {k: v for k, v in os.environ.items() if k != "CHORUS"} | {"POOL_DRY_RUN": "1"}
        out = subprocess.run([BASH, POOL, "4"], cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        legs = re.findall(r"seed (\d+) (\w+)", out.stdout)
        names = {"B": "baseline_422", "P": "proj", "F": "fp8"}
        expected = [(str(s), names[a]) for s, order in zip(range(4), ("BPF", "PFB", "FBP", "BPF")) for a in order]
        self.assertEqual(legs, expected)   # every seed runs all three arms; the order rotates
        out = subprocess.run([BASH, POOL, "2", "6"], cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(re.findall(r"seed (\d+) ", out.stdout), ["6"] * 3 + ["7"] * 3)
        out = subprocess.run([BASH, POOL, "1"], cwd=ROOT, env=env | {"CHORUS": "fp8"},
                             capture_output=True, text=True)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("unset CHORUS", out.stderr)

    def test_pool_statistics(self):
        try:
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("needs scipy")
        with tempfile.TemporaryDirectory() as tmp:
            kit = Path(tmp)
            shutil.copy(KIT / "pool_statistics.py", kit)
            runs = {"baseline_422": (None, [(0, 3.2780, 27840), (1, 3.2790, 27850), (2, 3.2770, 27830)]),
                    "proj": ("proj", [(0, 3.2740, 28100), (1, 3.2755, 28110), (2, 3.2735, 28090)]),
                    "fp8": ("fp8", [(0, 3.2735, 28000), (1, 3.2750, 28010), (2, 3.2730, 27990)])}
            for folder, (mode, rows) in runs.items():
                (kit / folder).mkdir()
                for seed, loss, ms in rows:
                    (kit / folder / f"{folder}-{seed}.txt").write_text(fake_log(seed, loss, ms, mode))
            out = subprocess.run([sys.executable, str(kit / "pool_statistics.py")], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("proj vs #422 (seeds 0..2, n=3): loss -3.67 +/- 0.29 mnat (lower on 3/3", out.stdout)
            self.assertIn("time +0.260 +/- 0.000 s (+0.93%", out.stdout)
            self.assertIn("fp8 vs #422 (seeds 0..2, n=3): loss -4.17", out.stdout)
            self.assertIn("fp8 net at 120/164/250 ms per mnat: +340 / +523 / +882 ms (pays at 164)", out.stdout)
            self.assertIn("fp8 vs proj (seeds 0..2, n=3): loss -0.50", out.stdout)
            self.assertIn("best net at 164 ms per mnat: fp8", out.stdout)
            # A baseline log with a Chorus proof line, or a candidate log without its check line, is refused.
            (kit / "baseline_422" / "extra.txt").write_text(fake_log(3, 3.278, 27840, "fp8"))
            out = subprocess.run([sys.executable, str(kit / "pool_statistics.py")], capture_output=True, text=True)
            self.assertIn("a Chorus run in the baseline pool", out.stderr)
            (kit / "baseline_422" / "extra.txt").unlink()
            (kit / "fp8" / "fp8-2.txt").write_text(fake_log(2, 3.273, 27990, "fp8").replace("CHORUS_CHECK", "X"))
            out = subprocess.run([sys.executable, str(kit / "pool_statistics.py")], capture_output=True, text=True)
            self.assertIn("CHORUS_CHECK learned=1 mode=fp8", out.stderr)


if __name__ == "__main__":
    unittest.main()
