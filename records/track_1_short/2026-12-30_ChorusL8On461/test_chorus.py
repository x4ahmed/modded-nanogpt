"""CPU checks of Chorus lean on PR #461 (experiment/chorus-461): track_1_short/chorus.py, the CHORUS knob, the hooks in
model/gpt.py, model/attention.py, training.py and train_gpt.py, and this folder's kit.

No GPU, no triton: chorus.py is pure torch (its fp8 GEMM is emulated in fp32 on the CPU); the hooks are checked in the
sources; _scaled_mm and glue_fp8_t are checked on the node (gpu_check.py).

    python -m unittest discover -s records/track_1_short/2026-12-30_ChorusL8On461 -p 'test_*.py' -v   (repo root)
"""
import os
import re
import runpy
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

KIT = Path(__file__).resolve().parent
ROOT = KIT.parents[2]
sys.path.insert(0, str(ROOT))
from track_1_short import chorus  # noqa: E402

H, HD, V, DIM = 4, 128, 64, 512   # #461: 4 heads of 128, layer 8's values 64 wide, NGRAM_DIM 512


def stub():
    model = torch.nn.Module()
    model.num_heads, model.ngram_dim, model.device = H, DIM, "cpu"
    chorus.init_read(model, "lean", [V])
    return model


def filled(seed=0):
    m = stub()
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        m.chorus_proj.copy_(0.05 * torch.randn(m.chorus_proj.shape, generator=gen))
        m.chorus_gate.copy_(0.5 * torch.randn(m.chorus_gate.shape, generator=gen))
    return m


def inputs(T=64, seed=1):
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(1, T, DIM, generator=gen).bfloat16()
    head = torch.randn(1, T, 6, generator=gen).bfloat16()
    ve_gate = (2 * torch.sigmoid(torch.randn(1, T, H, 1, generator=gen))).bfloat16()
    ve_view = torch.randn(1, T, H, HD, generator=gen).bfloat16()
    return z, head, ve_gate, ve_view


def lean(m, z, head, ve_gate, ve_view):
    g, r = chorus.weights(m)[8]
    return chorus.value_add(m, ve_gate, ve_view, z, head, g, r, HD, chorus.prepare(m, z))


def exact(m, z, head, ve_gate, ve_view):
    """fp64 Eq. 4 with the value-embedding gate, 64 wide per head."""
    z, head, ve_gate, ve_view = (t.double() for t in (z, head, ve_gate, ve_view))
    gw, p = m.chorus_gate[0].double(), m.chorus_proj[0].double()
    g = 2 * torch.sigmoid(torch.cat([head, z[..., :6]], -1) @ gw.T)[..., None]
    return ve_gate * ve_view[..., :V] + g * (z @ p.T).view(*z.shape[:2], H, V)


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def config_in(env):
    code = "from track_1_short import config; print(config.CHORUS_MODE, config.CHORUS)"
    full = {k: v for k, v in os.environ.items() if k != "CHORUS"} | env
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=full, capture_output=True, text=True)


class ReadTests(unittest.TestCase):
    def test_knob(self):
        self.assertEqual(config_in({}).stdout.split(), ["lean", "True"])           # on by default (bash run.sh)
        self.assertEqual(config_in({"CHORUS": "off"}).stdout.split(), ["off", "False"])
        for bad in ("fp8", "proj", "1", "LEAN"):
            out = config_in({"CHORUS": bad})
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("CHORUS must be lean or off", out.stderr)

    def test_init_shapes_and_step_zero(self):
        state = torch.random.get_rng_state()
        m = stub()
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))       # no RNG draw
        self.assertEqual((tuple(m.chorus_proj.shape), tuple(m.chorus_gate.shape)), ((1, 256, 512), (1, 4, 12)))
        self.assertEqual((m.chorus_proj.dtype, m.chorus_gate.dtype), (torch.bfloat16, torch.bfloat16))
        self.assertEqual(chorus.used_params(m), 131_120)
        self.assertEqual(chorus.startup_line(m), "CHORUS mode=lean layers=8 heads=4 params=131120")
        z, head, ve_gate, ve_view = inputs()
        out = lean(m, z, head, ve_gate, ve_view)
        self.assertEqual(tuple(out.shape), (1, 64, H, V))                         # no pad
        torch.testing.assert_close(out, ve_gate * ve_view[..., :V], rtol=0, atol=0)   # step 0 = #461

    def test_forward_and_gradients_match_fp64(self):
        """fp8 forward within 6%, every gradient within 10% of the exact read (the gradient at a realistic size)."""
        outs = {}
        for name, f in (("lean", lean), ("exact", exact)):
            m = filled()
            z, head, ve_gate, ve_view = inputs()
            leaves = [t.requires_grad_() for t in (z, ve_gate, ve_view)]
            out = f(m, z, head, ve_gate, ve_view)
            seed = torch.Generator().manual_seed(3)
            (out.double() * 0.01 * torch.randn(out.shape, generator=seed, dtype=torch.float64)).sum().backward()
            outs[name] = [out.detach()] + [t.grad for t in leaves] + [m.chorus_proj.grad[0], m.chorus_gate.grad[0]]
        for part, a, b in zip(("out", "dz", "d ve_gate", "d ve", "dP", "d gate"), outs["lean"], outs["exact"]):
            self.assertLess(rel(a, b), 0.06 if part == "out" else 0.10, part)

    def test_static_gradient_scale(self):
        self.assertAlmostEqual(chorus.STATIC_GRAD_SCALE, 2 / 448)
        gpt = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
        self.assertIn("FP8_ATTN_GRAD_SCALE = 1.0 / 448.0", gpt)    # the parent's scale it is derived from

    def test_compiles_as_one_graph(self):
        torch._dynamo.reset()
        m = filled()
        z, head, ve_gate, ve_view = inputs(T=32)
        z.requires_grad_()
        f = lambda z: lean(m, z, head, ve_gate, ve_view)
        with patch.object(torch._dynamo.config, "capture_scalar_outputs", True):
            got = torch.compile(f, backend="aot_eager", fullgraph=True)(z)
        torch.testing.assert_close(got, f(z))
        got.float().sum().backward()
        self.assertGreater(z.grad.abs().sum().item(), 0)
        torch._dynamo.reset()

    def test_check_learned(self):
        m = stub()
        with self.assertRaisesRegex(RuntimeError, "Inactive"):
            chorus.check_learned(m, print)
        with torch.no_grad():
            m.chorus_proj.fill_(0.25)
        lines = []
        chorus.check_learned(m, lambda s, console=False: lines.append(s))
        self.assertEqual(lines, ["chorus L8_read_max=0.25 L8_gate_max=0", "CHORUS_CHECK learned=1 mode=lean layers=8"])
        with torch.no_grad():
            m.chorus_gate[0, 0, 0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            chorus.check_learned(m, print)


class WiringTests(unittest.TestCase):
    def test_model(self):
        gpt = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
        init = gpt.index("chorus.init_read(self, CHORUS_MODE, [self.attn_v_dim(layer) for layer in chorus.MODE_LAYERS[CHORUS_MODE]])")
        self.assertLess(gpt.index("self.init_cplm(model_dim)\n"), init)          # after the last RNG draw
        self.assertLess(init, gpt.index("# Auto-label parameters"))
        prep = gpt.index("chorus_prep = chorus.prepare(self, x0_bigram) if CHORUS else None")
        add = gpt.index("aux_v = chorus.value_add(self, ve_gate_out, ve_view, x0_bigram, ve_gate_head, *chorus_reads[i],")
        self.assertLess(gpt.index("x0_bigram = ngram_embedding("), prep)
        self.assertLess(prep, add)
        self.assertLess(gpt.index("elif ve[i] is not None:"), add)
        self.assertIn("chorus_reads = chorus.weights(self) if CHORUS else {}", gpt)
        self.assertEqual(gpt.count("chorus.value_add("), 1)
        self.assertEqual(re.search(r"^HALF_V_LAYERS = \((.*)\)", gpt, re.M)[1], "1, 8")     # layer 8's v: 64 wide
        gate_layers = re.search(r"^VALUE_EMBED_GATE_LAYERS = \((.*)\)", gpt, re.M)[1]
        self.assertIn(8, tuple(int(x) for x in gate_layers.split(",")))
        attention = (ROOT / "track_1_short/model/attention.py").read_text(encoding="utf-8")
        self.assertIn("aux_v = aux_v.view(*lead, T, H, -1)[..., :self.v_dim]", attention)
        train = (ROOT / "train_gpt.py").read_text(encoding="utf-8")
        self.assertIn("num_heads=4,", train)
        self.assertIn("model_dim=512,", train)
        ngram = (ROOT / "track_1_short/ngram_table.py").read_text(encoding="utf-8")
        self.assertIn("NGRAM_DIM = 512", ngram)

    def test_optimizer_and_trainer(self):
        training = (ROOT / "track_1_short/training.py").read_text(encoding="utf-8")
        self.assertIn('self.param_table["chorus_gate"] = dict(self.param_table["ve_gate_bank"])', training)
        self.assertIn('self.param_table["chorus_proj"] = dict(self.param_table["mudd_w1"])', training)
        self.assertRegex(training, r'"ve_gate_bank": +\{"optim": "adam", +"comms": "replicated"')
        self.assertRegex(training, r'"mudd_w1": +\{"optim": "adam", "comms": "replicated", .*"lr_mul": 0\.25')
        train = (ROOT / "train_gpt.py").read_text(encoding="utf-8")
        self.assertIn("print0(chorus.startup_line(model), console=True)", train)
        result = train.index('val_loss:{val_loss:.7f} train_time:{training_time_ms:.0f}ms')
        check = train.index("chorus.check_learned(uncompiled_model, print0)")
        self.assertLess(result, check)                                           # after the result line
        self.assertLess(check, train.index("screening.record(study"))            # inside the trial


class KitTests(unittest.TestCase):
    def test_files_and_setup(self):
        for name in ("Dockerfile", "node.sh", "runner.py", "pool_stats.py", "gpu_check.py", "README.md"):
            self.assertTrue((KIT / name).is_file(), name)
        node = (KIT / "node.sh").read_text()
        self.assertIn("here=records/track_1_short/2026-12-30_ChorusL8On461", node)
        self.assertIn("base_commit=6a5a4e7d9dc7f7ebe410bd80618e86e4e6ccd3dc", node)
        self.assertIn('git archive "$rev" train_gpt.py run.sh track_1_short LICENSE', node)
        self.assertLess(node.index('python "$here/gpu_check.py"'), node.index('runner.py" "$work" poolA'))
        docker = (KIT / "Dockerfile").read_text()
        self.assertIn("checkout -q 6f382f1e4583804c62a2ebaa44917995bea8111f", docker)
        self.assertIn("quack-kernels==0.6.5 nvidia-cutlass-dsl==4.8.0", docker)
        self.assertIn("torch==2.10.0 &&", docker)                  # torch held at the pinned build
        ozl = (ROOT / "track_1_short/perf/kernels/ozl_polar.py").read_text(encoding="utf-8")
        self.assertIn('"/opt/polar-switch"', ozl)       # where the image puts polar-switch

    def test_gpu_check_runs(self):
        check = runpy.run_path(str(KIT / "gpu_check.py"))["check"]
        self.assertEqual(check(torch.device("cpu"), tokens=256), [])
        self.assertIn("with torch.cuda.device(i):", (KIT / "gpu_check.py").read_text(encoding="utf-8"))

    def test_runner_plan_and_proof(self):
        runner = runpy.run_path(str(KIT / "runner.py"))
        a = list(range(1400, 1408)); b = list(range(1408, 1416))
        self.assertEqual(runner["plan"]("poolA"), [("base", a), ("cand", a), ("cand", b), ("base", b)])
        self.assertEqual(runner["plan"]("poolB")[0], ("base", list(range(1416, 1424))))
        self.assertIn("CHORUS", runner["UNSET"])
        good = "\n".join(["x", runner["PROOF"]] + [runner["CHECK"]] * 8)
        runner["check_proof"]("cand", good, a)
        with self.assertRaises(AssertionError):
            runner["check_proof"]("cand", good.replace(runner["PROOF"], ""), a)
        with self.assertRaises(AssertionError):
            runner["check_proof"]("base", good, a)
        runner["check_proof"]("base", "step:1495/1495 val_loss:3.2781", a)
        for bad in (["w", "poolB", "--scheduled", "1450"], ["w", "poolB", "--scheduled", "1455"],
                    ["w", "poolA", "--scheduled", "1439"]):
            with self.subTest(args=bad), self.assertRaises(SystemExit):
                runner["main"](bad + ["--dry-run"])
        import contextlib, io
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            runner["main"]([str(KIT / "nowhere"), "poolB", "--scheduled", "1435", "--dry-run"])
        begins = [l.split("BEGIN ")[1] for l in out.getvalue().splitlines()]
        self.assertEqual(begins, ["poolB 1 base seeds 1416..1423 scheduled 1455", "poolB 2 cand seeds 1416..1423 scheduled 1435",
                                  "poolB 3 cand seeds 1424..1431 scheduled 1435", "poolB 4 base seeds 1424..1431 scheduled 1455"])

    def write_pool(self, work, pool, base, cand, steps_cand=1495):
        """Fake finished blocks (runner layout) and their runs.csv via runner.collect."""
        import json
        runner = runpy.run_path(str(KIT / "runner.py"))
        for k, (arm, seeds) in enumerate(runner["plan"](pool), 1):
            out = Path(work) / pool / f"block{k}"
            out.mkdir(parents=True)
            steps = steps_cand if arm == "cand" else 1495
            for s in seeds:
                nll, ms = (cand if arm == "cand" else base)(s)
                (out / f"{arm}_s{s}.json").write_text(json.dumps(dict(steps=steps, tokens=1, ms=ms, nll=nll)))
            (out / "steps").write_text(f"{steps}\n")
            (out / "exit").write_text("0\n")
        return runner["collect"](Path(work), pool)

    def test_pool_stats(self):
        try:
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("needs scipy")
        import contextlib, io, tempfile
        stats = runpy.run_path(str(KIT / "pool_stats.py"))
        noise = lambda s: 0.0019 * (((s * 7919) % 17) / 8 - 1)            # deterministic, SD ~1.2 mnat
        base = lambda s: (3.2782 + noise(s), 24974 + (s % 3))
        with tempfile.TemporaryDirectory() as tmp:
            rows = self.write_pool(tmp, "poolA", base, lambda s: (3.2782 - 0.0029 + noise(s), 25154 + (s % 3)))
            self.assertEqual(len(rows), 32)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                stats["main"](tmp)
            text = out.getvalue()
            self.assertIn("pool A, lean vs #461 (n=16 paired seeds 1400..1415): loss -2.90 +/- 0.00 mnat (lower on 16/16", text)
            self.assertIn("time +0.180 +/- 0.000 s", text)
            k = int(re.search(r"CUT k=(\d+) steps", text)[1])
            self.assertEqual(k % 4, 0)
            self.assertTrue(12 <= k <= 24, k)                               # (2.9 + slack - SE) / 0.18 mnat per step
            self.assertIn(f"pool B: node.sh poolB {1455 - k}", text)
            self.write_pool(tmp, "poolB", base, lambda s: (3.2782 - 0.0029 + k * 0.00018 + noise(s), round(25154 - 16.7 * k)),
                            steps_cand=1495 - k)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                stats["main"](tmp)
            self.assertIn("RECORD CANDIDATE", out.getvalue())
        with tempfile.TemporaryDirectory() as tmp:     # a gain too small for its cost
            self.write_pool(tmp, "poolA", base, lambda s: (3.2782 - 0.0008 + noise(s), 25154))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                stats["main"](tmp)
            self.assertIn("NO CUT", out.getvalue())


if __name__ == "__main__":
    unittest.main()
