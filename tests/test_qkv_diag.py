"""CPU checks for RTX_QKV_DIAG (portable/qkv_diag.py, tools/qkv_diag_summary.py, tools/qkv_gemm_bench.py)."""
import ast
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import qkv_diag_summary, qkv_gemm_bench  # noqa: E402
from track_1_short.portable import qkv_diag as q  # noqa: E402

F64 = torch.float64


def spd(dim, seed, cond=30.0):
    """A random anisotropic second moment (eigenvalues spread over `cond`)."""
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=F64)).Q
    vals = torch.logspace(0, -torch.log10(torch.tensor(cond)).item(), dim, dtype=F64)
    return basis @ torch.diag(vals) @ basis.T


def rand(*shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=F64)


class TestCapture(unittest.TestCase):
    def test_accumulate_matches_fp64_in_chunks(self):
        x = rand(1000, 24, seed=1).to(torch.bfloat16)
        sigma, count = torch.zeros(24, 24, dtype=F64), torch.zeros((), dtype=F64)
        with mock.patch.object(q, "CAPTURE_CHUNK_ROWS", 96):
            q.accumulate(x, sigma, count)
            q.accumulate(x[:300], sigma, count)
        ref = x.double().T @ x.double() + x[:300].double().T @ x[:300].double()
        torch.testing.assert_close(sigma, ref, rtol=0, atol=2e-6 * float(ref.abs().max()))   # fp32 partial sums
        self.assertEqual(float(count), 1300)

    def test_attach_fills_empty_buffers_outside_state_dict(self):
        class Stub(nn.Module):  # as CausalSelfAttention registers them
            def __init__(self):
                super().__init__()
                self.register_buffer("qkv_sigma", None, persistent=False)
                self.register_buffer("qkv_count", None, persistent=False)
        mods = [Stub(), Stub()]
        self.assertEqual(mods[0].state_dict(), {})
        q.attach(mods, 8, torch.device("cpu"))
        self.assertEqual(mods[0].qkv_sigma.shape, (8, 8))
        self.assertEqual(mods[0].qkv_sigma.dtype, F64)
        self.assertEqual(mods[0].state_dict(), {})
        with self.assertRaises(AssertionError):
            q.attach(mods, 8, torch.device("cpu"))   # already filled
        with self.assertRaises(AssertionError):
            q.attach([nn.Linear(2, 2)], 8, torch.device("cpu"))


def real_attn_weights():
    """GPT._attn_weights, executed from gpt.py's own source with the model's constants."""
    src = (ROOT / "track_1_short/model/gpt.py").read_text()
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GPT")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_attn_weights")
    for line in ("ATTN_BANK_ORDER = sum(ATTN_WIDTH_GROUPS.values(), ())  # (0, 2, 5, 1, 8, 3, 10)",
                 "NARROW_HEAD_DIM = 64", "LONG_WINDOW_LAYERS = (3, 10)", "HALF_V_LAYERS = (1, 8)",
                 "WIDE_QK_LAYERS = LONG_WINDOW_LAYERS", "NUM_QK64_SLOTS = len(NARROW_QK_LAYERS) + len(HALF_V_LAYERS)"):
        assert line in src, f"gpt.py changed: {line!r}"
    env = {"torch": torch, "ATTN_BANK_ORDER": (0, 2, 5, 1, 8, 3, 10), "NUM_QK64_SLOTS": 5, "NARROW_HEAD_DIM": 64,
           "WIDE_QK_LAYERS": (3, 10)}
    exec(textwrap.dedent(ast.get_source_segment(src, fn)), env)  # noqa: S102
    return env["_attn_weights"]


class TestLayout(unittest.TestCase):
    def test_views_are_the_rows_the_forward_reads(self):
        H, hd, dim = 6, 128, 768
        qk_bank = torch.randn(48, 2 * hd, dim)
        vo_bank = torch.randn(16, H * hd, dim)
        v_dim = lambda layer: 64 if layer in (1, 8) else 128  # noqa: E731
        stub = types.SimpleNamespace(num_heads=H, head_dim=hd, qk_bank=qk_bank, vo_bank=vo_bank, _num_qk_groups=42,
                                     attn_v_dim=v_dim)
        ref = real_attn_weights()(stub)
        for slot, layer in enumerate((0, 2, 5, 1, 8, 3, 10)):
            shape = q.LayerShape(layer, slot, H, 128 if layer in (3, 10) else 64, v_dim(layer), dim)
            views = q.stream_views(qk_bank, vo_bank, shape, hd)
            qk_w, v_w = q.layer_weights(views)
            self.assertTrue(torch.equal(qk_w, ref[layer][0]), layer)
            self.assertTrue(torch.equal(v_w, ref[layer][1]), layer)
            # Writes through the views land in the bank rows the forward reads, and nowhere else.
            before_qk, before_vo = qk_bank.clone(), vo_bank.clone()
            views["k"].fill_(7.0)
            views["v"].fill_(9.0)
            after = real_attn_weights()(stub)[layer]
            self.assertTrue(bool((after[0][H * shape.qk_dim:] == 7.0).all()))
            self.assertTrue(torch.equal(after[0][:H * shape.qk_dim], ref[layer][0][:H * shape.qk_dim]))
            self.assertTrue(bool((after[1] == 9.0).all()))
            changed = (qk_bank != before_qk).sum() + (vo_bank != before_vo).sum()
            self.assertEqual(int(changed), H * shape.qk_dim * dim + H * shape.v_dim * dim)
            qk_bank.copy_(before_qk)
            vo_bank.copy_(before_vo)


class TestMath(unittest.TestCase):
    def setUp(self):
        self.dim, self.H = 40, 3
        self.s = spd(self.dim, 0)
        self.a = rand(self.H, 8, self.dim, seed=2)

    def shares(self, b, a=None):
        a = self.a if a is None else a
        return {k: (None if v is None else v["fit"]) for k, v in q.pair_report(a, b, self.s, self.s)["maps"].items()}

    def test_each_map_is_exact_on_its_own_family(self):
        a, H = self.a, self.H
        self.assertAlmostEqual(self.shares(a.clone())["tie"], 0.0, places=12)
        self.assertAlmostEqual(self.shares(torch.tensor([2.0, -1.0, 0.5], dtype=F64)[:, None, None] * a)["scalar"], 0.0, places=12)
        self.assertAlmostEqual(self.shares(rand(H, 8, 1, seed=3) * a)["diag"], 0.0, places=12)
        m = rand(H, 5, 8, seed=4)
        sh = self.shares(m @ a)
        self.assertAlmostEqual(sh["head"], 0.0, places=10)
        self.assertIsNone(sh["tie"])     # widths differ
        self.assertIsNone(sh["diag"])

    def test_richer_maps_explain_more(self):
        b = rand(self.H, 8, self.dim, seed=5) + 0.5 * self.a
        sh = self.shares(b)
        self.assertLessEqual(sh["layer"], sh["head"] + 1e-12)
        self.assertLessEqual(sh["head"], sh["diag"] + 1e-12)
        self.assertLessEqual(sh["diag"], sh["scalar"] + 1e-12)
        self.assertGreater(sh["scalar"], 0.1)

    def test_least_squares_against_samples(self):
        """The S-metric fit equals an ordinary least-squares fit on samples whose second moment is S."""
        n, dim = 4000, self.dim
        x = rand(n, dim, seed=6) @ torch.linalg.cholesky(spd(dim, 7)).T
        s = x.T @ x / n
        b = rand(self.H, 6, dim, seed=8)
        d = q.fit(self.a, b, s, "head")
        for h in range(self.H):
            src, tgt = x @ self.a[h].T, x @ b[h].T
            coef = torch.linalg.lstsq(src, tgt).solution
            resid = tgt - src @ coef
            self.assertAlmostEqual(float((resid ** 2).sum() / n), float(((d[h] @ s) * d[h]).sum()), places=8)
        cos = q.pair_report(self.a, self.a * 3.0, s, s)["cos"]
        self.assertTrue(all(abs(c - 1.0) < 1e-12 for c in cos))

    def test_joint_correction_finds_the_true_rank(self):
        H, dim = self.H, self.dim
        m = rand(H, 8, 8, seed=9)
        lowrank = (rand(H * 8, 2, seed=10) @ rand(2, dim, seed=11)).view(H, 8, dim)
        b = m @ self.a + lowrank
        total = q.energy(b, self.s)
        vals, _ = q.spectrum(q.fit(self.a, b, self.s, "head"), self.s)
        self.assertGreater(q.tail_share(vals, total, 2), 1e-3)   # map first, correction second misses it
        self.assertLess(q.fit_corrected(self.a, b, self.s, 2, iters=200).share, 1e-6)   # to its tolerance
        ladder = q.fit_ladder(self.a, b, self.s, (0, 1, 2, 3, 8))
        prev = 1.0
        for r, fitted in ladder.items():
            self.assertLessEqual(fitted.share, q.tail_share(vals, total, r) + 1e-12)   # never worse than sequential
            self.assertLessEqual(fitted.share, prev + 1e-15)                           # never worse than lower ranks
            self.assertAlmostEqual(fitted.share, q.energy(fitted.resid, self.s) / total, places=12)
            prev = fitted.share
        self.assertLess(ladder[2].share, 1e-5)   # sequential leaves > 1e-3
        torch.testing.assert_close(ladder[0].resid, q.fit(self.a, b, self.s, "head"))
        self.assertTrue(bool((q.fit_corrected(self.a, b, self.s, None).resid == 0).all()))
        # merged_weights at a rank is the ladder's fit at that rank
        torch.testing.assert_close(q.merged_weights(self.a, b, self.s, 8), b - q.fit_ladder(self.a, b, self.s, q.RANKS[:2])[8].resid)

    def test_merged_weights_exact_at_full_rank(self):
        b = rand(self.H, 8, self.dim, seed=12).to(torch.bfloat16)
        new = q.merged_weights(self.a, b.double(), self.s, None)
        self.assertTrue(torch.equal(new.to(torch.bfloat16), b))
        new = q.self_weights(b.double(), self.s, None)
        self.assertTrue(torch.equal(new.to(torch.bfloat16), b))

    def test_self_lowrank(self):
        b = (rand(self.H * 8, 3, seed=13) @ rand(3, self.dim, seed=14)).view(self.H, 8, self.dim)
        rep = q.self_report(b, self.s, self.s)
        self.assertEqual(rep["rank_for"]["0.001"], 3)
        self.assertLess(rep["lowrank_fit"][q.RANKS.index(8)], 1e-12)
        self.assertGreater(rep["lowrank_fit"][0], 0.99)
        vals, _ = q.spectrum(b, self.s)   # the eigenvalues sum to the stream's energy
        self.assertAlmostEqual(float(vals.sum()), q.energy(b, self.s), places=8)

    def test_heldout_uses_the_fit_on_other_tokens(self):
        b = rand(self.H, 8, self.dim, seed=15) + self.a
        s2 = spd(self.dim, 16)
        rep = q.pair_report(self.a, b, self.s, s2)
        d = q.fit(self.a, b, self.s, "head")
        self.assertAlmostEqual(rep["maps"]["head"]["eval"], q.energy(d, s2) / q.energy(b, s2), places=12)
        self.assertNotAlmostEqual(rep["maps"]["head"]["eval"], rep["maps"]["head"]["fit"], places=6)


class TestCostsAndPlans(unittest.TestCase):
    def test_macs(self):
        wide = q.LayerShape(3, 5, 6, 128, 128, 768)
        self.assertEqual(q.macs(wide, "v"), 768 * 768)
        self.assertEqual(q.macs(wide, "v", 64, "k"), 6 * 128 * 128 + 64 * 768 + 64 * 768)
        self.assertEqual(q.macs(wide, "v", 64), 64 * 768 + 64 * 768)
        self.assertEqual(q.macs(wide, "v", 0, "k", "diag"), 6 * 128)
        self.assertEqual(wide.qkv_macs(), 3 * 768 * 768)
        narrow = q.LayerShape(0, 0, 6, 64, 128, 768)
        self.assertEqual(q.macs(narrow, "v", 0, "k"), 6 * 64 * 128)
        self.assertEqual(narrow.qkv_macs(), (384 + 384 + 768) * 768)
        self.assertEqual(qkv_gemm_bench.packed_width(64, 128), 1536)
        self.assertEqual(qkv_gemm_bench.packed_width(64, 128, "v", 32), 1536 - 768 + 32)
        self.assertEqual(qkv_gemm_bench.packed_width(128, 128, "q", 0), 1536)

    def test_plans(self):
        layers = (0, 2, 5, 1, 8, 3, 10)
        full = q.surgery_plan("full", layers)
        self.assertEqual(len(full), 1 + 6 * 3 + 3 * 2 + 6 * 7 * 2)
        self.assertEqual(len({v.name for v in full}), len(full))
        self.assertIsNone(full[0].rank)
        self.assertEqual(len(q.surgery_plan("quick", layers)), 4)
        self.assertEqual(q.surgery_plan("off", layers), [])
        with self.assertRaises(ValueError):
            q.surgery_plan("some", layers)

    def test_points(self):
        bounds = [(0, 280), (280, 700), (700, 1100), (1100, 1443), (1443, 1463)]
        self.assertEqual(q.parse_points("stages", bounds, 1463), (0, 280, 700, 1100, 1443))
        self.assertEqual(q.parse_points("stages", bounds, 2), (0,))
        self.assertEqual(q.parse_points("final", bounds, 1463), ())
        self.assertEqual(q.parse_points("5, 900,3000", bounds, 1463), (5, 900))


class FakeRun:
    """A stand-in for the model: per layer a fixed token stream per chunk; the eval 'forward' adds each layer's x^T x
    into the capture buffers (as the compiled eval branch does) and returns a loss that grows with how far the banks'
    Q/K/V moved from their original values on those tokens."""

    def __init__(self, shapes, head_dim, dim, chunks, tokens):
        self.shapes, self.head_dim = shapes, head_dim
        heads = shapes[0].heads
        self.qk_bank = nn.Parameter(torch.randn(len(shapes) * heads + 2, 2 * head_dim, dim).bfloat16())
        self.vo_bank = nn.Parameter(torch.randn(2 * len(shapes) + 2, heads * head_dim, dim).bfloat16())
        self.orig = (self.qk_bank.detach().clone(), self.vo_bank.detach().clone())
        self.modules = {}
        for s in shapes:
            m = nn.Module()
            m.register_buffer("qkv_sigma", None, persistent=False)
            m.register_buffer("qkv_count", None, persistent=False)
            self.modules[s.layer] = m
        q.attach(self.modules.values(), dim, torch.device("cpu"))
        mix = torch.linalg.cholesky(spd(dim, 21)).float()
        self.x = [[(torch.randn(tokens, dim, generator=torch.Generator().manual_seed(100 * c + s.layer)) @ mix.T)
                   .bfloat16() for s in shapes] for c in range(chunks)]

    def forward(self, chunk):
        loss = torch.zeros((), dtype=F64)
        for i, s in enumerate(self.shapes):
            x = self.x[chunk][i]
            q.accumulate(x, self.modules[s.layer].qkv_sigma, self.modules[s.layer].qkv_count)
            now = q.stream_views(self.qk_bank.data, self.vo_bank.data, s, self.head_dim)
            ref = q.stream_views(*self.orig, s, self.head_dim)
            for t in q.STREAMS:
                diff = (now[t] - ref[t]).double().reshape(-1, x.shape[1])
                loss += ((x.double() @ diff.T) ** 2).mean()
        return loss.float()


class TestDriver(unittest.TestCase):
    def test_end_to_end_and_summary(self):
        heads, hd, dim, tokens = 2, 16, 32, 256
        shapes = (q.LayerShape(0, 0, heads, 8, 16, dim), q.LayerShape(1, 1, heads, 8, 8, dim),
                  q.LayerShape(3, 2, heads, 16, 16, dim))
        run = FakeRun(shapes, hd, dim, chunks=5, tokens=tokens)
        lines = []
        print0 = lambda s, console=False: lines.append(s)  # noqa: E731
        diag = q.QkvDiag(run.modules, shapes, hd, lambda: (run.qk_bank, run.vo_bank), "stages", 2, "full", print0)
        diag.check_layout({s.layer: (*q.layer_weights(q.stream_views(run.qk_bank, run.vo_bank, s, hd)), None)
                           for s in shapes})
        batches = [types.SimpleNamespace(inputs=torch.zeros(tokens)) for _ in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            diag.begin(Path(tmp), "t_s1", batches, [(0, 10), (10, 20), (20, 25)], 25)
            self.assertEqual(diag.points, (0, 10, 20))
            eval_chunks = lambda: torch.stack([run.forward(c) for c in range(2)])  # noqa: E731
            diag.measure(10, eval_chunks)
            # A stray eval forward between points is cleared by the next point, but the final validation must be
            # the only thing in the buffers at finish: all five chunks, once.
            for c in range(5):
                run.forward(c)
            diag.finish(25, eval_chunks, val_tokens=5 * tokens)
            records = [json.loads(line) for line in diag.path.read_text().splitlines()]
            kinds = [(r["kind"], r.get("source"), r["step"]) for r in records]
            self.assertEqual(kinds, [("point", "chunks", 10), ("point", "chunks", 25), ("point", "heldout", 25),
                                     ("surgery", None, 25)])
            self.assertEqual([r.get("corrections") for r in records[:3]], ["sequential", "sequential", "joint"])
            self.assertEqual(records[2]["tokens_fit"], 3 * tokens)
            self.assertEqual(records[2]["tokens_eval"], 2 * tokens)
            surgery = records[3]
            self.assertTrue(surgery["restore_exact"] and surgery["restore_ok"])
            self.assertTrue(surgery["check_exact"] and surgery["check_ok"])
            self.assertEqual(surgery["eval_noise_mnat"], 0.0)
            by_name = {v["name"]: v for v in surgery["variants"]}
            self.assertEqual(by_name["check_k>v_exact"]["dloss_mnat"], 0.0)
            # A lossy merge raises the loss, a richer correction less so.
            self.assertGreater(by_name["k>v_all_r0"]["dloss_mnat"], by_name["k>v_all_r128"]["dloss_mnat"])
            self.assertGreater(by_name["k>v_all_r0"]["dloss_mnat"], 0)
            # The merge test writes exactly the held-out fits the report scores (up to the bank's bf16 rounding).
            for name, layer, pair, rank in (("k>v_L3_r0", "3", "k>v", 0), ("q>k_L0_r64", "0", "q>k", 64),
                                            ("v>q_all_r32", "1", "v>q", 32)):
                reported = records[2]["layers"][layer]["pairs"][pair]["corrected_eval"][q.RANKS.index(rank)]
                self.assertAlmostEqual(by_name[name]["predicted_unexplained"][layer], reported, delta=0.02 * reported + 1e-4)
            self.assertTrue(torch.equal(run.qk_bank.data, run.orig[0]))
            self.assertTrue(torch.equal(run.vo_bank.data, run.orig[1]))
            self.assertTrue(diag.path.with_suffix(".pt").exists())
            self.assertTrue(any(s.startswith("QKV_DIAG run points=0,10,20,final chunks=2") for s in lines))
            self.assertTrue(any(s.startswith("QKV_SURGERY done variants=61 ") and "restore_ok=True check_ok=True" in s
                                for s in lines))
            with redirect_stdout(io.StringIO()):
                text = qkv_diag_summary.main([str(diag.path)])
            for header in ("== Final model", "== Cheapest way", "== Over training", "== Merge test", "Stability:"):
                self.assertIn(header, text)
            # Token counts that do not match the final validation stop the run's diagnosis.
            run.forward(0)
            with self.assertRaises(AssertionError):
                diag.finish(25, eval_chunks, val_tokens=5 * tokens)

    def test_layout_check_fails_loudly(self):
        shapes = (q.LayerShape(0, 0, 2, 8, 16, 32),)
        run = FakeRun(shapes, 16, 32, chunks=1, tokens=16)
        diag = q.QkvDiag(run.modules, shapes, 16, lambda: (run.qk_bank, run.vo_bank), "final", 2, "off", print)
        qk_w, v_w = q.layer_weights(q.stream_views(run.qk_bank, run.vo_bank, shapes[0], 16))
        with self.assertRaises(AssertionError):
            diag.check_layout({0: (qk_w + 1, v_w, None)})


class TestWiring(unittest.TestCase):
    def test_trainer_and_attention_hooks(self):
        trainer = (ROOT / "train_gpt_rtx.py").read_text()
        attention = (ROOT / "track_1_short/model/attention.py").read_text()
        self.assertLess(trainer.index("QkvDiag.for_model("), trainer.index("model = torch.compile("))
        self.assertIn("    if rtx.QKV_DIAG:\n", trainer)
        self.assertIn("qkv.measure(step, qkv_eval)", trainer)
        self.assertIn("qkv.finish(step, qkv_eval, args.val_tokens)", trainer)
        self.assertLess(trainer.index("screening.record(study"), trainer.index("qkv.finish("))
        # The mid-run point stops the clock before it and restarts it after.
        block = trainer[trainer.index("if qkv is not None and not last_step"):trainer.index("qkv.measure(")]
        self.assertIn("training_time_ms += 1000 * (time.perf_counter() - t0)", block)
        after = trainer[trainer.index("qkv.measure("):trainer.index("if last_step:\n                break")]
        self.assertIn("t0 = time.perf_counter()", after)
        # The capture sits in the eval branch only, behind the (default None) buffer.
        self.assertIn('self.register_buffer("qkv_sigma", None, persistent=False)', attention)
        eval_branch = attention[attention.index("# Validation (no_grad)"):attention.index("qkv = F.linear(x, qkv_weight)")]
        self.assertIn("if self.qkv_sigma is not None:\n                qkv_diag.accumulate(x[0], self.qkv_sigma, self.qkv_count)",
                      eval_branch)
        self.assertEqual(attention.count("qkv_diag.accumulate("), 1)

    def test_config(self):
        code = "from track_1_short.portable import config as c; print(c.QKV_DIAG, c.QKV_DIAG_STEPS, c.QKV_DIAG_BATCHES, c.QKV_DIAG_SURGERY)"
        env = {k: v for k, v in os.environ.items() if not k.startswith("RTX_")}
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.split(), ["False", "stages", "8", "full"])
        for bad in ({"RTX_QKV_DIAG": "2"}, {"RTX_QKV_DIAG_STEPS": "a,b"}, {"RTX_QKV_DIAG_SURGERY": "x"},
                    {"RTX_QKV_DIAG_BATCHES": "1"}):
            res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**env, **bad}, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0, bad)
        ok = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                            env={**env, "RTX_QKV_DIAG": "1", "RTX_QKV_DIAG_STEPS": "0,300", "RTX_QKV_DIAG_SURGERY": "quick"})
        self.assertEqual(ok.stdout.split(), ["True", "0,300", "8", "quick"])


if __name__ == "__main__":
    unittest.main()
