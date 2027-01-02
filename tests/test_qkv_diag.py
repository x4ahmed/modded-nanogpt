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
BANK_ORDER = (0, 2, 5, 1, 8, 3, 10)


def spd(dim, seed, cond=30.0):
    """A random anisotropic second moment (eigenvalues spread over `cond`)."""
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=F64)).Q
    vals = torch.logspace(0, -torch.log10(torch.tensor(cond)).item(), dim, dtype=F64)
    return basis @ torch.diag(vals) @ basis.T


def rand(*shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=F64)


def real_shapes():
    return tuple(q.LayerShape(layer, slot, 4, 128 if layer in (3, 10) else 64, 64 if layer in (1, 8) else 128, 512)
                 for slot, layer in enumerate(BANK_ORDER))


def empty_buffers(module):
    for name in ("qkv_sigma", "qkv_count", "qkv_sample"):   # as CausalSelfAttention registers them
        module.register_buffer(name, None, persistent=False)
    return module


class TestCapture(unittest.TestCase):
    def test_accumulate_matches_fp64_in_chunks_and_samples_rows(self):
        x = rand(1000, 24, seed=1).to(torch.bfloat16)
        sigma, count = torch.zeros(24, 24, dtype=F64), torch.zeros((), dtype=F64)
        sample = torch.zeros(100, 24, dtype=torch.bfloat16)
        with mock.patch.object(q, "CAPTURE_CHUNK_ROWS", 96):
            q.accumulate(x, sigma, count, sample)
            q.accumulate(x[:300], sigma, count, sample)
        ref = x.double().T @ x.double() + x[:300].double().T @ x[:300].double()
        torch.testing.assert_close(sigma, ref, rtol=0, atol=2e-6 * float(ref.abs().max()))   # fp32 partial sums
        self.assertEqual(float(count), 1300)
        self.assertTrue(torch.equal(sample, x[:300][::3][:100]))     # the last forward's rows, strided
        small = torch.zeros(100, 24, dtype=torch.bfloat16)
        q.accumulate(x[:40], sigma, count, small)
        self.assertTrue(torch.equal(small[:40], x[:40]) and bool((small[40:] == 0).all()))

    def test_attach_fills_empty_buffers_outside_state_dict(self):
        mods = [empty_buffers(nn.Module()), empty_buffers(nn.Module())]
        self.assertEqual(mods[0].state_dict(), {})
        q.attach(mods, 8, torch.device("cpu"))
        self.assertEqual(mods[0].qkv_sigma.shape, (8, 8))
        self.assertEqual(mods[0].qkv_sample.shape, (q.SAMPLE_ROWS, 8))
        self.assertEqual(mods[0].state_dict(), {})
        self.assertEqual(list(mods[0].named_buffers())[0][0], "qkv_sigma")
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
    c = qkv_gemm_bench.gpt_constants()
    wide, half_v = c["LONG_WINDOW_LAYERS"], c["HALF_V_LAYERS"]
    narrow = tuple(i for i in range(c["NUM_LAYERS"]) if i not in c["NO_ATTN_LAYERS"] + wide + half_v)
    env = {"torch": torch, "ATTN_BANK_ORDER": narrow + half_v + wide, "NUM_QK64_SLOTS": len(narrow) + len(half_v),
           "NARROW_HEAD_DIM": c["NARROW_HEAD_DIM"], "WIDE_QK_LAYERS": wide}
    assert env["ATTN_BANK_ORDER"] == BANK_ORDER
    exec(textwrap.dedent(ast.get_source_segment(src, fn)), env)  # noqa: S102
    return env["_attn_weights"]


class TestLayout(unittest.TestCase):
    def test_views_are_the_rows_the_forward_reads(self):
        kw = qkv_gemm_bench.model_kw()
        H, hd, dim = kw["num_heads"], kw["head_dim"], kw["model_dim"]
        self.assertEqual((H, hd, dim), (4, 128, 512))
        qk_bank = torch.randn(7 * H, 2 * hd, dim)
        vo_bank = torch.randn(14, H * hd, dim)
        v_dim = lambda layer: 64 if layer in (1, 8) else 128  # noqa: E731
        stub = types.SimpleNamespace(num_heads=H, head_dim=hd, qk_bank=qk_bank, vo_bank=vo_bank, _num_qk_groups=7 * H,
                                     attn_v_dim=v_dim)
        ref = real_attn_weights()(stub)
        for shape in real_shapes():
            layer = shape.layer
            views = q.stream_views(qk_bank, vo_bank, shape, hd)
            qk_w, v_w = q.layer_weights(views)
            self.assertTrue(torch.equal(qk_w, ref[layer][0]), layer)
            self.assertTrue(torch.equal(v_w, ref[layer][1]), layer)
            self.assertTrue(torch.equal(views["o"].permute(1, 0, 2).reshape(dim, -1), ref[layer][2]), layer)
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

    def shares(self, b, a=None, single=True):
        a = self.a if a is None else a
        rep = q.pair_report(a, b, self.s, self.s, single=single)
        return {k: (None if v is None else v["fit"]) for k, v in rep["maps"].items()}

    def test_each_map_is_exact_on_its_own_family(self):
        a, H = self.a, self.H
        self.assertAlmostEqual(self.shares(a.clone())["tie"], 0.0, places=12)
        self.assertAlmostEqual(self.shares(torch.tensor([2.0, -1.0, 0.5], dtype=F64)[:, None, None] * a)["scalar"], 0.0,
                               places=12)
        self.assertAlmostEqual(self.shares(rand(H, 8, 1, seed=3) * a)["diag"], 0.0, places=12)
        sh = self.shares(rand(H, 5, 8, seed=4) @ a)
        self.assertAlmostEqual(sh["head"], 0.0, places=10)
        self.assertIsNone(sh["tie"])     # widths differ
        self.assertIsNone(sh["diag"])
        # Two streams side by side: only the maps that mix rows.
        sh = self.shares(a.clone(), a=torch.cat((a, rand(H, 8, self.dim, seed=5)), dim=1), single=False)
        self.assertEqual([k for k, v in sh.items() if v is not None], ["head", "layer"])
        self.assertAlmostEqual(sh["head"], 0.0, places=10)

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
            resid = tgt - src @ torch.linalg.lstsq(src, tgt).solution
            self.assertAlmostEqual(float((resid ** 2).sum() / n), float(((d[h] @ s) * d[h]).sum()), places=8)
        cos = q.pair_report(self.a, self.a * 3.0, s, s)["cos"]
        self.assertTrue(all(abs(c - 1.0) < 1e-12 for c in cos))

    def test_joint_correction_finds_the_true_rank(self):
        H, dim = self.H, self.dim
        lowrank = (rand(H * 8, 2, seed=10) @ rand(2, dim, seed=11)).view(H, 8, dim)
        b = rand(H, 8, 8, seed=9) @ self.a + lowrank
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
        full = q.fit_corrected(self.a, b, self.s, None)   # through the factorization, not a shortcut
        self.assertEqual(full.u.shape, (H * 8, H * 8))
        self.assertLess(full.share, 1e-20)
        torch.testing.assert_close(q.merged_weights(self.a, b, self.s, 8),
                                   b - q.fit_ladder(self.a, b, self.s, q.RANKS[:2])[8].resid)

    def test_merged_weights_exact_at_full_rank(self):
        b = rand(self.H, 8, self.dim, seed=12).to(torch.bfloat16)
        self.assertTrue(torch.equal(q.merged_weights(self.a, b.double(), self.s, None).to(torch.bfloat16), b))
        self.assertTrue(torch.equal(q.self_weights(b.double(), self.s, None).to(torch.bfloat16), b))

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

    def test_cross_head_finds_a_permuted_source(self):
        perm = [2, 0, 1]
        b = rand(self.H, 5, 8, seed=17) @ self.a[perm]
        table = q.cross_head(self.a, b, self.s)
        for t in range(self.H):
            self.assertLess(float(table[t, perm[t]]), 1e-10)
        best_perm, share = q.best_assignment(table, q.head_energy(b, self.s))
        self.assertEqual(best_perm, perm)
        self.assertLess(share, 1e-10)
        rep = q.pair_report(self.a, b, self.s, self.s)
        self.assertGreater(rep["cross_head"]["identity"], 0.3)     # the map per head pairs heads 1:1 and misses it
        self.assertEqual(rep["cross_head"]["best_perm"], perm)

    def test_random_control_keeps_the_covariance_not_the_directions(self):
        gen = torch.Generator().manual_seed(0)
        ctrl = q.random_like(self.a, self.s, gen)
        torch.testing.assert_close(q.quad(ctrl, self.s, ctrl), q.quad(self.a, self.s, self.a))
        b = rand(self.H, 6, 8, seed=18) @ self.a
        self.assertLess(q.energy(q.fit(self.a, b, self.s, "head"), self.s) / q.energy(b, self.s), 1e-10)
        self.assertGreater(q.energy(q.fit(ctrl, b, self.s, "head"), self.s) / q.energy(b, self.s), 0.3)
        rep = q.pair_report(self.a, b, self.s, self.s, seed=3)
        self.assertEqual(rep["control"]["draws"], q.CONTROL_DRAWS)
        self.assertGreater(rep["control"]["maps"]["head"], 0.3)
        self.assertLess(rep["maps"]["head"]["fit"], 1e-10)
        self.assertEqual(rep, q.pair_report(self.a, b, self.s, self.s, seed=3))   # seeded: reproducible

    def test_equal_cost_own_and_output_weighting(self):
        dim, H = self.dim, self.H
        b = rand(H, 8, dim, seed=19)
        own = q.spectrum(b, self.s)
        o = rand(H, dim, 8, seed=20)
        rep = q.pair_report(self.a, b, self.s, self.s, own=own, o=o)
        eq = rep["own_equal_cost"]
        self.assertEqual(eq["ranks"][0], q.equal_cost_rank(dim, H, 8, 8, 0))
        for r, er in zip(q.RANKS, eq["ranks"]):
            # never cheaper than the merge it is matched to, at most one rank step dearer
            self.assertGreaterEqual(q.lowrank_macs(dim, H * 8, er), min(q.map_macs(H, 8, 8) + q.lowrank_macs(dim, H * 8, r),
                                                                        q.lowrank_macs(dim, H * 8, H * 8)))
        self.assertAlmostEqual(eq["fit"][0], q.tail_share(own[0], q.energy(b, self.s), eq["ranks"][0]), places=12)
        d = q.fit(self.a, b, self.s, "head")
        self.assertAlmostEqual(rep["o_weighted"]["head"], q.energy(o @ d, self.s) / q.energy(o @ b, self.s), places=12)

    def test_token_cos_is_scale_free_and_skips_empty_rows(self):
        x = torch.cat((rand(50, self.dim, seed=21), torch.zeros(10, self.dim, dtype=F64)))
        b = rand(self.H, 8, self.dim, seed=22)
        self.assertAlmostEqual(q.token_cos(x, b, 2.5 * b), 1.0, places=12)
        self.assertLess(q.token_cos(x, b, rand(self.H, 8, self.dim, seed=23)), 0.5)

    def test_shared_input_groups(self):
        s1, s2 = spd(6, 1), spd(6, 2)
        sums = {0: (s1 * 10, 10.0), 8: (s2 * 4, 4.0), 10: (s2 * 4, 4.0), 3: (s1 * 4, 4.0)}
        self.assertEqual(q.shared_input_groups(sums), [[8, 10]])     # 0 and 3: same S, other tokens: not shared
        sums[10] = (s2 * 4 * (1 + 6e-6), 4.0)                         # fp32 sums of one input in another order
        self.assertEqual(q.shared_input_groups(sums), [[8, 10]])
        sums[10] = (s2 * 4 * (1 + 1e-2), 4.0)
        self.assertEqual(q.shared_input_groups(sums), [])


class TestCostsAndPlans(unittest.TestCase):
    def test_macs(self):
        wide = q.LayerShape(3, 5, 4, 128, 128, 512)
        self.assertEqual(q.macs(wide, "v"), 512 * 512)
        self.assertEqual(q.macs(wide, "v", 64, "k"), 4 * 128 * 128 + 64 * 512 + 64 * 512)   # = own at rank 128
        self.assertEqual(q.macs(wide, "v", 128), 128 * 1024)
        self.assertEqual(q.equal_cost_rank(512, 4, 128, 128, 64), 128)
        self.assertEqual(q.macs(wide, "v", 0, "k", "diag"), 4 * 128)
        self.assertEqual(q.macs(wide, "v", 0, "qk"), 4 * 256 * 128)
        self.assertEqual(wide.qkv_macs(), 3 * 512 * 512)
        narrow = q.LayerShape(0, 0, 4, 64, 128, 512)
        self.assertEqual(narrow.rows("qkv"), 1024)
        self.assertEqual(q.macs(narrow, "v", 0, "k"), 4 * 64 * 128)
        self.assertEqual(narrow.qkv_macs(), 1024 * 512)

    def test_plans(self):
        shapes = real_shapes()
        full = q.surgery_plan("full", shapes)
        names = [v.name for v in full]
        self.assertEqual(len(names), len(set(names)))
        kinds = [v.kind for v in full]
        self.assertEqual(kinds.count("check"), 1)
        self.assertEqual(kinds.count("pair"), 9 * 3 + 6 * 7 * 2)
        self.assertEqual(kinds.count("stack"), 4)
        self.assertEqual(len(full), 140)
        by_name = {v.name: v for v in full}
        for v in full:
            if v.kind == "pair" and len(v.layers) > 1:
                self.assertEqual(by_name[v.twin].kind, "own")
                self.assertEqual(by_name[v.twin].target, v.target)
                self.assertEqual(by_name[v.twin].rank, v.rank)
        self.assertEqual(by_name["q>v_all_r32"].twin, by_name["k>v_all_r32"].twin)   # same widths, one own variant
        self.assertEqual(len(q.surgery_plan("quick", shapes)), 4)
        self.assertEqual(q.surgery_plan("off", shapes), [])
        with self.assertRaises(ValueError):
            q.surgery_plan("some", shapes)
        cross = q.cross_variants([[8, 10]])
        self.assertEqual(len(cross), 12)
        self.assertEqual({(v.source_layer, v.layers) for v in cross}, {(8, (10,)), (10, (8,))})

    def test_points(self):
        bounds = [(0, 406), (406, 863), (863, 1407), (1407, 1443), (1443, 1463)]
        self.assertEqual(q.parse_points("stages", bounds, 1463), (0, 406, 863, 1407, 1443))
        self.assertEqual(q.parse_points("stages", bounds, 2), (0,))
        self.assertEqual(q.parse_points("final", bounds, 1463), ())
        self.assertEqual(q.parse_points("5, 900,3000", bounds, 1463), (5, 900))


class TestBench(unittest.TestCase):
    def test_shapes_from_the_repo(self):
        groups, heads, dim = qkv_gemm_bench.layer_groups()
        self.assertEqual((heads, dim), (4, 512))
        self.assertEqual(groups, {"narrow": ((0, 2, 5), 64, 128, True), "half_v": ((1, 8), 64, 64, False),
                                  "wide": ((3, 10), 128, 128, False)})
        self.assertEqual(qkv_gemm_bench.gemm_plan(4, 64, 128, True), ([512, 512], 1024))       # paired: Q/K and V
        self.assertEqual(qkv_gemm_bench.gemm_plan(4, 64, 128, True, "v", 32), ([544], 544))
        self.assertEqual(qkv_gemm_bench.gemm_plan(4, 64, 128, True, "k", 32), ([288, 512], 800))
        self.assertEqual(qkv_gemm_bench.gemm_plan(4, 128, 128, False), ([1536], 1536))
        self.assertEqual(qkv_gemm_bench.gemm_plan(4, 128, 128, False, "qkv", 256), ([256], 256))
        self.assertEqual(qkv_gemm_bench.launcher_env()["TAPER_BATCH_UNITS"], "20")

    def test_run_microbatches_match_the_port(self):
        env = {k: v for k, v in os.environ.items() if k not in qkv_gemm_bench.launcher_env()}
        code = "from tools import qkv_gemm_bench as b; c = b.run_microbatches(); print(sorted(c.items()), sum(t * n for t, n in c.items()))"
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.split("]")[-1].strip(), "401342464")
        self.assertIn("(16384, ", out.stdout)
        self.assertIn("(20480, 576)", out.stdout)      # the taper: 36 steps x 16 microbatches
        self.assertIn("(24576, 8704)", out.stdout)     # stage 2: 544 steps x 16


class FakeRun:
    """A stand-in for the model: per layer a fixed token stream per chunk (layers listed in `shared` read the same
    stream, as 8 and 10 do); the eval 'forward' adds each layer's x^T x and sample into the capture buffers (as the
    compiled eval branch does) and returns a loss that grows with how far the banks' Q/K/V moved on those tokens."""

    def __init__(self, shapes, head_dim, dim, chunks, tokens, shared=()):
        self.shapes, self.head_dim = shapes, head_dim
        heads = shapes[0].heads
        self.qk_bank = nn.Parameter(torch.randn(len(shapes) * heads + 2, 2 * head_dim, dim).bfloat16())
        self.vo_bank = nn.Parameter(torch.randn(2 * len(shapes) + 2, heads * head_dim, dim).bfloat16())
        self.orig = (self.qk_bank.detach().clone(), self.vo_bank.detach().clone())
        self.modules = {s.layer: empty_buffers(nn.Module()) for s in shapes}
        q.attach(self.modules.values(), dim, torch.device("cpu"))
        mix = torch.linalg.cholesky(spd(dim, 21)).float()
        stream = lambda c, layer: (torch.randn(tokens, dim, generator=torch.Generator().manual_seed(100 * c + layer))  # noqa: E731
                                   @ mix.T).bfloat16()
        self.x = [[stream(c, shared[0] if s.layer in shared else s.layer) for s in shapes] for c in range(chunks)]

    def forward(self, chunk):
        loss = torch.zeros((), dtype=F64)
        for i, s in enumerate(self.shapes):
            x = self.x[chunk][i]
            m = self.modules[s.layer]
            q.accumulate(x, m.qkv_sigma, m.qkv_count, m.qkv_sample)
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
        run = FakeRun(shapes, hd, dim, chunks=5, tokens=tokens, shared=(1, 3))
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
            self.assertEqual(records[2]["shared_input"], [[1, 3]])
            self.assertEqual(set(records[2]["cross"]), {"1>3", "3>1"})
            layer3 = records[2]["layers"]["3"]
            self.assertEqual(set(layer3["pairs"]), {f"{s}>{t}" for s, t in q.PAIRS})
            self.assertEqual(set(layer3["stacks"]), set(q.STACKS))
            self.assertIn("o_weighted", layer3["pairs"]["qk>v"])
            self.assertEqual(set(layer3["pairs"]["v>k"]["token_cos"]), {str(r) for r in q.KEEP_RANKS})
            surgery = records[3]
            self.assertTrue(surgery["restore_exact"] and surgery["restore_ok"])
            self.assertTrue(surgery["check_ok"])
            self.assertEqual(surgery["eval_noise_mnat"], 0.0)
            by_name = {v["name"]: v for v in surgery["variants"]}
            self.assertLess(abs(by_name["check_k>v_full"]["dloss_mnat"]), 1e-6)
            self.assertEqual({v["kind"] for v in surgery["variants"]}, {"check", "pair", "own", "stack", "cross"})
            self.assertEqual(len([v for v in surgery["variants"] if v["kind"] == "cross"]), 12)
            # A lossy merge raises the loss, a richer correction less so.
            self.assertGreater(by_name["k>v_all_r0"]["dloss_mnat"], by_name["k>v_all_r128"]["dloss_mnat"])
            self.assertGreater(by_name["k>v_all_r0"]["dloss_mnat"], 0)
            # The merge test writes exactly the held-out fits the report scores (up to the bank's bf16 rounding).
            for name, layer, pair, rank in (("k>v_L3_r0", "3", "k>v", 0), ("q>k_L0_r64", "0", "q>k", 64),
                                            ("qk>v_all_r32", "1", "qk>v", 32)):
                reported = records[2]["layers"][layer]["pairs"][pair]["corrected_eval"][q.RANKS.index(rank)]
                self.assertAlmostEqual(by_name[name]["predicted_unexplained"][layer], reported, delta=0.02 * reported + 1e-4)
            self.assertTrue(torch.equal(run.qk_bank.data, run.orig[0]))
            self.assertTrue(torch.equal(run.vo_bank.data, run.orig[1]))
            saved = sorted(p.name for p in Path(tmp).glob("*.pt"))
            self.assertEqual(saved, ["qkv-diag-t_s1-step10-chunks.pt", "qkv-diag-t_s1-step25-chunks.pt",
                                     "qkv-diag-t_s1-step25-heldout.pt"])
            blob = torch.load(Path(tmp) / saved[0])
            self.assertEqual(set(blob["weights"][3]), {"q", "k", "v", "o"})
            self.assertEqual(blob["sample"][3].shape, (q.SAMPLE_ROWS, dim))
            self.assertLess(blob["weights"][3]["q"].untyped_storage().nbytes(), run.qk_bank.untyped_storage().nbytes())
            self.assertTrue(any(s.startswith("QKV_DIAG run points=0,10,20,final chunks=2") for s in lines))
            self.assertTrue(any(s.startswith("QKV_SURGERY done variants=") and "restore_ok=True check_ok=True" in s
                                for s in lines))
            with redirect_stdout(io.StringIO()):
                text = qkv_diag_summary.main([str(diag.path)])
            for header in ("== 1. Maps", "== 2. Map per head", "== 3. Shared codes", "== 4. Cheapest", "== 5. Shared-input",
                           "== 6. Over training", "== 7. Merge test", "Stability:"):
                self.assertIn(header, text)
            self.assertIn("own_v_as_k>v_r32", text)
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
        # The capture sits in the eval branch only, behind the (default None) buffers.
        for name in ("qkv_sigma", "qkv_count", "qkv_sample"):
            self.assertIn(f'self.register_buffer("{name}", None, persistent=False)', attention)
        eval_branch = attention[attention.index("# Validation (no_grad)"):attention.index("qkv = F.linear(x, qkv_weight)")]
        self.assertIn("if self.qkv_sigma is not None:\n                qkv_diag.accumulate(x[0], self.qkv_sigma, "
                      "self.qkv_count, self.qkv_sample)", eval_branch)
        self.assertEqual(attention.count("qkv_diag.accumulate("), 1)

    def test_config(self):
        code = ("from track_1_short.portable import config as c; "
                "print(c.QKV_DIAG, c.QKV_DIAG_STEPS, c.QKV_DIAG_BATCHES, c.QKV_DIAG_SURGERY)")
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
