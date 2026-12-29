"""CPU tests of the Chorus n-gram value read (track_1_short/portable/chorus.py) and its wiring."""
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from track_1_short.portable import chorus

H, HD, DIM = 6, 128, 768
V_DIMS = (128, 64)  # layers 2 and 8


def stub(mode):
    model = torch.nn.Module()
    model.num_heads, model.ngram_dim, model.device = H, DIM, "cpu"
    chorus.init_read(model, mode, V_DIMS)
    return model


def reference(z, head, gate_w, weight, v_dim):
    """fp64 Eq. 4 with the value-embedding gate: per head g_h * r_h, padded to 128 per head."""
    z, head, gate_w = z.double(), head.double(), gate_w.double()
    g = 2 * torch.sigmoid(torch.cat([head, z[..., :6]], -1) @ gate_w.T)          # [B, T, H]
    if weight.dim() == 1:
        r = z.view(*z.shape[:2], H, HD) * weight.double()[:, None]
    else:
        r = (z @ weight.double().T).view(*z.shape[:2], H, v_dim)
        r = torch.cat([r, r.new_zeros(*r.shape[:3], HD - v_dim)], -1)
    return g[..., None] * r


class ChorusTests(unittest.TestCase):
    def test_config_knob(self):
        def cfg(**env):
            with patch.dict(os.environ, env, clear=True):
                return runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))
        self.assertFalse(cfg(PORTABLE="1")["CHORUS"])
        self.assertFalse(cfg(RTX_CHORUS="proj")["CHORUS"])  # port knobs only under PORTABLE
        for mode in ("identity", "proj", "lowrank", "fp8", "stacked"):
            c = cfg(PORTABLE="1", RTX_CHORUS=mode)
            self.assertTrue(c["CHORUS"])
            self.assertEqual(c["CHORUS_MODE"], mode)
        for bad in ("1", "both", "Identity"):
            with self.assertRaises(ValueError):
                cfg(PORTABLE="1", RTX_CHORUS=bad)

    def test_init_is_zero_and_draws_no_rng(self):
        state = torch.random.get_rng_state()
        a, b = stub("identity"), stub("proj")
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(chorus.used_params(a), 156)
        self.assertEqual(chorus.used_params(b), 884_880)
        self.assertEqual(tuple(b.chorus_proj.shape), (2, 768, 768))
        self.assertEqual((a.chorus_gate.dtype, a.chorus_scale.dtype, b.chorus_proj.dtype),
                         (torch.bfloat16, torch.float32, torch.bfloat16))
        self.assertEqual(chorus.labels(a), ("chorus_gate", "chorus_scale"))
        self.assertEqual(chorus.labels(b), ("chorus_gate", "chorus_proj"))
        reads = chorus.weights(b)
        self.assertEqual(sorted(reads), [2, 8])
        self.assertEqual(tuple(reads[8][1].shape), (384, 768))  # layer 8: 6 heads x 64
        z, head = torch.randn(1, 9, DIM).bfloat16(), torch.randn(1, 9, 6).bfloat16()
        for m in (a, b):
            for layer, (g, r) in chorus.weights(m).items():
                self.assertEqual(chorus.read(z, head, g, r, HD).abs().max().item(), 0.0)  # step 0 = control

    def test_read_matches_fp64(self):
        torch.manual_seed(0)
        z, head = torch.randn(2, 17, DIM), torch.randn(2, 17, 6)
        gate_w = 0.5 * torch.randn(H, 12)
        for weight, v_dim in ((torch.randn(H), 128), (0.05 * torch.randn(H * 128, DIM), 128),
                              (0.05 * torch.randn(H * 64, DIM), 64)):
            got = chorus.read(z.double(), head.double(), gate_w.double(), weight.double(), HD)
            torch.testing.assert_close(got, reference(z, head, gate_w, weight, v_dim), rtol=1e-10, atol=1e-10)
            low = chorus.read(z.bfloat16(), head.bfloat16(), gate_w.bfloat16(),
                              weight if weight.dim() == 1 else weight.bfloat16(), HD).double()
            ref = reference(z, head, gate_w, weight, v_dim)
            self.assertLess(((low - ref).norm() / ref.norm()).item(), 0.02)
            if v_dim == 64:
                self.assertEqual(got[..., 64:].abs().max().item(), 0.0)

    def test_heads_and_tokens_are_independent(self):
        torch.manual_seed(1)
        z, head = torch.randn(1, 5, DIM, dtype=torch.float64), torch.randn(1, 5, 6, dtype=torch.float64)
        gate_w, scale = torch.randn(H, 12, dtype=torch.float64), torch.randn(H, dtype=torch.float64)
        base = chorus.read(z, head, gate_w, scale, HD)
        z2 = z.clone()
        z2[0, 3, 2 * HD + 7] += 1.0  # head 2's channel of token 3, outside the gate's 6 channels
        out = chorus.read(z2, head, gate_w, scale, HD)
        changed = (out - base).abs().sum(-1)[0]  # [T, H]
        self.assertEqual(torch.nonzero(changed).tolist(), [[3, 2]])

    def test_gradients_at_init(self):
        """The zero read gets a gradient at step 0; the gate's gradient starts at zero (like zero-init P)."""
        torch.manual_seed(2)
        z, head = torch.randn(1, 7, DIM).bfloat16(), torch.randn(1, 7, 6).bfloat16()
        for mode in ("identity", "proj"):
            m = stub(mode)
            g, r = chorus.weights(m)[8]
            out = chorus.read(z, head, g, r, HD)
            (out.float() * torch.randn(out.shape)).sum().backward()
            read_param = m.chorus_scale if mode == "identity" else m.chorus_proj
            self.assertGreater(read_param.grad[1].float().abs().sum().item(), 0)
            self.assertEqual(read_param.grad[0].float().abs().sum().item(), 0)  # layer 2 not read here
            self.assertEqual(m.chorus_gate.grad.float().abs().sum().item(), 0)
            if mode == "proj":
                self.assertEqual(m.chorus_proj.grad[1, 384:].float().abs().sum().item(), 0)

    def test_check_learned(self):
        for mode in ("identity", "proj"):
            m = stub(mode)
            with self.assertRaisesRegex(RuntimeError, "Inactive"):
                chorus.check_learned(m, print)
            with torch.no_grad():
                (m.chorus_scale if mode == "identity" else m.chorus_proj)[:, :1].fill_(0.25)
            lines = []
            chorus.check_learned(m, lambda s, console=False: lines.append(s))
            self.assertEqual(lines[-1], f"CHORUS_CHECK learned=1 mode={mode} layers=2,8")
            self.assertTrue(lines[0].startswith("chorus L2_read_max=0.25 L2_gate_max=0 L8_read_max=0.25"))
            with torch.no_grad():
                m.chorus_gate[0, 0, 0] = float("nan")
            with self.assertRaisesRegex(RuntimeError, "nonfinite"):
                chorus.check_learned(m, print)
        self.assertEqual(chorus.startup_line(stub("proj")), "RTX_CHORUS mode=proj layers=2,8 heads=6 params=884880")

    def test_wiring(self):
        gpt = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
        # Created after CPLM (the last RNG draw), read on the value-embedding path of layers 2 and 8 only.
        self.assertLess(gpt.index("self.init_cplm(model_dim)\n        if portable_config.CHORUS:"),
                        gpt.index("# Auto-label parameters"))
        self.assertIn("chorus_reads = chorus.weights(self) if portable_config.CHORUS else {}", gpt)
        prep = gpt.index("chorus_prep = chorus.prepare(self, x0_bigram) if portable_config.CHORUS else None")
        add = gpt.index("aux_v = chorus.value_add(self, ve_gate_out, ve_view, x0_bigram, ve_gate_head, *chorus_reads[i],")
        self.assertLess(gpt.index("x0_bigram = ngram_embedding("), prep)
        self.assertLess(prep, add)
        self.assertLess(gpt.index("ve_view = ve[i].view(B, T, self.num_heads, self.head_dim)\n                    if i in chorus_reads:"), add)
        self.assertLess(add, gpt.index("aux_v = ve_gate_out * ve_view\n"))  # the other value-embedding layers: #422's
        self.assertLess(gpt.index("elif ve[i] is not None:"), add)
        self.assertEqual(gpt.count("chorus.value_add("), 1)
        self.assertEqual(gpt.count("chorus.read("), 0)
        self.assertEqual(chorus.LAYERS, (2, 8))
        for layer in chorus.LAYERS:  # both have a gated value embedding, hence ve_gate_head
            self.assertIn(str(layer), gpt.split("VALUE_EMBED_GATE_LAYERS = ")[1].split("\n")[0])
        training = (ROOT / "track_1_short/training.py").read_text(encoding="utf-8")
        self.assertIn('"chorus_proj": dict(self.param_table["mudd_w1"])', training)
        self.assertIn('"chorus_scale": dict(self.param_table["ve_gate_bank"], wd_mul=0.0)', training)
        for label in ("chorus_up", "chorus_down"):
            self.assertIn(f'"{label}": dict(self.param_table["mudd_w1"])', training)
        trainer = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        self.assertIn("print0(chorus.startup_line(model), console=True)", trainer)
        self.assertIn("if last_step and full_run and rtx.CHORUS:", trainer)


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


class LowRankAndFp8Tests(unittest.TestCase):
    """lowrank (P = U V, rank 128) and fp8 (proj in fp8 GEMMs); user decisions 2026-12-27."""

    def test_lowrank_init(self):
        state = torch.random.get_rng_state()
        m = stub("lowrank")
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))   # private generator for V
        self.assertEqual(chorus.used_params(m), 344_208)
        self.assertEqual(chorus.labels(m), ("chorus_gate", "chorus_up", "chorus_down"))
        self.assertEqual((tuple(m.chorus_up.shape), tuple(m.chorus_down.shape)), ((2, 768, 128), (2, 128, 768)))
        self.assertEqual(m.chorus_up.abs().max().item(), 0.0)
        for v in m.chorus_down.float():
            torch.testing.assert_close(v @ v.T, torch.eye(128), atol=0.02, rtol=0)  # orthonormal rows (bf16)
        self.assertFalse(torch.equal(m.chorus_down[0], m.chorus_down[1]))
        self.assertTrue(torch.equal(m.chorus_down, stub("lowrank").chorus_down))  # same start every run
        self.assertEqual(chorus.startup_line(m), "RTX_CHORUS mode=lowrank rank=128 layers=2,8 heads=6 params=344208")
        torch.manual_seed(3)
        z, head = torch.randn(1, 7, DIM).bfloat16(), torch.randn(1, 7, 6).bfloat16()
        g, r = chorus.weights(m)[8]
        self.assertEqual(tuple(r[1].shape), (384, 128))
        out = chorus.read(z, head, g, r, HD)
        self.assertEqual(out.abs().max().item(), 0.0)  # step 0 = control
        (out.float() * torch.randn(out.shape)).sum().backward()
        self.assertGreater(m.chorus_up.grad[1, :384].float().abs().sum().item(), 0)   # U learns first
        self.assertEqual(m.chorus_up.grad[1, 384:].float().abs().sum().item(), 0)
        self.assertEqual(m.chorus_down.grad.float().abs().sum().item(), 0)           # V waits for U

    def test_lowrank_matches_fp64(self):
        torch.manual_seed(4)
        z, head, gate_w = torch.randn(2, 11, DIM), torch.randn(2, 11, 6), 0.5 * torch.randn(H, 12)
        for v_dim in (128, 64):
            up, down = 0.1 * torch.randn(H * v_dim, 128), torch.randn(128, DIM) / 28
            got = chorus.read(z.double(), head.double(), gate_w.double(), ("lowrank", up.double(), down.double()), HD)
            ref = reference(z, head, gate_w, up.double() @ down.double(), v_dim)
            torch.testing.assert_close(got, ref, rtol=1e-10, atol=1e-10)

    def test_quantize(self):
        zero, s = chorus.quantize(torch.zeros(4, 16, dtype=torch.bfloat16), chorus.E4M3)
        self.assertEqual((zero.float().abs().max().item(), zero.dtype), (0.0, chorus.E4M3))
        self.assertGreater(s.item(), 0)   # clamped: no 0/0
        torch.manual_seed(5)
        x = torch.randn(64, 96)
        for fmt, bound in ((chorus.E4M3, 0.04), (chorus.E5M2, 0.08)):
            q, s = chorus.quantize(x, fmt)
            self.assertEqual(q.dtype, fmt)
            self.assertAlmostEqual(q.float().abs().max().item() * s.item(), x.abs().max().item(), places=4)
            self.assertLess(rel(q.float() * s, x), bound)

    def test_fp8_matches_proj(self):
        """CPU emulation of the fp8 path (same quantization, fp32 product) against the fp64 proj read."""
        torch.manual_seed(6)
        m = stub("fp8")
        self.assertEqual((chorus.used_params(m), chorus.labels(m)), (884_880, ("chorus_gate", "chorus_proj")))
        self.assertIsNone(chorus.prepare(stub("proj"), torch.zeros(1, 4, DIM)))
        z, head, gate_w = torch.randn(1, 32, DIM), torch.randn(1, 32, 6), 0.5 * torch.randn(H, 12)
        for v_dim in (128, 64):
            w = 0.05 * torch.randn(H * v_dim, DIM)
            zb, wb = z.bfloat16().requires_grad_(), w.bfloat16().requires_grad_()
            prep = chorus.prepare(m, zb)
            got = chorus.read(zb, head.bfloat16(), gate_w.bfloat16(), ("fp8", wb), HD, prep)
            zr, wr = z.double().requires_grad_(), w.double().requires_grad_()
            ref = reference(zr, head, gate_w, wr, v_dim)
            self.assertLess(rel(got, ref), 0.06)
            seed = torch.randn(ref.shape, dtype=torch.float64)
            (got.double() * seed).sum().backward()
            (ref * seed).sum().backward()
            self.assertLess(rel(wb.grad, wr.grad), 0.1)
            self.assertLess(rel(zb.grad, zr.grad), 0.1)
            if v_dim == 64:
                self.assertEqual(got[..., 64:].abs().max().item(), 0.0)

    def test_fp8_zero_start(self):
        torch.manual_seed(7)
        m = stub("fp8")
        z, head = torch.randn(1, 16, DIM).bfloat16(), torch.randn(1, 16, 6).bfloat16()
        g, r = chorus.weights(m)[2]
        self.assertEqual(r[0], "fp8")
        out = chorus.read(z, head, g, r, HD, chorus.prepare(m, z))
        self.assertEqual(out.abs().max().item(), 0.0)  # step 0 = control
        (out.float() * torch.randn(out.shape)).sum().backward()
        self.assertGreater(m.chorus_proj.grad[0].float().abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(m.chorus_proj.grad.float()).all())

    def test_check_learned_lowrank(self):
        m = stub("lowrank")
        with self.assertRaisesRegex(RuntimeError, "Inactive"):
            chorus.check_learned(m, print)
        with torch.no_grad():
            m.chorus_up[:, :1].fill_(0.5)
        lines = []
        chorus.check_learned(m, lambda s, console=False: lines.append(s))
        self.assertEqual(lines[-1], "CHORUS_CHECK learned=1 mode=lowrank layers=2,8")
        with torch.no_grad():
            m.chorus_down[1, 0, 0] = float("inf")
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            chorus.check_learned(m, print)

    def test_stacked_equals_proj(self):
        """stacked is proj's math in one GEMM: same reads, same gradients, the same parameter count."""
        torch.manual_seed(9)
        p, s = stub("proj"), stub("stacked")
        self.assertEqual(tuple(s.chorus_proj.shape), (1152, 768))
        self.assertEqual((chorus.used_params(s), chorus.labels(s)), (884_880, ("chorus_gate", "chorus_proj")))
        self.assertEqual(chorus.startup_line(s), "RTX_CHORUS mode=stacked layers=2,8 heads=6 params=884880")
        z0 = torch.randn(1, 4, DIM).bfloat16()
        for layer, (g, r) in chorus.weights(s).items():   # zero start = control
            self.assertEqual(chorus.read(z0, z0[..., :6], g, r, HD, chorus.prepare(s, z0)).abs().max().item(), 0.0)
        p2, p8 = 0.05 * torch.randn(768, DIM), 0.05 * torch.randn(384, DIM)
        gate = 0.5 * torch.randn(2, H, 12)
        with torch.no_grad():
            for m in (p, s):
                m.chorus_gate.copy_(gate.double())
            p.chorus_proj[0].copy_(p2.double()); p.chorus_proj[1, :384].copy_(p8.double())
            s.chorus_proj.copy_(torch.cat([p2, p8]).double())
        z, head = torch.randn(2, 9, DIM), torch.randn(2, 9, 6)
        grads, outs = [], []
        for m in (p, s):
            m.double()
            zz = z.double().requires_grad_()
            prep = chorus.prepare(m, zz)
            out = torch.stack([chorus.read(zz, head.double(), *chorus.weights(m)[l], HD, prep) for l in chorus.LAYERS])
            (out * torch.linspace(-1, 1, out.numel(), dtype=torch.float64).view(out.shape)).sum().backward()
            outs.append(out)
            grads.append((zz.grad, m.chorus_gate.grad,
                          torch.cat([m.chorus_proj.grad[0], m.chorus_proj.grad[1, :384]]) if m is p else m.chorus_proj.grad))
        torch.testing.assert_close(outs[1], outs[0], rtol=1e-12, atol=1e-12)
        for a, b in zip(*grads):
            torch.testing.assert_close(b, a, rtol=1e-12, atol=1e-12)
        lines = []
        chorus.check_learned(s, lambda t, console=False: lines.append(t))
        self.assertEqual(lines[-1], "CHORUS_CHECK learned=1 mode=stacked layers=2,8")
        with torch.no_grad():
            s.chorus_proj[768:].zero_()   # layer 8's rows idle
        with self.assertRaisesRegex(RuntimeError, "Inactive"):
            chorus.check_learned(s, print)

    def test_every_mode_compiles_as_one_graph(self):
        """Regression (2026-12-28): stacked's bounds came from a tensor's .tolist(), a data-dependent size that
        failed the 5090 smoke check. weights + prepare + read must trace as one graph in every mode."""
        torch._dynamo.reset()
        for mode in chorus.MODES:
            with self.subTest(mode=mode):
                m = stub(mode)
                if mode == "stacked":
                    self.assertTrue(all(type(v) is int for ab in chorus._stacked_bounds(m) for v in ab))

                def f(z, head):
                    prep = chorus.prepare(m, z)
                    return [chorus.read(z, head, *r, HD, prep) for r in chorus.weights(m).values()]

                z, head = torch.randn(1, 4, DIM).bfloat16(), torch.randn(1, 4, 6).bfloat16()
                with patch.object(torch._dynamo.config, "capture_scalar_outputs", True):
                    got = torch.compile(f, backend="eager", fullgraph=True)(z, head)
                for a, b in zip(got, f(z, head)):
                    torch.testing.assert_close(a, b)
                torch._dynamo.reset()

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
                         "needs a GPU with fp8 GEMMs (sm89+)")
    def test_fp8_gpu_matches_emulation(self):
        """On the GPU: _scaled_mm against the CPU emulation, forward and both gradients."""
        torch.manual_seed(8)
        z, w = torch.randn(256, DIM).bfloat16(), (0.05 * torch.randn(768, DIM)).bfloat16()
        outs = []
        for dev in ("cpu", "cuda"):
            zd, wd = z.to(dev).requires_grad_(), w.to(dev).requires_grad_()
            zf, zs = chorus.quantize(zd.detach(), chorus.E4M3)
            y = chorus.F8Linear.apply(zd, wd, zf, zf.t().contiguous(), zs)
            y.float().square().sum().backward()
            outs.append([t.detach().float().cpu() for t in (y, zd.grad, wd.grad)])
        for cpu, gpu in zip(*outs):
            self.assertLess(rel(gpu, cpu), 0.02)


if __name__ == "__main__":
    unittest.main()
