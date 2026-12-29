"""CPU tests of the Chorus speed variants (portable/chorus.py: layers, narrow, fused, scale=static; docs/chorus.md).

The fused kernel itself is Triton (GPU only): here the custom ops run their fp32 reference, which the trainer checks the
kernel against at start-up (chorus.check_fused_kernel).
"""
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from track_1_short.portable import chorus  # noqa: E402

H, HD, DIM = 6, 128, 768
V_OF = {2: 128, 8: 64}


def stub(mode, layers=(2, 8), device="cpu", **kw):
    model = torch.nn.Module()
    model.num_heads, model.ngram_dim, model.device = H, DIM, device
    chorus.init_read(model, mode, [V_OF[l] for l in layers], layers=layers, **kw)
    return model


def filled(m, seed=0, std=0.05):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        m.chorus_proj.copy_(std * torch.randn(m.chorus_proj.shape, generator=gen))
        m.chorus_gate.copy_(0.5 * torch.randn(m.chorus_gate.shape, generator=gen))
    return m


def inputs(T=32, seed=1, dtype=torch.float32):
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(1, T, DIM, generator=gen).to(dtype)
    head = torch.randn(1, T, 6, generator=gen).to(dtype)
    ve_gate = (2 * torch.sigmoid(torch.randn(1, T, H, 1, generator=gen))).to(dtype)
    ve_view = torch.randn(1, T, H, HD, generator=gen).to(dtype)
    return z, head, ve_gate, ve_view


def aux(m, z, head, ve_gate, ve_view):
    """value_add for every read layer, sliced to what attention reads (the leading v_dim channels per head)."""
    prep = chorus.prepare(m, z)
    out = {}
    for layer, (g, r) in chorus.weights(m).items():
        a = chorus.value_add(m, ve_gate, ve_view, z, head, g, r, HD, prep)
        out[layer] = a[..., :V_OF[layer]]
    return out


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


class KnobTests(unittest.TestCase):
    def cfg(self, **env):
        with patch.dict(os.environ, {"PORTABLE": "1", **env}, clear=True):
            return runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))

    def test_defaults_and_values(self):
        c = self.cfg(RTX_CHORUS="fp8")
        self.assertEqual((c["CHORUS_LAYERS"], c["CHORUS_NARROW"], c["CHORUS_FUSED"], c["CHORUS_SCALE"]),
                         ((2, 8), False, False, "dynamic"))
        c = self.cfg(RTX_CHORUS="fp8", RTX_CHORUS_LAYERS="8", RTX_CHORUS_FUSED="1", RTX_CHORUS_SCALE="static")
        self.assertEqual((c["CHORUS_LAYERS"], c["CHORUS_FUSED"], c["CHORUS_SCALE"]), ((8,), True, "static"))
        self.assertEqual(self.cfg(RTX_CHORUS="proj", RTX_CHORUS_LAYERS="2")["CHORUS_LAYERS"], (2,))
        for env in ({"RTX_CHORUS_LAYERS": "8,2"}, {"RTX_CHORUS_LAYERS": "3"}, {"RTX_CHORUS_SCALE": "delayed"},
                    {"RTX_CHORUS_FUSED": "yes"}, {"RTX_CHORUS_NARROW": "2"}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                self.cfg(RTX_CHORUS="fp8", **env)
        for env in ({"RTX_CHORUS": "lowrank", "RTX_CHORUS_FUSED": "1"}, {"RTX_CHORUS": "proj", "RTX_CHORUS_SCALE": "static"},
                    {"RTX_CHORUS": "stacked", "RTX_CHORUS_LAYERS": "8"}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                self.cfg(**env)


class LayerTests(unittest.TestCase):
    def test_one_layer(self):
        for layers, params in (((2,), 589_896), ((8,), 294_984)):
            for mode in ("proj", "fp8"):
                m = stub(mode, layers)
                self.assertEqual(tuple(m.chorus_gate.shape), (1, H, 12))
                self.assertEqual(chorus.used_params(m), params)
                self.assertEqual(sorted(chorus.weights(m)), list(layers))
                self.assertEqual(chorus.startup_line(m),
                                 f"RTX_CHORUS mode={mode} layers={layers[0]} heads=6 params={params}")
                with torch.no_grad():
                    m.chorus_proj.fill_(0.25)
                lines = []
                chorus.check_learned(m, lambda s, console=False: lines.append(s))
                self.assertEqual(lines[-1], f"CHORUS_CHECK learned=1 mode={mode} layers={layers[0]}")
        self.assertEqual(chorus.startup_line(stub("fp8")), "RTX_CHORUS mode=fp8 layers=2,8 heads=6 params=884880")
        self.assertEqual(chorus.startup_line(stub("fp8", narrow=True)),
                         "RTX_CHORUS mode=fp8 layers=2,8 heads=6 params=884880 narrow=1")
        self.assertEqual(chorus.startup_line(stub("fp8", fused=True, scale="static")),
                         "RTX_CHORUS mode=fp8 layers=2,8 heads=6 params=884880 fused=1 scale=static")
        with self.assertRaises(AssertionError):
            stub("lowrank", (8,))

    def test_one_layer_reads_like_both(self):
        """A one-layer read is the two-layer read restricted to that layer (same weights)."""
        both = filled(stub("proj"))
        z, head, ve_gate, ve_view = inputs(dtype=torch.float64)
        for k, layer in enumerate((2, 8)):
            one = stub("proj", (layer,))
            with torch.no_grad():
                one.chorus_proj.copy_(both.chorus_proj[k:k + 1, :one.chorus_proj.size(1)])
                one.chorus_gate.copy_(both.chorus_gate[k:k + 1])
            want = aux(both.double(), z, head, ve_gate, ve_view)[layer]
            torch.testing.assert_close(aux(one.double(), z, head, ve_gate, ve_view)[layer], want)


class NarrowFusedTests(unittest.TestCase):
    def _grads(self, m, dtype):
        z, head, ve_gate, ve_view = inputs(dtype=dtype)
        leaves = [t.requires_grad_() for t in (z, ve_gate, ve_view)]
        outs = aux(m, z, head, ve_gate, ve_view)
        seed = torch.Generator().manual_seed(3)
        loss = sum((o.double() * torch.randn(o.shape, generator=seed, dtype=torch.float64)).sum() for o in outs.values())
        loss.backward()
        return outs, [t.grad for t in leaves] + [m.chorus_proj.grad, m.chorus_gate.grad]

    def test_narrow_and_fused_equal_the_padded_read(self):
        """The same math as the runs so far: proj in fp64 (exact up to rounding), fp8 in bf16 (the same quantized GEMMs)."""
        for mode, dtype, tol in (("proj", torch.float64, 1e-12), ("fp8", torch.bfloat16, 0.02)):
            base_out, base_grads = self._grads(filled(stub(mode)).to(dtype), dtype)
            for kw in ({"narrow": True}, {"fused": True}):
                with self.subTest(mode=mode, **kw):
                    m = filled(stub(mode, **kw)).to(dtype)
                    out, grads = self._grads(m, dtype)
                    for layer in (2, 8):
                        self.assertEqual(out[layer].shape[-1], V_OF[layer])
                        self.assertLess(rel(out[layer], base_out[layer]), tol)
                    for name, a, b in zip(("z", "ve_gate", "ve", "P", "gate"), grads, base_grads):
                        self.assertLess(rel(a, b), tol, name)
                    self.assertEqual(grads[2][..., 64:].abs().sum().item() == 0, False)  # layer 2 reads all 128
        m = stub("proj", narrow=True)
        z, head, ve_gate, ve_view = inputs(dtype=torch.bfloat16)
        a8 = chorus.value_add(m, ve_gate, ve_view, z, head, *chorus.weights(m)[8], HD)
        self.assertEqual(tuple(a8.shape), (1, 32, H, 64))   # aux_v reaches attention 64 wide: no pad

    def test_fused_backward_reference_is_the_gradient(self):
        """gated_add_backward_reference against autograd of gated_add_reference's math, fp64."""
        gen = torch.Generator().manual_seed(5)
        T = 9
        for v in (128, 64):
            ins = [torch.randn(T, H, generator=gen, dtype=torch.float64), torch.randn(T, H * HD, generator=gen, dtype=torch.float64),
                   torch.randn(T, H, generator=gen, dtype=torch.float64), torch.randn(T, H * v, generator=gen, dtype=torch.float64)]
            leaves = [x.clone().requires_grad_() for x in ins]
            veg, ve, g, r = leaves
            out = veg[..., None] * ve.view(T, H, HD)[..., :v] + g[..., None] * r.view(T, H, v)
            grad = torch.randn(T, H * v, generator=gen, dtype=torch.float64)
            out.reshape(T, -1).backward(grad)
            got = chorus.gated_add_backward_reference(grad, *ins, v)
            for a, b in zip(got, leaves):
                torch.testing.assert_close(a, b.grad)
            if v == 64:
                self.assertEqual(got[1].view(T, H, HD)[..., 64:].abs().sum().item(), 0.0)

    def test_fused_check_plumbing(self):
        self.assertIsNone(chorus.check_fused_kernel(torch.device("cpu"), tokens=70))
        source = (ROOT / "track_1_short/portable/chorus_kernels.py").read_text(encoding="utf-8")
        for needle in ("def _forward_kernel(", "def _backward_kernel(", "if V < D:", "tl.sum(grad * ve, axis=1)",
                       "tl.sum(grad * r, axis=1)"):
            self.assertIn(needle, source)


class StaticScaleTests(unittest.TestCase):
    def test_static_gradient_matches_fp64_without_amax(self):
        torch.manual_seed(6)
        z, w = torch.randn(64, DIM), 0.05 * torch.randn(H * 128, DIM)
        grad = 0.05 * torch.randn(64, H * 128)   # |grad| well inside the static range (saturates beyond 2)
        zr, wr = z.double().requires_grad_(), w.double().requires_grad_()
        (zr @ wr.T).backward(grad.double())
        results = {}
        for scale in ("dynamic", "static"):
            m = stub("fp8", scale=scale)
            zb, wb = z.bfloat16().requires_grad_(), w.bfloat16().requires_grad_()
            prep = chorus.prepare(m, zb)
            self.assertEqual(len(prep), 4 if scale == "static" else 3)
            y = chorus.F8Linear.apply(zb, wb, *prep)
            calls = []
            real = chorus.quantize
            with patch.object(chorus, "quantize", lambda x, fmt: (calls.append(fmt), real(x, fmt))[1]):
                y.backward(grad.bfloat16())
            results[scale] = (zb.grad, wb.grad, calls)
        self.assertEqual(results["dynamic"][2], [chorus.E5M2])   # the amax pass the static scale removes
        self.assertEqual(results["static"][2], [])
        for scale, (dz, dw, _) in results.items():
            self.assertLess(rel(dz, zr.grad), 0.1, scale)
            self.assertLess(rel(dw, wr.grad), 0.1, scale)
        # e4m3 has more mantissa than e5m2: the static gradient is at least as close here
        self.assertLessEqual(rel(results["static"][1], wr.grad), rel(results["dynamic"][1], wr.grad) + 0.01)

    def test_static_scale_is_the_records(self):
        self.assertAlmostEqual(chorus.STATIC_GRAD_SCALE, 2 * (1.0 / 448.0))
        gpt = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
        self.assertIn("FP8_ATTN_GRAD_SCALE = 1.0 / 448.0", gpt)
        self.assertIn("torch.full((), STATIC_GRAD_SCALE", (ROOT / "track_1_short/portable/chorus.py").read_text())


class CompileAndWiringTests(unittest.TestCase):
    def test_variants_compile_as_one_graph(self):
        torch._dynamo.reset()
        for mode, kw, layers in (("fp8", {"narrow": True}, (2, 8)), ("fp8", {"fused": True}, (2, 8)),
                                 ("fp8", {"scale": "static"}, (2, 8)), ("fp8", {"fused": True, "scale": "static"}, (2, 8)),
                                 ("proj", {"fused": True}, (2, 8)), ("fp8", {}, (8,)), ("fp8", {}, (2,))):
            with self.subTest(mode=mode, layers=layers, **kw):
                m = filled(stub(mode, layers, **kw))
                z, head, ve_gate, ve_view = inputs(T=16, dtype=torch.bfloat16)

                def f(z, head, ve_gate, ve_view):
                    return list(aux(m, z, head, ve_gate, ve_view).values())

                with patch.object(torch._dynamo.config, "capture_scalar_outputs", True):
                    got = torch.compile(f, backend="eager", fullgraph=True)(z, head, ve_gate, ve_view)
                for a, b in zip(got, f(z, head, ve_gate, ve_view)):
                    torch.testing.assert_close(a, b)
                torch._dynamo.reset()

    def test_wiring(self):
        gpt = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
        self.assertIn("layers = chorus.read_layers()", gpt)
        self.assertIn("narrow=portable_config.CHORUS_NARROW, fused=portable_config.CHORUS_FUSED,", gpt)
        self.assertIn("scale=portable_config.CHORUS_SCALE)", gpt)
        attention = (ROOT / "track_1_short/model/attention.py").read_text(encoding="utf-8")
        self.assertIn("aux_v = aux_v.view(*lead, T, H, -1)[..., :self.v_dim]", attention)
        trainer = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        self.assertIn("problem = chorus.check_fused_kernel(device)", trainer)
        self.assertLess(trainer.index("check_fused_kernel(device)"), trainer.index("uncompiled = model"))


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
                     "needs a GPU with fp8 GEMMs (sm89+); tools/run_chorus_speed.sh runs it first on the 5090")
class GpuTests(unittest.TestCase):
    def test_fused_kernel_matches_reference(self):
        self.assertIsNone(chorus.check_fused_kernel(torch.device("cuda"), tokens=16384))
        self.assertIsNone(chorus.check_fused_kernel(torch.device("cuda"), tokens=1001))  # a partial last block

    def test_variants_match_fp8_compiled(self):
        """Inductor-compiled forward and backward of each variant on the GPU. narrow and fused: the default fp8 read's
        math, so within 3% of it. static: its e4m3 gradient differs from default fp8's e5m2 by about the e5m2 error
        itself (5% on the 5090, 2026-12-29), so both are measured against the exact read (proj, bf16): static must be
        no farther from it than default fp8 (+1%)."""
        import track_1_short.perf.kernels.mlp  # noqa: F401  registers nanogpt::glue_fp8_t
        dev = torch.device("cuda")

        def run(kw, mode="fp8"):
            m = filled(stub(mode, device=dev, **kw)).to(dev)
            z, head, ve_gate, ve_view = (t.to(dev) for t in inputs(T=4096, dtype=torch.bfloat16))
            leaves = [t.requires_grad_() for t in (z, ve_gate, ve_view)]
            f = torch.compile(lambda *a: list(aux(m, *a).values()))
            outs = f(z, head, ve_gate, ve_view)
            seed = torch.Generator(device=dev).manual_seed(3)
            sum((o.float() * 0.05 * torch.randn(o.shape, device=dev, generator=seed)).sum() for o in outs).backward()
            torch._dynamo.reset()
            return [o.detach().float().cpu() for o in outs] + [t.grad.float().cpu() for t in leaves] + \
                [m.chorus_proj.grad.float().cpu(), m.chorus_gate.grad.float().cpu()]

        names = ("aux2", "aux8", "z", "ve_gate", "ve", "P", "gate")
        base, exact = run({}), run({}, "proj")
        base_err = [rel(b, e) for b, e in zip(base, exact)]
        print("\nfp8 vs exact: " + " ".join(f"{n}={x:.4f}" for n, x in zip(names, base_err)))
        for kw in ({"narrow": True}, {"fused": True}, {"scale": "static"}, {"fused": True, "scale": "static"}):
            with self.subTest(**kw):
                got = run(kw)
                print(f"{kw} vs exact: " + " ".join(f"{n}={rel(a, e):.4f}" for n, a, e in zip(names, got, exact)))
                for name, a, b, e, b_err in zip(names, got, base, exact, base_err):
                    if kw.get("scale") == "static":
                        self.assertLess(rel(a, e), b_err + 0.01, name)
                    else:
                        self.assertLess(rel(a, b), 0.03, name)


if __name__ == "__main__":
    unittest.main()
