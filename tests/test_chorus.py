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
        for mode in ("identity", "proj"):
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
        add = gpt.index("aux_v = aux_v + chorus.read(x0_bigram, ve_gate_head, *chorus_reads[i], self.head_dim)")
        self.assertLess(gpt.index("aux_v = ve_gate_out * ve_view"), add)
        self.assertLess(gpt.index("elif ve[i] is not None:"), add)
        self.assertEqual(gpt.count("chorus.read("), 1)
        self.assertEqual(chorus.LAYERS, (2, 8))
        for layer in chorus.LAYERS:  # both have a gated value embedding, hence ve_gate_head
            self.assertIn(str(layer), gpt.split("VALUE_EMBED_GATE_LAYERS = ")[1].split("\n")[0])
        training = (ROOT / "track_1_short/training.py").read_text(encoding="utf-8")
        self.assertIn('"chorus_proj": dict(self.param_table["mudd_w1"])', training)
        self.assertIn('"chorus_scale": dict(self.param_table["ve_gate_bank"], wd_mul=0.0)', training)
        trainer = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        self.assertIn("print0(chorus.startup_line(model), console=True)", trainer)
        self.assertIn("if last_step and full_run and rtx.CHORUS:", trainer)


if __name__ == "__main__":
    unittest.main()
