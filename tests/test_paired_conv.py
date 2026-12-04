"""CPU tests of the paired-layer convolution (RTX_PAIRED_CONV_*, experiment/paired-window).

Checked here: causal_doc_conv equals a per-token loop (fp64) and never mixes documents; its gradients match
the loop's; doc_positions agrees with the masks' document ids; CausalSelfAttention with no convolution gives
the frozen baseline's module output bit for bit (git show 5be1ba0, same inputs, for paired / xsa / gate / aux_v /
half-V / key-offset layers; the triton QK kernel and the attention kernel are replaced by the same torch
stand-ins in both); replace = W_O of the convolution; add with zero taps = the baseline bit for bit; the knob's
parsing and the paired-layer list. GPU integration: tests/check_rtx5090.py with RTX_PAIRED_CONV_LAYERS set.
"""
import importlib.util
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASELINE_COMMIT = "5be1ba0ca09293a007997cdce51c036bca3e89ae"


# ---- torch stand-ins for the triton QK kernel (identical for both modules) ----------------------------------
def _qk_stand_in(qk, factor1, factor2, num_heads, rotary_dim, paired, key_offset, num_warps=2):
    tokens, heads2, d = qk.shape
    q, k = qk[:, :num_heads].contiguous() * 1.5, qk[:, num_heads:].contiguous() - 0.25
    if paired:
        q, k = q.reshape(2 * tokens, num_heads // 2, d), k.reshape(2 * tokens, num_heads // 2, d)
    return q, k


def _install_stubs():
    if "track_1_short.perf.kernels.qkv_rope" not in sys.modules or not getattr(
            sys.modules["track_1_short.perf.kernels.qkv_rope"], "_stub", False):
        stub = types.ModuleType("track_1_short.perf.kernels.qkv_rope")
        stub._stub = True
        stub.qk_norm_rope_forward = _qk_stand_in
        stub.PackedFP8QKV = None
        sys.modules["track_1_short.perf.kernels.qkv_rope"] = stub


def _dense_flex(q, k, v, block_mask=None, scale=None, kernel_options=None):
    """q, k, v [1, H, L, d]; block_mask: a dense [L, L] bool tensor (this test's stand-in)."""
    s = (q.float() @ k.float().transpose(-1, -2)) * scale
    s = s.masked_fill(~block_mask, float("-inf"))
    return (torch.softmax(s, -1) @ v.float()).to(q.dtype)


def _load(path, name):
    import track_1_short.portable.config as cfg
    _install_stubs()
    old = cfg.PORTABLE
    cfg.PORTABLE = True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        cfg.PORTABLE = old
    module.flex_attention = _dense_flex
    return module


def modules():
    new = _load(ROOT / "track_1_short/model/attention.py", "new_attention")
    src = subprocess.run(["git", "show", f"{BASELINE_COMMIT}:track_1_short/model/attention.py"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    path = Path(tempfile.mkdtemp()) / "baseline_model_attention.py"
    path.write_text(src, encoding="utf-8")
    return new, _load(path, "baseline_model_attention")


def doc_table(T, ends, rows=16):
    t = torch.full((rows,), T, dtype=torch.int32)
    t[0] = 0
    t[1:len(ends) + 1] = torch.tensor(ends, dtype=torch.int32)
    return t


def loop_conv(v, w, doc_id):
    B, T, H, d = v.shape
    x = v.reshape(B, T, H * d).double()
    w = w.double()
    y = torch.zeros_like(x)
    for t in range(T):
        for j in range(w.shape[0]):
            if t - j >= 0 and doc_id[t - j] == doc_id[t]:
                y[:, t] += w[j] * x[:, t - j]
    return y.view(B, T, H, d)


class PairedConvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new, cls.base = modules()
        from track_1_short.portable.attention import document_ids_from_seqlens
        cls.doc_ids = staticmethod(document_ids_from_seqlens)

    def test_doc_positions(self):
        T = 64
        for ends in ([T], [5, 6, 30, T], [1, 2, 3, 40, T], [63, T]):
            table = doc_table(T, ends)
            pos = self.new.doc_positions(table, T)
            doc = self.doc_ids(table, T)
            ref = torch.tensor([t - min(s for s in range(t + 1) if doc[s] == doc[t]) for t in range(T)], dtype=torch.int32)
            self.assertTrue(torch.equal(pos, ref), ends)

    def test_conv_matches_loop_and_stays_in_document(self):
        g = torch.Generator().manual_seed(0)
        T, H, d = 48, 2, 3
        table = doc_table(T, [7, 8, 20, T])
        doc = self.doc_ids(table, T)
        pos = self.new.doc_positions(table, T)
        for k in (2, 5, 8):
            v = torch.randn(1, T, H, d, generator=g, dtype=torch.float64)
            w = torch.randn(k, H * d, generator=g, dtype=torch.float64)
            y = self.new.causal_doc_conv(v, w, pos)
            torch.testing.assert_close(y, loop_conv(v, w, doc), rtol=1e-5, atol=1e-6)  # fp32 accumulation
            # a change in document 2 (tokens 8..19) leaves every other document's outputs unchanged
            v2 = v.clone()
            v2[0, 8:20] += 100
            y2 = self.new.causal_doc_conv(v2, w, pos)
            outside = (doc != doc[10])
            self.assertTrue(torch.equal(y[0, outside], y2[0, outside]))

    def test_conv_gradients(self):
        g = torch.Generator().manual_seed(1)
        T, H, d, k = 32, 2, 2, 4
        table = doc_table(T, [9, T])
        doc, pos = self.doc_ids(table, T), self.new.doc_positions(table, T)
        v = torch.randn(1, T, H, d, generator=g, dtype=torch.float64, requires_grad=True)
        w = torch.randn(k, H * d, generator=g, dtype=torch.float64, requires_grad=True)
        upstream = torch.randn(1, T, H, d, generator=g, dtype=torch.float64)
        gv, gw = torch.autograd.grad((self.new.causal_doc_conv(v, w, pos) * upstream).sum(), (v, w))
        rv, rw = torch.autograd.grad((loop_conv(v, w, doc) * upstream).sum(), (v, w))
        torch.testing.assert_close(gv, rv, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(gw, rw, rtol=1e-5, atol=1e-6)

    # ---- the module: off = baseline bit for bit; replace; add at zero --------------------------------------
    CASES = (  # paired, qk_dim, v_dim, key_offset, aux_v, xsa, gate
        (True, 64, 128, False, False, False, False),    # layers 0, 5
        (True, 64, 128, False, True, False, False),     # layer 2 (value embeddings)
        (False, 64, 64, False, True, True, False),      # layer 1 (half V, ve, xsa)
        (False, 64, 64, False, True, False, False),     # layer 8
        (False, 128, 128, True, False, True, True),     # layer 3 (wide, key offset, xsa, gate)
        (False, 128, 128, True, True, False, True),     # layer 10
    )

    def run_module(self, mod, case, seed, dtype=torch.bfloat16, **extra):
        paired, qk_dim, v_dim, key_offset, has_aux, has_xsa, has_gate = case
        g = torch.Generator().manual_seed(seed)
        T, H, D = 64, 6, 48
        x = torch.randn(1, T, D, generator=g).to(dtype)
        qk_w = (0.2 * torch.randn(2 * H * qk_dim, D, generator=g)).to(dtype)
        v_w = (0.2 * torch.randn(H * v_dim, D, generator=g)).to(dtype)
        o_w = (0.2 * torch.randn(D, H * v_dim, generator=g)).to(dtype)
        aux_v = torch.randn(1, T, H * 128, generator=g).to(dtype) if has_aux else None
        xsa = torch.randn(1, T, H, generator=g) if has_xsa else None
        gate = torch.rand(1, T, H, generator=g) if has_gate else None
        table = doc_table(T, [20, 21, T])
        L = 2 * T if paired else T
        doc = self.doc_ids(table, T)
        doc_l = doc.repeat_interleave(2) if paired else doc
        i = torch.arange(L)
        mask = (i[:, None] >= i[None, :]) & (i[:, None] - i[None, :] <= 24) & (doc_l[:, None] == doc_l[None, :])
        yarn = SimpleNamespace(head_dim=qk_dim, factor1=torch.zeros(T, 1), factor2=torch.zeros(T, 1), attn_scale=0.12)
        args = mod.AttnArgs(sa_lambdas=torch.tensor([0.7, 1.3]), seqlens=table, bm_size=24, yarn=yarn,
                            key_offset=key_offset, attn_gate_w=gate, aux_v=aux_v, xsa_alpha=xsa,
                            train_max_seq_len=T, o_gain=torch.tensor(0.9, dtype=dtype), block_mask=mask, **extra)
        module = mod.CausalSelfAttention(H, 128, qk_dim, v_dim, val_max_seq_len=T, paired=paired).eval()
        with torch.no_grad():
            out = module(x, args, qk_w, v_w, o_w)
        return out, (x, v_w, o_w, aux_v, args, table)

    def test_off_is_baseline_bit_for_bit(self):
        for n, case in enumerate(self.CASES):
            for dtype in (torch.bfloat16, torch.float32):
                new, _ = self.run_module(self.new, case, n, dtype)
                old, _ = self.run_module(self.base, case, n, dtype)
                self.assertTrue(torch.equal(new, old), (case, dtype))

    def test_add_with_zero_taps_is_baseline(self):
        T = 64
        for n, case in enumerate(self.CASES[:2]):
            pos = self.new.doc_positions(doc_table(T, [20, 21, T]), T)
            w = torch.zeros(8, 6 * case[2])
            new, _ = self.run_module(self.new, case, n, conv_w=w, conv_replace=False, doc_pos=pos)
            old, _ = self.run_module(self.base, case, n)
            self.assertTrue(torch.equal(new, old), case)

    def test_replace_is_projected_convolution(self):
        T = 64
        g = torch.Generator().manual_seed(7)
        for n, case in enumerate(self.CASES[:2]):
            pos = self.new.doc_positions(doc_table(T, [20, 21, T]), T)
            w = torch.randn(4, 6 * 128, generator=g)
            out, (x, v_w, o_w, aux_v, args, table) = self.run_module(
                self.new, case, n, dtype=torch.float32, conv_w=w, conv_replace=True, doc_pos=pos)
            v = F.linear(x, 0.7 * v_w).view(1, T, 6, 128)
            if aux_v is not None:
                v = v + aux_v.view(1, T, 6, 128)
            y = loop_conv(v, w, self.doc_ids(table, T)).float().reshape(1, T, 6 * 128)
            ref = F.linear(y, 1.3 * 0.9 * o_w)
            torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

    def test_knob_parsing(self):
        def run(env_extra, code="import track_1_short.portable.config as c; print(c.PAIRED_CONV_LAYERS, c.PAIRED_CONV_MODE, c.PAIRED_CONV_KERNEL)"):
            env = dict(os.environ, PYTHONPATH=str(ROOT), **env_extra)
            return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
        r = run({})
        self.assertEqual(r.stdout.strip(), "() replace 8", r.stderr)
        r = run({"RTX_PAIRED_CONV_LAYERS": "5,0", "RTX_PAIRED_CONV_MODE": "add", "RTX_PAIRED_CONV_KERNEL": "4"})
        self.assertEqual(r.stdout.strip(), "(0, 5) add 4", r.stderr)
        for bad in ({"RTX_PAIRED_CONV_LAYERS": "1"}, {"RTX_PAIRED_CONV_LAYERS": "0,0"},
                    {"RTX_PAIRED_CONV_MODE": "both"}, {"RTX_PAIRED_CONV_KERNEL": "1"}, {"RTX_PAIRED_CONV_KERNEL": "65"}):
            self.assertNotEqual(run(bad).returncode, 0, bad)

    def test_choices_are_the_paired_layers(self):
        import ast
        tree = ast.parse((ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8"))
        value = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                     and getattr(n.targets[0], "id", None) == "PAIRED_HEAD_LAYERS")
        import track_1_short.portable.config as cfg
        self.assertEqual(tuple(value), cfg.PAIRED_CONV_CHOICES)

    def test_proof_line(self):
        import track_1_short.portable.config as cfg
        from track_1_short.portable import attention
        saved = (cfg.PAIRED_CONV_LAYERS, cfg.PAIRED_CONV_MODE, cfg.PAIRED_CONV_KERNEL, cfg.PAIRED_REACH)
        try:
            cfg.PAIRED_CONV_LAYERS, cfg.PAIRED_CONV_MODE, cfg.PAIRED_CONV_KERNEL, cfg.PAIRED_REACH = (0, 2), "add", 8, 128
            self.assertEqual(attention.paired_conv_proof_line(),
                             "RTX_PAIRED_CONV layers=0,2 mode=add kernel=8 init=zero doc_local=1 paired_reach=128")
        finally:
            cfg.PAIRED_CONV_LAYERS, cfg.PAIRED_CONV_MODE, cfg.PAIRED_CONV_KERNEL, cfg.PAIRED_REACH = saved


if __name__ == "__main__":
    unittest.main()
