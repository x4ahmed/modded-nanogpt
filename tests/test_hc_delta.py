"""CPU tests of the lean n-stream residual (RTX_HC_DELTA, experiment/hc-delta).

portable/hc_delta.py against an explicit n-stream reference with static H_pre / H_post (perf/hyper_streams-style
read, write, mean readout; n = 2, 3, 4) on a toy net with model/gpt.py's residual wiring through layer 10 (the
layer-7 rows, 8a / 10a write-only, the parallel MLP, the MUDD recombination); gradcheck; the knobs; GPT.forward
itself in fp64 (GPU kernels replaced by plain-torch stand-ins) at init against the knob-off forward, in the
training and the validation path; the read / write order; gradients; the optimizer table; the smoke gate;
fullgraph traces; n = 2 bit-for-bit against the two-stream code (3ea0454 plus the rescale fix,
tests/data/hc_delta_n2_golden.pt).
GPU integration: tests/check_rtx5090.py with RTX_HC_DELTA=1.
"""
import ast
import contextlib
import importlib
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch import nn
import torch.nn.functional as F

from track_1_short.portable import hc_delta

ROOT = Path(__file__).resolve().parents[1]
F64 = torch.float64
SPEC_SUBLAYERS = "0a 0m 1a 1m 2a 2m 3a 3m 4m 5a 5m 6m 8a 8m 9m 10a 10m".split()
SUBLAYERS = tuple((int(name[:-1]), "am".index(name[-1])) for name in SPEC_SUBLAYERS)
WRITE_ONLY = ((8, 0), (10, 0))
KNOBS = ("RTX_HC_DELTA", "RTX_HC_DELTA_STREAMS", "RTX_HC_DELTA_LAST_LAYER", "RTX_HC_DELTA_A_INIT",
         "RTX_HC_DELTA_D_INIT")
GOLDEN_PATH = ROOT / "tests" / "data" / "hc_delta_n2_golden.pt"


def sub(name):
    return int(name[:-1]), "am".index(name[-1])


def sites(last_layer):
    return hc_delta.sites(SUBLAYERS, hc_delta.effective_last_layer(last_layer), WRITE_ONLY)


class _KernelStubs(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Triton and the GPU kernel modules as empty mocks, so model code imports on a CPU-only torch."""
    PREFIXES = ("triton.", "track_1_short.perf.kernels.")

    def find_spec(self, name, path, target=None):
        if name == "triton" or name.startswith(self.PREFIXES):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        module = MagicMock()
        module.__path__, module.__spec__, module.__name__ = [], spec, spec.name
        return module

    def exec_module(self, module):
        pass


@contextlib.contextmanager
def stubbed_track_modules(**env):
    """Fresh imports of track_1_short under PORTABLE=1 and exactly the RTX_HC_DELTA* knobs in env, with GPU
    kernels stubbed; every module and environment entry is restored on exit."""
    finder = _KernelStubs()
    with patch.dict(sys.modules), patch.dict(os.environ, PORTABLE="1", **env):
        for key in KNOBS:
            if key not in env:
                os.environ.pop(key, None)
        for name in [n for n in sys.modules if n == "track_1_short" or n.startswith("track_1_short.")]:
            del sys.modules[name]
        sys.meta_path.insert(0, finder)
        try:
            yield
        finally:
            sys.meta_path.remove(finder)


def import_config(**env):
    with stubbed_track_modules(**env):
        return importlib.import_module("track_1_short.portable.config")


class _Fp8CacheStub(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


def build_gpt(vocab_size=50257, **env):
    """The real GPT, built on the CPU with the given knobs (kernel helpers stubbed), cast as main() does."""
    with stubbed_track_modules(**env):
        gpt = importlib.import_module("track_1_short.model.gpt")
        with patch.object(gpt, "PackedQKVFP8Cache", _Fp8CacheStub), \
                patch.object(gpt, "lm_head_inverse_scale", lambda w_s, device: torch.ones(1)), \
                patch.object(gpt, "quantize_weights_dual_ntiles", lambda h, d: 1):
            torch.manual_seed(0)
            model = gpt.GPT(vocab_size=vocab_size, num_layers=11, num_heads=6, head_dim=128, model_dim=768,
                            max_seq_len=256, ngram_dim=importlib.import_module("track_1_short.ngram_table").NGRAM_DIM,
                            world_size=1, device=torch.device("cpu"))
        model.cast_matrix_weights_bf16()
        return gpt, model


def load_gate():
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        return importlib.import_module("check_rtx5090")
    finally:
        sys.path.remove(str(ROOT / "tests"))


# ---------------------------------------------------------------------------------------------------
# The toy net: model/gpt.py's residual wiring at D = 16, with the same site types in the same order (writes
# with injections, the 4a scale-only row, the post gate and caches read as values, the layer-6 skip, the two
# layer-7 rows, 8a write-only, 8m with a parallel MLP, the 9a row with an n-gram injection, layer 10's MUDD
# recombination with per-token factors, 10a write-only, 10m, a post mix that reads 10m's normed input).
# mode "off" = the record's single stream, "lean" = portable/hc_delta.py, "ref" = n explicit streams X (n, B, T, D)
# with static H_pre (pre, unnormalized) and H_post (post), merged to one stream after the last layer.

TOY_D, TOY_T, TOY_K = 16, 6, 5
TOY_ROWS = {"4a": 0, "7a": 1, "7m": 2, "9a": 3}  # the scale-only rows' lambdas, after the 17 sublayers'


def toy_weights(seed=0, dtype=F64):
    """The lambdas r and p are bf16, as model/gpt.py casts them, so a product of two of them rounded in bf16 shows."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape, s=1.0: (s * torch.randn(*shape, generator=g, dtype=F64)).to(dtype)
    lam = lambda k: (1.0 + 0.2 * torch.rand(k, generator=g, dtype=F64)).to(torch.bfloat16)
    n = len(SPEC_SUBLAYERS)
    return dict(x0=r(1, TOY_T, TOY_D), bigram=r(1, TOY_T, TOY_K), W=r(n + 1, TOY_D, TOY_D, s=0.4),
                r=lam(n + len(TOY_ROWS)), p=lam(n), wg=r(TOY_D, 3, s=0.3), wmu=r(TOY_D, 14, s=0.3),
                wout=r(TOY_D, 7, s=0.5))


def toy_forward(w, mode, last_layer=6, n=2, a=None, d=None, pre=None, post=None, cscale=None):
    """lean: a / d = per-site tuples of n - 1 gains (sites(last_layer) order), cscale = {sublayer name: C's write
    factor} (default 1). ref: pre / post = {live sublayer name: [n] weights}."""
    norm = lambda t: F.rms_norm(t, (t.size(-1),))
    last = hc_delta.effective_last_layer(last_layer)
    reads, writes = sites(last_layer)
    K, x0, bigram, W = TOY_K, w["x0"], w["bigram"], w["W"]
    idx = {name: k for k, name in enumerate(SPEC_SUBLAYERS)}
    rows = {name: len(SPEC_SUBLAYERS) + k for name, k in TOY_ROWS.items()}
    lanes = lambda v: v.view(-1, 1, 1, 1)
    st = dict(x=x0.clone(), D=hc_delta.initial_state(n))  # a dict: dynamo traces its mutation
    st["x"][..., :K] = st["x"][..., :K] + bigram * 0.3
    cache = {0: st["x"]}
    if mode == "ref":
        st["x"] = st["x"].expand(n, *st["x"].shape).clone()

    def live(name):
        return sub(name)[0] <= last

    def value():                                            # the residual as a value: C = mean readout
        return st["x"].mean(0) if mode == "ref" else st["x"]

    def c(name):
        return cscale.get(name, 1.0) if mode == "lean" and cscale is not None else 1.0

    def read(name):
        s = sub(name)
        if mode == "ref":
            return (lanes(pre[name]) * st["x"]).sum(0) if live(name) else value()
        if mode == "lean" and s in reads:
            return hc_delta.read_n(st["x"], st["D"], a[reads[s]])
        return st["x"]

    def f(k, u):
        return 0.5 * torch.tanh(norm(u) @ W[k])

    def write(name, y, p=None):                             # X <- r X + w (p y); p None: y carries it
        s, r = sub(name), w["r"][idx[name]]
        if mode == "ref":
            wy = (y if p is None else p * y) * (lanes(post[name]) if live(name) else 1.0)
            st["x"] = r * st["x"] + wy
            return
        cy = (y if p is None else p * y) * c(name)
        st["x"] = r * st["x"] + cy
        if mode == "lean" and s in writes:
            if p is None:
                st["D"] = hc_delta.write_n(st["D"], r, d[writes[s]], c(name) * y)
            else:
                st["D"] = hc_delta.write_n(st["D"], r, d[writes[s]], y, p * c(name))

    def scale_row(name, layer):
        r = w["r"][rows[name]]
        st["x"] = r * st["x"]
        if mode == "lean" and layer <= last:
            st["D"] = hc_delta.rescale_n(st["D"], r)

    def inject(gate, x0_too=True):                          # every stream alike
        add = x0 * gate[..., :1] if x0_too else torch.zeros_like(x0)
        add = torch.cat([add[..., :K] + bigram * gate[..., 1:2], add[..., K:]], dim=-1)
        st["x"] = st["x"] + add

    gate = torch.sigmoid(x0 @ w["wg"])
    for layer in range(11):
        if mode == "ref" and layer == last + 1:             # the merge: every stream becomes C
            st["x"] = st["x"].mean(0).expand(n, *st["x"].shape[1:]).clone()
        if layer in (0, 1, 2, 3, 5):
            name = f"{layer}a"
            write(name, f(idx[name], read(name)), w["p"][idx[name]])
            if layer != 3:
                inject(gate)
        elif layer == 4:
            gate = torch.sigmoid(value() @ w["wg"])         # the post gate reads C
            scale_row("4a", 4)
            inject(gate)
        elif layer == 6:
            st["x"] = st["x"] + gate[..., 2:3] * cache[3]   # the skip adds to C only
        elif layer == 7:
            scale_row("7a", 7)
            inject(gate)
            scale_row("7m", 7)
            cache[7] = value()
            continue
        elif layer == 8:                                    # 8a reads norm(cache[7]), not the residual
            write("8a", f(idx["8a"], cache[7]), w["p"][idx["8a"]])
        elif layer == 9:
            scale_row("9a", 9)
            inject(gate, x0_too=False)
        else:                                               # layer 10: the MUDD recombination
            cache[9] = value()
            mu = (0.5 + torch.sigmoid(cache[9] @ w["wmu"])).split(1, dim=-1)
            st["x"] = (1 + mu[5]) * st["x"] + mu[3] * cache[0] + mu[4] * cache[7]
            y = f(idx["10a"], cache[7]) + 0.1 * cache[9]    # 10a reads norm(cache[7]) (and C through v_mudd)
            if mode == "ref":
                wpost = lanes(post["10a"]) if live("10a") else 1.0
                st["x"] = mu[8] * st["x"] + wpost * (mu[9] * y) + mu[10] * cache[0]
            else:
                st["x"] = mu[8] * st["x"] + (c("10a") * mu[9]) * y + mu[10] * cache[0]
            st["x"][..., :K] = st["x"][..., :K] + mu[11] * bigram
            if mode == "lean" and sub("10a") in writes:
                st["D"] = hc_delta.write_per_token_n(st["D"], mu[8] * (1 + mu[5]), c("10a") * mu[9],
                                                     d[writes[sub("10a")]], y)
            u = read("10m")
            mlp_in = norm(u)
            y = f(idx["10m"], u)
            if mode == "ref":
                wpost = lanes(post["10m"]) if live("10m") else 1.0
                st["x"] = mu[12] * st["x"] + wpost * (mu[13] * y)
            else:
                st["x"] = mu[12] * st["x"] + (c("10m") * mu[13]) * y
            break
        name = f"{layer}m"
        u = read(name)
        if layer == 8:                                      # the parallel MLP: same input, same post-lambda
            write(name, f(idx[name], u) + f(len(SPEC_SUBLAYERS), u), w["p"][idx[name]])
        else:
            write(name, f(idx[name], u), w["p"][idx[name]])
        if layer == 3:
            cache[3] = value()
    return norm(value() + 0.3 * mlp_in + 0.2 * cache[9]) @ w["wout"]


def random_static(n, last_layer, seed):
    """{live name: [n] weights}: H_pre in (0.1, 1), H_post in (0.4, 1.6) (mean != 1)."""
    g = torch.Generator().manual_seed(seed)
    names = [nm for nm in SPEC_SUBLAYERS if sub(nm)[0] <= hc_delta.effective_last_layer(last_layer)]
    pre = {nm: 0.1 + 0.9 * torch.rand(n, generator=g, dtype=F64) for nm in names}
    post = {nm: 0.4 + 1.2 * torch.rand(n, generator=g, dtype=F64) for nm in names}
    return pre, post


def lean_from_static(n, last_layer, pre, post):
    """The lean gains of a static n-stream net: a = B^T q (q = pre / sum(pre)); C's write factor mean(post),
    which the record's post-lambda absorbs; d = B^T (post / mean(post) - 1) / 2."""
    B = hc_delta.basis(n)
    reads, writes = sites(last_layer)
    name = hc_delta.sublayer_name
    a = [tuple((B.T @ (pre[name(s)] / pre[name(s)].sum())).unbind(0)) for s in reads]
    cscale = {nm: v.mean() for nm, v in post.items()}
    d = [tuple((B.T @ (post[name(s)] / cscale[name(s)] - 1) / 2).unbind(0)) for s in writes]
    return a, d, cscale


def static_from_lean(n, last_layer, a, d):
    """pre = 1/n + B a / 2 on the reads, post = 1 + B d on the writes, 1 elsewhere (a, d: [sites, n - 1])."""
    B = hc_delta.basis(n)
    reads, writes = sites(last_layer)
    names = [nm for nm in SPEC_SUBLAYERS if sub(nm)[0] <= hc_delta.effective_last_layer(last_layer)]
    pre = {nm: (1 / n + B @ a[reads[sub(nm)]] / 2) if sub(nm) in reads else torch.ones(n, dtype=F64) for nm in names}
    post = {nm: (1 + B @ d[writes[sub(nm)]]) if sub(nm) in writes else torch.ones(n, dtype=F64) for nm in names}
    return pre, post


def random_gains(shape, seed, scale=0.6):
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(*shape, generator=g, dtype=F64)


def as_sites(t):
    """[sites, n - 1] -> per-site tuples of 0-D tensors."""
    return [tuple(row.unbind(0)) for row in t.unbind(0)]


class SiteTests(unittest.TestCase):
    def test_default_sites_match_the_two_stream_spec(self):
        reads, writes = sites(6)
        self.assertEqual([hc_delta.sublayer_name(s) for s in reads], SPEC_SUBLAYERS[1:12])
        self.assertEqual([hc_delta.sublayer_name(s) for s in writes], SPEC_SUBLAYERS[:11])
        self.assertEqual(list(reads.values()), list(range(11)))
        self.assertEqual(list(writes.values()), list(range(11)))

    def test_all_layers_match_hc_streams(self):
        # hc-streams (P2) reads 15 sublayers (all but 8a / 10a) and writes all 17; the lean form drops 0a's read
        # (D = 0 there) and 10m's write (D is unused after it).
        reads, writes = sites(10)
        self.assertEqual([hc_delta.sublayer_name(s) for s in reads],
                         [nm for nm in SPEC_SUBLAYERS[1:] if nm not in ("8a", "10a")])
        self.assertEqual([hc_delta.sublayer_name(s) for s in writes], SPEC_SUBLAYERS[:-1])

    def test_every_last_layer(self):
        gate = load_gate()
        for last in range(11):
            with self.subTest(last_layer=last):
                reads, writes = sites(last)
                live = [s for s in SUBLAYERS if s[0] <= last]
                self.assertEqual(list(reads), [s for s in live[1:] if s not in WRITE_ONLY])
                self.assertEqual(list(writes), live[:-1])
                self.assertEqual((len(reads), len(writes)), gate.HC_DELTA_SITES[last])
        self.assertEqual(sites(7), sites(6))
        for bad in (-1, 11):
            with self.assertRaises(AssertionError):
                hc_delta.sites(SUBLAYERS, bad, WRITE_ONLY)

    def test_basis(self):
        for n in (2, 3, 4):
            with self.subTest(n=n):
                B = hc_delta.basis(n)
                self.assertEqual(tuple(B.shape), (n, n - 1))
                torch.testing.assert_close(B.T @ B, 2 * torch.eye(n - 1, dtype=F64), rtol=0, atol=1e-15)
                torch.testing.assert_close(B.sum(0), torch.zeros(n - 1, dtype=F64), rtol=0, atol=1e-15)
        self.assertTrue(torch.equal(hc_delta.basis(2), torch.tensor([[1.0], [-1.0]], dtype=F64)))
        torch.testing.assert_close(hc_delta.basis(4).abs(), torch.full((4, 3), 2 ** -0.5, dtype=F64))

    def test_initial_a_two_streams_alternates(self):
        reads, _ = sites(6)
        a = hc_delta.initial_a([SUBLAYERS.index(s) for s in reads], 0.75)
        self.assertEqual(a.dtype, torch.float32)
        self.assertEqual(a.tolist(), [0.75, -0.75] * 5 + [0.75])

    def test_initial_a_is_hc_streams_rotation(self):
        # Read weights 0.7 / 0.1 (n = 4), 0.7 / 0.1 / 0.1 normalized (n = 3), 0.875 / 0.125 (n = 2: a = +-0.75):
        # favourite (s - 1) mod n for sublayer index s, hc-streams' s mod n with the streams relabelled.
        reads, _ = sites(10)
        index = [SUBLAYERS.index(s) for s in reads]
        for n in (2, 3, 4):
            with self.subTest(n=n):
                a = hc_delta.initial_a(index, 0.75, n)
                a = a.double().view(len(index), -1)
                q = 1 / n + (hc_delta.basis(n) @ a.T).T / 2
                for k, s in enumerate(index):
                    expected = torch.full((n,), 0.1, dtype=F64)
                    expected[(s - 1) % n] = 0.7
                    torch.testing.assert_close(q[k], expected / expected.sum(), rtol=0, atol=1e-7)
        self.assertEqual(tuple(hc_delta.initial_a(index, 0.75, 4).shape), (14, 3))
        with self.assertRaises(AssertionError):
            hc_delta.initial_a(index, 1.0, 4)


class ReadWriteTests(unittest.TestCase):
    def test_lazy_state_is_the_plain_recurrence(self):
        g = torch.Generator().manual_seed(1)
        t = lambda: torch.randn(1, 4, 8, generator=g, dtype=F64)
        c = lambda: torch.rand((), generator=g, dtype=F64) + 0.5
        x, ys, rs, ds, a = t(), [t() for _ in range(3)], [c() for _ in range(4)], [c() for _ in range(3)], c()
        D, s = hc_delta.write(None, None, rs[0], ds[0], ys[0])           # D = 0 before: aliases y
        self.assertIs(D, ys[0])
        plain = ds[0] * ys[0]
        D, s = hc_delta.write(D, s, rs[1], ds[1], ys[1])
        plain = rs[1] * plain + ds[1] * ys[1]
        s = hc_delta.rescale(s, rs[2])                                     # a scale-only row
        s = hc_delta.rescale(s, rs[3])
        plain = rs[3] * rs[2] * plain
        torch.testing.assert_close(hc_delta.read(x, D, s, a), x + a * plain, rtol=1e-14, atol=1e-14)
        D, s = hc_delta.write(D, s, rs[0], ds[2], ys[2])
        self.assertIsNone(s)
        torch.testing.assert_close(D, rs[0] * plain + ds[2] * ys[2], rtol=1e-14, atol=1e-14)

    def test_n_stream_state_is_the_plain_recurrence(self):
        g = torch.Generator().manual_seed(3)
        t = lambda *shape: torch.randn(*shape, generator=g, dtype=F64)
        c = lambda: torch.rand((), generator=g, dtype=F64) + 0.5
        x, y0, y1, y2 = t(1, 4, 8), t(1, 4, 8), t(1, 4, 8), t(1, 4, 8)
        r0, r1, p = c(), c(), c()
        d0, d1, d2, a = [tuple(c() - 1 for _ in range(3)) for _ in range(4)]
        f, gt = t(1, 4, 1), t(1, 4, 1)
        state = hc_delta.write_n(hc_delta.initial_state(4), r0, d0, y0)
        self.assertTrue(all(D is y0 for D, _ in state))                    # every first write aliases y
        plain = [d0[k] * y0 for k in range(3)]
        state = hc_delta.rescale_n(hc_delta.write_n(state, r1, d1, y1, p), r0)
        plain = [r0 * (r1 * plain[k] + d1[k] * p * y1) for k in range(3)]
        state = hc_delta.write_per_token_n(state, f, gt, d2, y2)
        plain = [f * plain[k] + d2[k] * gt * y2 for k in range(3)]
        for (D, s), ref in zip(state, plain):
            self.assertIsNone(s)
            torch.testing.assert_close(D, ref, rtol=1e-14, atol=1e-14)
        torch.testing.assert_close(hc_delta.read_n(x, state, a), x + sum(a[k] * plain[k] for k in range(3)),
                                   rtol=1e-14, atol=1e-14)
        # A per-token write as the first write: the scale is per-token.
        (D, s), = hc_delta.write_per_token_n(hc_delta.initial_state(2), f, gt, (d2[0],), y2)
        torch.testing.assert_close(s * D, d2[0] * gt * y2, rtol=1e-14, atol=1e-14)

    def test_gradcheck(self):
        torch.manual_seed(2)
        leaf = lambda *shape: torch.randn(*shape, dtype=F64, requires_grad=True)
        x, y0, y1, a, d0, d1, r0, r1, r2 = leaf(1, 3, 6), leaf(1, 3, 6), leaf(1, 3, 6), *(leaf(()) for _ in range(6))

        def step(x, y0, y1, a, d0, d1, r0, r1, r2):
            D, s = hc_delta.write(None, None, r0, d0, y0)
            u0 = hc_delta.read(x, D, s, a)
            D, s = hc_delta.write(D, hc_delta.rescale(s, r2), r1, d1, y1 * u0)
            return hc_delta.read(u0, D, s, a)
        self.assertTrue(torch.autograd.gradcheck(step, (x, y0, y1, a, d0, d1, r0, r1, r2)))

    def test_gradcheck_n_streams(self):
        torch.manual_seed(4)
        leaf = lambda *shape: torch.randn(*shape, dtype=F64, requires_grad=True)
        x, y0, y1, y2 = (leaf(1, 3, 6) for _ in range(4))
        a, d0, d1, d2 = (leaf(3) for _ in range(4))
        r0, r1, p = leaf(()), leaf(()), leaf(())
        f, gt = leaf(1, 3, 1), leaf(1, 3, 1)

        def step(x, y0, y1, y2, a, d0, d1, d2, r0, r1, p, f, gt):
            state = hc_delta.write_n(hc_delta.initial_state(4), r0, d0.unbind(0), y0)
            u0 = hc_delta.read_n(x, state, a.unbind(0))
            state = hc_delta.rescale_n(hc_delta.write_n(state, r1, d1.unbind(0), y1 * u0, p), r0)
            state = hc_delta.write_per_token_n(state, f, gt, d2.unbind(0), y2)
            return hc_delta.read_n(u0, state, a.unbind(0))
        self.assertTrue(torch.autograd.gradcheck(step, (x, y0, y1, y2, a, d0, d1, d2, r0, r1, p, f, gt)))


class StaticStreamsReferenceTests(unittest.TestCase):
    """The lean form is the n-stream net with static H_pre / H_post, H_res = r I, mean readout."""

    def test_lean_equals_n_streams(self):
        w = toy_weights()
        off = toy_forward(w, "off")
        for n in (2, 3, 4):
            for last in range(11):
                for seed in (0, 1):
                    with self.subTest(n=n, last_layer=last, seed=seed):
                        pre, post = random_static(n, last, 100 * n + 10 * last + seed)
                        a, d, cscale = lean_from_static(n, last, pre, post)
                        ref = toy_forward(w, "ref", last, n, pre=pre, post=post)
                        lean = toy_forward(w, "lean", last, n, a=a, d=d, cscale=cscale)
                        torch.testing.assert_close(lean, ref, rtol=0, atol=1e-12)
                        self.assertGreater((lean - off).abs().max().item(), 1e-4)

    def test_mean_one_writes_need_no_post_lambda_change(self):
        w = toy_weights(seed=1)
        for n, last in ((2, 6), (4, 10), (3, 9)):
            with self.subTest(n=n, last_layer=last):
                reads, writes = sites(last)
                a = random_gains((len(reads), n - 1), 30 + n, 1.0)
                d = random_gains((len(writes), n - 1), 40 + n)
                pre, post = static_from_lean(n, last, a, d)
                ref = toy_forward(w, "ref", last, n, pre=pre, post=post)
                lean = toy_forward(w, "lean", last, n, a=as_sites(a), d=as_sites(d))
                torch.testing.assert_close(lean, ref, rtol=0, atol=1e-12)

    def test_d_zero_is_the_record(self):
        w = toy_weights(seed=3)
        for n, last in ((2, 6), (4, 10), (3, 8)):
            with self.subTest(n=n, last_layer=last):
                reads, writes = sites(last)
                a = hc_delta.initial_a([SUBLAYERS.index(s) for s in reads], 0.75, n).double().view(len(reads), -1)
                d = torch.zeros(len(writes), n - 1, dtype=F64)
                self.assertTrue(torch.equal(toy_forward(w, "lean", last, n, a=as_sites(a), d=as_sites(d)),
                                            toy_forward(w, "off")))

    def test_last_layer_7_is_6(self):
        w = toy_weights(seed=6)
        a, d = random_gains((11, 3), 50, 1.0), random_gains((11, 3), 51)
        self.assertTrue(torch.equal(toy_forward(w, "lean", 7, 4, a=as_sites(a), d=as_sites(d)),
                                    toy_forward(w, "lean", 6, 4, a=as_sites(a), d=as_sites(d))))

    def test_gradients_match_the_reference(self):
        # Exact with a plain-autograd scale_add; the fused one sums its scalar gradients in fp32 (the trainer's
        # numerics), so there the write gains' gradients match to fp32 accuracy of the gradient scale.
        w = toy_weights(seed=4)
        plain = lambda r, x, p, y: r * x + p * y
        for fused in (False, True):
            for n, last in ((2, 6), (3, 8), (4, 10)):
                with self.subTest(fused=fused, n=n, last_layer=last), \
                        contextlib.nullcontext() if fused else patch.object(hc_delta, "scale_add", plain):
                    reads, writes = sites(last)
                    a = random_gains((len(reads), n - 1), 5, 1.0).requires_grad_()
                    d = random_gains((len(writes), n - 1), 6).requires_grad_()
                    grads = {}
                    for mode in ("ref", "lean"):
                        if mode == "ref":
                            pre, post = static_from_lean(n, last, a, d)
                            out = toy_forward(w, mode, last, n, pre=pre, post=post)
                        else:
                            out = toy_forward(w, mode, last, n, a=as_sites(a), d=as_sites(d))
                        grads[mode] = torch.autograd.grad(out.square().sum(), [a, d])
                    for got, ref in zip(grads["lean"], grads["ref"]):
                        atol = 1e-6 * ref.abs().max().item() if fused else 1e-12
                        torch.testing.assert_close(got, ref, rtol=0 if fused else 1e-10, atol=atol)
                        self.assertTrue(bool((got != 0).all()))


class CompileTests(unittest.TestCase):
    def test_fullgraph_trace_matches_eager(self):
        # The trainer compiles the model with fullgraph=True; aot_eager traces the same forward and backward
        # graphs on the CPU, without Inductor's code generation. bf16 activations, fp32 a and d.
        w = {k: v.to(torch.bfloat16) for k, v in toy_weights(seed=5).items()}
        for n, last in ((2, 6), (4, 10)):
            with self.subTest(n=n, last_layer=last):
                reads, writes = sites(last)
                params = [nn.Parameter(random_gains((len(reads), n - 1), 7, 1.0).float()),
                          nn.Parameter(random_gains((len(writes), n - 1), 8).float())]
                fn = lambda a, d: toy_forward(w, "lean", last, n, a=as_sites(a), d=as_sites(d)).float().square().sum()
                torch._dynamo.reset()
                compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
                eager = fn(*params)
                eager_grads = torch.autograd.grad(eager, params)
                traced = compiled(*params)
                traced_grads = torch.autograd.grad(traced, params)
                self.assertTrue(torch.equal(eager, traced))
                for x, y in zip(eager_grads, traced_grads):
                    self.assertTrue(torch.equal(x, y))
                    self.assertTrue(bool(x.any()))


class KnobTests(unittest.TestCase):
    def test_defaults(self):
        for env in ({}, {"RTX_HC_DELTA": ""}, {"RTX_HC_DELTA": "0"}):
            with self.subTest(env=env):
                config = import_config(**env)
                self.assertEqual((config.HC_DELTA, config.HC_DELTA_STREAMS, config.HC_DELTA_LAST_LAYER,
                                  config.HC_DELTA_A_INIT, config.HC_DELTA_D_INIT), (0, 2, 6, 0.75, 0.0))

    def test_values(self):
        config = import_config(RTX_HC_DELTA="1", RTX_HC_DELTA_LAST_LAYER="3", RTX_HC_DELTA_A_INIT="0.5",
                               RTX_HC_DELTA_D_INIT="0.1")
        self.assertEqual((config.HC_DELTA, config.HC_DELTA_STREAMS, config.HC_DELTA_LAST_LAYER,
                          config.HC_DELTA_A_INIT, config.HC_DELTA_D_INIT), (1, 2, 3, 0.5, 0.1))
        for last in range(11):
            self.assertEqual(import_config(RTX_HC_DELTA="1", RTX_HC_DELTA_LAST_LAYER=str(last)).HC_DELTA_LAST_LAYER, last)
        for n in (2, 3, 4):
            self.assertEqual(import_config(RTX_HC_DELTA="1", RTX_HC_DELTA_STREAMS=str(n)).HC_DELTA_STREAMS, n)
        # n = 2 keeps any read gain; n > 2 needs |a| < 1.
        self.assertEqual(import_config(RTX_HC_DELTA="1", RTX_HC_DELTA_A_INIT="1.5").HC_DELTA_A_INIT, 1.5)

    def test_rejects(self):
        for env in ({"RTX_HC_DELTA": "2"}, {"RTX_HC_DELTA": "1", "RTX_HC_DELTA_LAST_LAYER": "11"},
                    {"RTX_HC_DELTA": "1", "RTX_HC_DELTA_LAST_LAYER": "-1"},
                    {"RTX_HC_DELTA": "1", "RTX_HC_DELTA_STREAMS": "1"}, {"RTX_HC_DELTA": "1", "RTX_HC_DELTA_STREAMS": "5"},
                    {"RTX_HC_DELTA": "1", "RTX_HC_DELTA_STREAMS": "4", "RTX_HC_DELTA_A_INIT": "1"},
                    {"RTX_HC_DELTA_LAST_LAYER": "3"}, {"RTX_HC_DELTA_STREAMS": "4"},
                    {"RTX_HC_DELTA": "0", "RTX_HC_DELTA_D_INIT": "0.1"}):
            with self.subTest(env=env), self.assertRaises(AssertionError):
                import_config(**env)


class GateTests(unittest.TestCase):
    """tests/check_rtx5090.py wipes RTX_* (tools/run_pair.py runs it with the candidate's knobs): the knobs
    must survive, or the gate silently checks the record's model."""

    def configure(self, **env):
        check = load_gate()
        with patch.dict(os.environ, RTX_STALE_FLAG="1", **env):
            for key in KNOBS:
                if key not in env:
                    os.environ.pop(key, None)
            on = check.configure(SimpleNamespace(seed=999, val_seq_len=65536))
            return on, dict(os.environ)

    def test_knobs_survive_the_wipe(self):
        on, env = self.configure(RTX_HC_DELTA="1", RTX_HC_DELTA_STREAMS="4", RTX_HC_DELTA_LAST_LAYER="10")
        self.assertTrue(on)
        self.assertEqual((env["RTX_HC_DELTA"], env["RTX_HC_DELTA_STREAMS"], env["RTX_HC_DELTA_LAST_LAYER"]),
                         ("1", "4", "10"))
        self.assertNotIn("RTX_STALE_FLAG", env)
        self.assertEqual(env["RTX_MAX_STEPS"], "2")

    def test_off_without_the_knob(self):
        on, env = self.configure()
        self.assertFalse(on)
        self.assertFalse([k for k in env if k.startswith("RTX_HC_DELTA")])

    def test_gate_proof_line_is_the_models(self):
        check = load_gate()
        cases = ({}, {"RTX_HC_DELTA_LAST_LAYER": "3"}, {"RTX_HC_DELTA_A_INIT": "0.5", "RTX_HC_DELTA_D_INIT": "0.01"},
                 {"RTX_HC_DELTA_STREAMS": "4", "RTX_HC_DELTA_LAST_LAYER": "10"},
                 {"RTX_HC_DELTA_STREAMS": "3", "RTX_HC_DELTA_LAST_LAYER": "7"},
                 {"RTX_HC_DELTA_STREAMS": "4", "RTX_HC_DELTA_LAST_LAYER": "8"},
                 {"RTX_HC_DELTA_LAST_LAYER": "9"}, {"RTX_HC_DELTA_STREAMS": "4", "RTX_HC_DELTA_LAST_LAYER": "0"})
        for env in cases:
            with self.subTest(env=env):
                config = import_config(RTX_HC_DELTA="1", **env)
                n, last = config.HC_DELTA_STREAMS, hc_delta.effective_last_layer(config.HC_DELTA_LAST_LAYER)
                reads, writes = sites(last)
                model_line = hc_delta.proof_line(n, last, len(reads), len(writes), (len(reads) + len(writes)) * (n - 1),
                                                 config.HC_DELTA_A_INIT, config.HC_DELTA_D_INIT)
                self.assertEqual(check.hc_delta_proof_line(env), model_line)
        self.assertEqual(check.hc_delta_proof_line({}),
                         "RTX_HC_DELTA=1 streams=2 last_layer=6 reads=11 writes=11 params=22 init=a+-0.75,d0 static")
        self.assertEqual(check.hc_delta_proof_line({"RTX_HC_DELTA_STREAMS": "4", "RTX_HC_DELTA_LAST_LAYER": "10"}),
                         "RTX_HC_DELTA=1 streams=4 last_layer=10 reads=14 writes=16 params=90 init=a+-0.75,d0 static")

    def test_gate_uses_the_trainers_allocator(self):
        # The gate initializes CUDA before importing the trainer, so the trainer's own PYTORCH_ALLOC_CONF
        # came too late and the smoke measured ~4 GiB of slack the training run does not have.
        source = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        trainer_conf = re.search(r'os\.environ\["PYTORCH_ALLOC_CONF"\] = "([^"]+)"', source).group(1)
        with patch.dict(os.environ, PYTORCH_ALLOC_CONF="stale"):
            _, env = self.configure(RTX_HC_DELTA="1")
        self.assertEqual(env["PYTORCH_ALLOC_CONF"], trainer_conf)

    def test_configure_runs_before_torch_is_imported(self):
        # The allocator reads PYTORCH_ALLOC_CONF once, when CUDA initializes: configure() must come first.
        tree = ast.parse((ROOT / "tests" / "check_rtx5090.py").read_text(encoding="utf-8"))
        top_imports = [a.name for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
                       for a in node.names] + [node.module for node in tree.body if isinstance(node, ast.ImportFrom)]
        self.assertNotIn("torch", top_imports)
        body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_check").body
        lines = lambda pred: [n.lineno for n in body for s in ast.walk(n) if pred(s)]
        configure_at = lines(lambda s: isinstance(s, ast.Call) and getattr(s.func, "id", None) == "configure")
        torch_at = lines(lambda s: isinstance(s, ast.Import) and any(a.name == "torch" for a in s.names))
        self.assertTrue(configure_at and torch_at)
        self.assertLess(min(configure_at), min(torch_at))


class ModelWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpt, cls.off = build_gpt()
        _, cls.on = build_gpt(RTX_HC_DELTA="1")
        _, cls.on4 = build_gpt(RTX_HC_DELTA="1", RTX_HC_DELTA_STREAMS="4", RTX_HC_DELTA_LAST_LAYER="10")

    def test_sublayer_table(self):
        self.assertEqual([hc_delta.sublayer_name(s) for s in self.gpt.HC_DELTA_SUBLAYERS], SPEC_SUBLAYERS)
        self.assertEqual(self.gpt.HC_DELTA_WRITE_ONLY, WRITE_ONLY)

    def test_off_builds_nothing(self):
        self.assertFalse(self.off.hc_delta)
        self.assertFalse([n for n, _ in self.off.named_parameters() if "hc_" in n])
        self.assertFalse([n for n in self.off.state_dict() if "hc_" in n])
        self.assertFalse([n for n in vars(self.off) if n.startswith("hc_delta_")])

    def test_on_adds_only_two_fp32_parameters(self):
        off = [(n, tuple(p.shape), p.dtype) for n, p in self.off.named_parameters()]
        for model, shapes in ((self.on, ((11,), (11,))), (self.on4, ((14, 3), (16, 3)))):
            on = [(n, tuple(p.shape), p.dtype) for n, p in model.named_parameters()]
            self.assertEqual([e for e in on if not e[0].startswith("hc_delta_")], off)
            self.assertEqual([e for e in on if e[0].startswith("hc_delta_")],
                             [("hc_delta_a", shapes[0], torch.float32), ("hc_delta_d", shapes[1], torch.float32)])
            self.assertEqual([p.label for n, p in model.named_parameters() if n.startswith("hc_delta_")],
                             ["hc_delta_a", "hc_delta_d"])

    def test_init_proof_and_report_lines(self):
        m = self.on
        self.assertEqual(m.hc_delta_a.tolist(), [0.75, -0.75] * 5 + [0.75])
        self.assertFalse(bool(m.hc_delta_d.any()))
        self.assertEqual(m.hc_delta_proof_line(),
                         "RTX_HC_DELTA=1 streams=2 last_layer=6 reads=11 writes=11 params=22 init=a+-0.75,d0 static")
        self.assertEqual(load_gate().hc_delta_proof_line({}), m.hc_delta_proof_line())
        lines = m.hc_delta_report_lines()
        self.assertEqual(len(lines), 12)
        self.assertEqual(lines[0], "HC_DELTA sublayer=0a a=- d=+0.0000")
        self.assertEqual(lines[1], "HC_DELTA sublayer=0m a=+0.7500 d=+0.0000")
        self.assertEqual(lines[-1], "HC_DELTA sublayer=6m a=+0.7500 d=-")

    def test_four_streams_init_proof_and_report_lines(self):
        m = self.on4
        self.assertFalse(bool(m.hc_delta_d.any()))
        torch.testing.assert_close(m.hc_delta_a.abs(), torch.full((14, 3), 0.6 * 2 ** -0.5))
        self.assertEqual(m.hc_delta_proof_line(),
                         "RTX_HC_DELTA=1 streams=4 last_layer=10 reads=14 writes=16 params=90 init=a+-0.75,d0 static")
        self.assertEqual(load_gate().hc_delta_proof_line({"RTX_HC_DELTA_STREAMS": "4", "RTX_HC_DELTA_LAST_LAYER": "10"}),
                         m.hc_delta_proof_line())
        lines = m.hc_delta_report_lines()
        self.assertEqual(len(lines), 17)
        self.assertEqual(lines[0], "HC_DELTA sublayer=0a a=- d=+0.0000,+0.0000,+0.0000 pre=- "
                                   "post=1.0000,1.0000,1.0000,1.0000")
        self.assertEqual(lines[1], "HC_DELTA sublayer=0m a=+0.4243,+0.4243,+0.4243 d=+0.0000,+0.0000,+0.0000 "
                                   "pre=0.7000,0.1000,0.1000,0.1000 post=1.0000,1.0000,1.0000,1.0000")
        self.assertTrue(lines[2].endswith("pre=0.1000,0.7000,0.1000,0.1000 post=1.0000,1.0000,1.0000,1.0000"))
        self.assertTrue(lines[12].startswith("HC_DELTA sublayer=8a a=- d="))
        self.assertTrue(lines[-1].startswith("HC_DELTA sublayer=10m a=") and lines[-1].endswith("d=- pre="
                                             "0.1000,0.1000,0.1000,0.7000 post=-"))

    def test_last_layer_7_builds_last_layer_6(self):
        _, m = build_gpt(RTX_HC_DELTA="1", RTX_HC_DELTA_STREAMS="3", RTX_HC_DELTA_LAST_LAYER="7")
        self.assertEqual(m.hc_delta_last_layer, 6)
        self.assertEqual((m.hc_delta_reads, m.hc_delta_writes), sites(6))
        self.assertEqual(tuple(m.hc_delta_a.shape), (11, 2))
        self.assertIn("streams=3 last_layer=6 reads=11 writes=11 params=44", m.hc_delta_proof_line())

    def test_every_forward_change_sits_behind_the_knob(self):
        """In GPT.forward every hc_delta call and hc_* name is under `if self.hc_delta`, so the knob-off
        forward runs the record's ops only."""
        tree = ast.parse((ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8"))
        forward = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "forward")
        parents = {child: node for node in ast.walk(forward) for child in ast.iter_child_nodes(node)}

        def tests_knob(test):
            return any(isinstance(n, ast.Attribute) and n.attr == "hc_delta" and isinstance(n.value, ast.Name)
                       and n.value.id == "self" for n in ast.walk(test))

        def guarded(node):
            child, parent = node, parents.get(node)
            while parent is not None:
                # `self.hc_delta and <cond>`: <cond> only runs with the knob on.
                if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.And) and child in parent.values[1:] \
                        and tests_knob(parent.values[0]):
                    return True
                if isinstance(parent, ast.If) and tests_knob(parent.test) and child in parent.body:
                    if isinstance(parent.test, ast.Name) or isinstance(parent.test, ast.Attribute) or (
                            isinstance(parent.test, ast.BoolOp) and isinstance(parent.test.op, ast.And)):
                        return True
                child, parent = parent, parents.get(parent)
            return False

        uses = [n for n in ast.walk(forward)
                if (isinstance(n, ast.Name) and (n.id == "hc_delta" or n.id.startswith("hc_")))
                or (isinstance(n, ast.Attribute) and n.attr.startswith("hc_delta_"))]
        self.assertGreater(len(uses), 30)
        self.assertEqual([ast.unparse(n) for n in uses if not guarded(n)], [])


class _RealForwardHarness:
    """GPT.forward itself in fp64 on the CPU, with each GPU kernel replaced by a plain-torch stand-in of the
    same interface (attention, MLP with the folded post-lambda, n-gram and value-embedding lookups, loss).
    The residual wiring under test is the model's own code, in both the training and the validation path.
    A small vocabulary keeps the fp64 models small; nothing in the residual path depends on it."""
    T, VOCAB = 128, 1000
    ENV = {"RTX_HC_DELTA": "1"}

    @staticmethod
    def prepare(model):
        """fp64, and the record's zero inits (c_proj, MUDD and gate output weights) replaced: they would hide
        wiring mistakes; non-unit lambdas tell r and the post-lambda apart. The same draws for every model."""
        g = torch.Generator().manual_seed(7)
        for p in model.parameters():
            p.data = p.data.double()
        model.ngram_sign_pool = model.ngram_sign_pool.double()
        model.ngram_cache = torch.randn(model.ngram_cache.shape, generator=g, dtype=F64)
        with torch.no_grad():
            model.mlp_bank[:, 1].normal_(0, 0.02, generator=g)
            for name in ("mudd_w2", "mudd_w2g", "mudd_gate_w2", "smear_gate.weight", "ve_gate_bank", "lm_head.weight"):
                model.get_parameter(name).normal_(0, 0.05, generator=g)
            model.resid_lambdas.add_(0.2 * torch.rand(model.resid_lambdas.shape, generator=g, dtype=F64))
            model.post_lambdas.add_(0.4 * torch.rand(model.post_lambdas.shape, generator=g, dtype=F64) - 0.2)
        return g

    @classmethod
    def setUpClass(cls):
        _, cls.off = build_gpt(cls.VOCAB)
        _, cls.on = build_gpt(cls.VOCAB, **cls.ENV)
        for model in (cls.off, cls.on):
            g = cls.prepare(model)
        cls.off.load_state_dict({k: v for k, v in cls.on.state_dict().items() if not k.startswith("hc_delta_")})
        cls.inputs = torch.randint(0, cls.VOCAB, (cls.T,), generator=g)
        cls.slots = torch.randint(0, cls.off.ngram_cache.size(0), (2 * cls.T,), generator=g)

    @contextlib.contextmanager
    def stand_ins(self, model):
        T, cls, module = self.T, type(model), type(model).forward.__globals__
        attn_cls = type(model.attn["0"])

        def attention(self, x, args, qk_w, v_w, o_w, qkv_fp8=None):
            y = F.linear(torch.tanh(F.linear(x, v_w)), o_w)
            y = y * args.o_gain if args.o_gain is not None else y
            return y + 0.1 * args.aux_v.mean(-1, keepdim=True) if args.aux_v is not None else y

        def mlp(self, x, c_fc, c_proj, fp8_args):
            y = torch.relu(F.linear(x, c_fc)).square() @ c_proj
            return y * fp8_args[-1] if fp8_args else y  # fp8: the post-lambda folded in (fold_p rides last)

        def loss(self, x, input_seq, target_seq, mtp, prefix, sampled):
            return (x.view(-1, x.size(-1)) @ self.lm_head.weight[:, :97]).logsumexp(-1)

        kernels = dict(
            ngram_embedding=lambda cache, slots, pool, ids, sink: cache[slots[:T]] + cache[slots[T:]],
            value_embed_lookup=lambda table, ids, k, grad: table.view(k, -1, table.size(-1))[:, ids].unbind(0),
            quantize_dual_layout_fused=lambda x, s, fmt: (x, x),
        )
        with patch.dict(module, kernels), patch.object(attn_cls, "forward", attention), \
                patch.object(cls, "_attn_fp8_weights", lambda self: {i: (None,) * 3 for i in module["ATTN_LAYERS"]}), \
                patch.object(cls, "_mlp_fp8_args", lambda self, slot, up, x_f8, fold_p: () if fold_p is None else (fold_p,)), \
                patch.object(cls, "_mlp", mlp), patch.object(cls, "_loss", loss):
            yield module

    def forward(self, model, train, fn=None):
        with self.stand_ins(model) as module:
            cfg = module["ForwardScheduleConfig"](mtp_weights=None, prefix_weight=None, ws_short=1, ws_long=1,
                                                  train_max_seq_len=self.T)
            model.train(train)
            run = fn(model) if fn else model
            return run(self.inputs, self.inputs, None, self.slots, cfg, window_masks=(None, None, None))

    @contextlib.contextmanager
    def gains(self, a=None, d=None):
        saved = self.on.hc_delta_a.data.clone(), self.on.hc_delta_d.data.clone()
        try:
            with torch.no_grad():
                if a is not None:
                    self.on.hc_delta_a.copy_(a)
                if d is not None:
                    self.on.hc_delta_d.copy_(d)
            yield
        finally:
            self.on.hc_delta_a.data, self.on.hc_delta_d.data = saved

    def check_init_reproduces_the_record_forward(self):
        for train in (True, False):
            with self.subTest(train=train), torch.no_grad():
                ref = self.forward(self.off, train)
                out = self.forward(self.on, train)
                self.assertTrue(torch.equal(out, ref))  # D = 0 exactly: x + 0 * D == x
                self.assertGreater(ref.std().item(), 1e-3)

    def check_deviation_streams_are_live(self):
        for train in (True, False):
            d = torch.full(self.on.hc_delta_d.shape, 0.3, dtype=F64)
            with self.subTest(train=train), self.gains(d=d), torch.no_grad():
                diff = (self.forward(self.on, train) - self.forward(self.off, train)).abs().max().item()
                self.assertGreater(diff, 1e-4)

    def check_one_backward_from_init(self):
        on, off = self.on, self.off
        for m in (on, off):
            m.zero_grad(set_to_none=True)
        try:
            self.forward(on, True).sum().backward()
            self.forward(off, True).sum().backward()
            a_grad, d_grad = on.hc_delta_a.grad, on.hc_delta_d.grad
            # D = 0: every write gain gets a gradient through the reads (a != 0); the read gains' is exactly 0.
            self.assertTrue(bool((d_grad != 0).all()), d_grad)
            self.assertIsNotNone(a_grad)
            self.assertFalse(bool(a_grad.any()))
            # The record's parameters get the record's gradients.
            for (name, p), q in zip(off.named_parameters(), [q for n, q in on.named_parameters()
                                                             if not n.startswith("hc_delta_")]):
                with self.subTest(param=name):
                    if p.grad is None:
                        self.assertIsNone(q.grad)
                    else:
                        # fp64 round-off only: the extra autograd nodes reorder the sums of multiply-used tensors' grads.
                        torch.testing.assert_close(q.grad, p.grad, rtol=1e-9, atol=1e-14)
        finally:
            for m in (on, off):
                m.zero_grad(set_to_none=True)

    def moved_d(self):
        shape = self.on.hc_delta_d.shape
        return torch.linspace(-0.3, 0.3, shape.numel(), dtype=F64).view(shape)

    def check_read_gains_learn_once_d_moves(self):
        on = self.on
        on.zero_grad(set_to_none=True)
        try:
            with self.gains(d=self.moved_d()):
                self.forward(on, True).sum().backward()
            self.assertTrue(bool((on.hc_delta_a.grad != 0).all()), on.hc_delta_a.grad)
            self.assertTrue(bool((on.hc_delta_d.grad != 0).all()), on.hc_delta_d.grad)
        finally:
            on.zero_grad(set_to_none=True)

    def check_fullgraph_trace_of_the_model_forward(self):
        # model/gpt.py's own forward with the knob on, traced with fullgraph=True (aot_eager: the trainer's
        # dynamo trace and AOT graphs, without Inductor), forward and backward equal to eager.
        on = self.on
        with self.gains(d=self.moved_d()):
            on.zero_grad(set_to_none=True)
            eager = self.forward(on, True).sum()
            eager.backward()
            eager_grads = on.hc_delta_a.grad.clone(), on.hc_delta_d.grad.clone()
            on.zero_grad(set_to_none=True)
            torch._dynamo.reset()
            traced = self.forward(on, True, lambda m: torch.compile(m, backend="aot_eager", fullgraph=True)).sum()
            traced.backward()
            try:
                torch.testing.assert_close(traced, eager, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(on.hc_delta_a.grad, eager_grads[0], rtol=1e-10, atol=1e-12)
                torch.testing.assert_close(on.hc_delta_d.grad, eager_grads[1], rtol=1e-10, atol=1e-12)
            finally:
                on.zero_grad(set_to_none=True)

    def check_site_order(self, expected):
        """Distinct gains name each site (the first of a site's n - 1 gains): W k = write k, R k = read k, P k =
        the per-token write k, S = a scale-only row; validation runs the same sites."""
        shape_a, shape_d = self.on.hc_delta_a.shape, self.on.hc_delta_d.shape
        a = (torch.arange(1, shape_a[0] + 1, dtype=F64) / 32).view(-1, *([1] * (len(shape_a) - 1))).expand(shape_a)
        d = (-torch.arange(1, shape_d[0] + 1, dtype=F64) / 32).view(-1, *([1] * (len(shape_d) - 1))).expand(shape_d)
        index = lambda g: int(round(abs(g[0].item()) * 32)) - 1
        module = type(self.on).forward.__globals__
        real = module["hc_delta"]
        for train in (True, False):
            events = []
            fake = SimpleNamespace(
                site_gains=real.site_gains, initial_state=real.initial_state,
                read_n=lambda x, st, g: (events.append(("R", index(g))), real.read_n(x, st, g))[1],
                write_n=lambda st, r, g, y, p=None: (events.append(("W", index(g))), real.write_n(st, r, g, y, p))[1],
                write_per_token_n=lambda st, f, gt, g, y: (events.append(("P", index(g))),
                                                           real.write_per_token_n(st, f, gt, g, y))[1],
                rescale_n=lambda st, r: (events.append(("S",)), real.rescale_n(st, r))[1])
            with self.subTest(train=train), self.gains(a, d), torch.no_grad(), patch.dict(module, hc_delta=fake):
                self.forward(self.on, train)
                self.assertEqual(events, expected)


class RealForwardTests(_RealForwardHarness, unittest.TestCase):
    """n = 2, layers 0-6 (the defaults)."""

    def test_init_reproduces_the_record_forward(self):
        self.check_init_reproduces_the_record_forward()

    def test_deviation_stream_is_live(self):
        self.check_deviation_streams_are_live()

    def test_reads_and_writes_in_spec_order(self):
        """Write k, then read k, from 0a to 6m, with the 4a rescale before 4m's read."""
        self.check_site_order([e for k in range(11) for e in ((("W", k), ("S",), ("R", k)) if k == 7
                                                                else (("W", k), ("R", k)))])

    def test_one_backward_from_init(self):
        self.check_one_backward_from_init()

    def test_read_gains_learn_once_d_moves(self):
        self.check_read_gains_learn_once_d_moves()

    def test_fullgraph_trace_of_the_model_forward(self):
        self.check_fullgraph_trace_of_the_model_forward()


class RealForwardFourStreamsTests(_RealForwardHarness, unittest.TestCase):
    """n = 4 through layer 10: the layer-7 rows, 8a / 10a write-only, 8m with the parallel MLP, the 9a row,
    the MUDD recombination's per-token factors on D at 10a, 10m read only."""
    ENV = {"RTX_HC_DELTA": "1", "RTX_HC_DELTA_STREAMS": "4", "RTX_HC_DELTA_LAST_LAYER": "10"}

    def test_init_reproduces_the_record_forward(self):
        self.check_init_reproduces_the_record_forward()

    def test_deviation_streams_are_live(self):
        self.check_deviation_streams_are_live()

    def test_reads_and_writes_in_spec_order(self):
        W, R = (lambda k: ("W", k)), (lambda k: ("R", k))
        S = ("S",)
        early = [e for k in range(11) for e in ((W(k), S, R(k)) if k == 7 else (W(k), R(k)))]  # 0a .. 6m's read
        late = [W(11), S, S, W(12), R(11), W(13), S, R(12), W(14), ("P", 15), R(13)]  # 6m 7a 7m 8a 8m 9a 9m 10a 10m
        self.check_site_order(early + late)

    def test_one_backward_from_init(self):
        self.check_one_backward_from_init()

    def test_read_gains_learn_once_d_moves(self):
        self.check_read_gains_learn_once_d_moves()

    def test_fullgraph_trace_of_the_model_forward(self):
        self.check_fullgraph_trace_of_the_model_forward()


# ---------------------------------------------------------------------------------------------------
# n = 2 bit for bit against the two-stream code (3ea0454) with this version's one fix, the fp32 scale in
# hc_delta.rescale (3ea0454 rounded bf16(r4m * r4a) at 4m's write: on these cases fp64 outputs moved 6e-6 relative,
# gradients up to 2e-4; L0 / L3 have no rescale before a write and are bit-identical to unpatched 3ea0454).
# tests/data/hc_delta_n2_golden.pt holds its outputs and gradients, made by n2_golden_outputs() run against that tree.

GOLDEN_CASES = (0, 3, 6)
GOLDEN_GRADS = ("hc_delta_a", "hc_delta_d", "resid_lambdas", "post_lambdas", "scalars", "mudd_b2", "mudd_gate_b2")


def n2_golden_outputs():
    """{f"L{last}_{train|eval}": output, f"L{last}_grad_{name}": gradient} with RTX_HC_DELTA=1 at the given last
    layers, random a and d, one thread (fixed summation order)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    harness = RealForwardTests("test_init_reproduces_the_record_forward")
    out = {}
    try:
        for last in GOLDEN_CASES:
            _, model = build_gpt(harness.VOCAB, RTX_HC_DELTA="1", RTX_HC_DELTA_LAST_LAYER=str(last))
            g = harness.prepare(model)
            harness.inputs = torch.randint(0, harness.VOCAB, (harness.T,), generator=g)
            harness.slots = torch.randint(0, model.ngram_cache.size(0), (2 * harness.T,), generator=g)
            with torch.no_grad():
                model.hc_delta_a.copy_(torch.randn(model.hc_delta_a.shape, generator=g, dtype=F64))
                model.hc_delta_d.copy_(0.5 * torch.randn(model.hc_delta_d.shape, generator=g, dtype=F64))
            with torch.no_grad():
                out[f"L{last}_eval"] = harness.forward(model, False)
            model.zero_grad(set_to_none=True)
            loss = harness.forward(model, True)
            loss.square().sum().backward()
            out[f"L{last}_train"] = loss.detach()
            for name in GOLDEN_GRADS:
                out[f"L{last}_grad_{name}"] = model.get_parameter(name).grad
            del model
    finally:
        torch.set_num_threads(threads)
    return out


class TwoStreamGoldenTests(unittest.TestCase):
    def test_two_streams_are_bit_identical_to_the_two_stream_code(self):
        golden = torch.load(GOLDEN_PATH, weights_only=True)
        meta = golden.pop("meta")
        got = n2_golden_outputs()
        self.assertEqual(sorted(got), sorted(golden))
        same_torch = meta["torch"] == torch.__version__
        for key, ref in golden.items():
            with self.subTest(key=key):
                if same_torch:
                    self.assertTrue(torch.equal(got[key], ref), key)
                else:  # another torch build may sum in another order; the forward is still the same ops
                    torch.testing.assert_close(got[key], ref, rtol=1e-12, atol=1e-14)
        self.assertEqual(meta["commit"], "3ea0454+rescale-fp32")


class OptimizerWiringTests(unittest.TestCase):
    def manager(self, on):
        with stubbed_track_modules():
            training = importlib.import_module("track_1_short.training")
            with patch.object(training, "AnvilAndAdam", MagicMock()), \
                    patch.object(training.TrainingManager, "reset", lambda self, state=None: None):
                return training.TrainingManager(SimpleNamespace(hc_delta=on, named_parameters=lambda: []),
                                                SimpleNamespace(split_step=0), bank_update=None)

    def test_off_table_has_no_entries(self):
        off = self.manager(False)
        for table in (off.param_table, off.scatter_order, off.work_order):
            self.assertFalse([k for k in table if k.startswith("hc_")])

    def test_on_adds_two_post_lambda_entries(self):
        off, on = self.manager(False), self.manager(True)
        hc = ["hc_delta_a", "hc_delta_d"]
        self.assertEqual({k: v for k, v in on.param_table.items() if k not in hc}, off.param_table)
        for label in hc:
            self.assertEqual(on.param_table[label], {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.95],
                                                     "lr_mul": 1.0, "wd_mul": 0.0})
            self.assertEqual(on.param_table[label], off.param_table["post_lambdas"])
        for name in ("scatter_order", "work_order"):
            a, b = getattr(off, name), getattr(on, name)
            at = a.index("post_lambdas") + 1
            self.assertEqual(b, a[:at] + hc + a[at:])

    def test_orders_cover_exactly_the_model_labels(self):
        # AnvilAndAdam asserts scatter_order and work_order equal the present labels.
        for env in ({}, {"RTX_HC_DELTA": "1"}, {"RTX_HC_DELTA": "1", "RTX_HC_DELTA_STREAMS": "4",
                                                 "RTX_HC_DELTA_LAST_LAYER": "10"}):
            with self.subTest(env=env):
                _, model = build_gpt(1000, **env)
                labels = {p.label for p in model.parameters()}
                m = self.manager(model.hc_delta)
                self.assertEqual(set(m.scatter_order), labels)
                self.assertEqual(set(m.work_order), labels)
                self.assertTrue(labels <= set(m.param_table))


if __name__ == "__main__":
    unittest.main()
