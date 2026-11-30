"""CPU tests of the n-stream residual (RTX_HC_STREAMS, experiment/hc-streams).

perf/hyper_streams.py against fp64 references and gradcheck; a toy net with model/gpt.py's residual wiring
that must reproduce the single-stream net at init; the knob; the model's hc_* parameters (GPT built on the
CPU with the GPU kernel modules stubbed, never run); the optimizer table; a fullgraph trace. GPU integration:
tests/check_rtx5090.py with RTX_HC_STREAMS=4, and the one-off tests/check_hc_equivalence.py.
RTX_HC_STREAMS_LAST_LAYER (streams in layers 0..L, collapsed after L): LastLayer* classes at the end.
"""
import ast
import contextlib
import importlib
import importlib.abc
import importlib.machinery
import math
import os
import re
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch import nn
import torch.nn.functional as F

from track_1_short.perf import hyper_streams as hs
from track_1_short.perf.residual_fusion import RMS_NORM_EPS

ROOT = Path(__file__).resolve().parents[1]
F64 = torch.float64
SPEC_SUBLAYERS = "0a 0m 1a 1m 2a 2m 3a 3m 4m 5a 5m 6m 8a 8m 9m 10a 10m".split()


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
    """Fresh imports of track_1_short under PORTABLE=1 (+ env), with GPU kernels stubbed; every module
    and environment entry is restored on exit."""
    finder = _KernelStubs()
    with patch.dict(sys.modules), patch.dict(os.environ, PORTABLE="1", **env):
        for name in [n for n in sys.modules if n == "track_1_short" or n.startswith("track_1_short.")]:
            del sys.modules[name]
        sys.meta_path.insert(0, finder)
        try:
            yield
        finally:
            sys.meta_path.remove(finder)


def import_config(value=None, last_layer=None):
    """portable/config.py imported with RTX_HC_STREAMS=value, RTX_HC_STREAMS_LAST_LAYER=last_layer (None: unset)."""
    env = {k: v for k, v in (("RTX_HC_STREAMS", value), ("RTX_HC_STREAMS_LAST_LAYER", last_layer)) if v is not None}
    with patch.dict(sys.modules), patch.dict(os.environ, env):
        for key in ("RTX_HC_STREAMS", "RTX_HC_STREAMS_LAST_LAYER"):
            if key not in env:
                os.environ.pop(key, None)
        sys.modules.pop("track_1_short.portable.config", None)
        return importlib.import_module("track_1_short.portable.config")


class _Fp8CacheStub(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


def build_gpt(streams, last_layer=None):
    """The real GPT, built on the CPU at RTX_HC_STREAMS=streams (and RTX_HC_STREAMS_LAST_LAYER=last_layer
    unless None; kernel helpers stubbed), cast as main() does. Returns (gpt module, model)."""
    env = {} if last_layer is None else {"RTX_HC_STREAMS_LAST_LAYER": str(last_layer)}
    with stubbed_track_modules(RTX_HC_STREAMS=str(streams), **env):
        gpt = importlib.import_module("track_1_short.model.gpt")
        with patch.object(gpt, "PackedQKVFP8Cache", _Fp8CacheStub), \
                patch.object(gpt, "lm_head_inverse_scale", lambda w_s, device: torch.ones(1)), \
                patch.object(gpt, "quantize_weights_dual_ntiles", lambda h, d: 1):
            torch.manual_seed(0)
            model = gpt.GPT(vocab_size=50257, num_layers=11, num_heads=6, head_dim=128, model_dim=768,
                            max_seq_len=256, ngram_dim=importlib.import_module("track_1_short.ngram_table").NGRAM_DIM,
                            world_size=1, device=torch.device("cpu"))
        model.cast_matrix_weights_bf16()
        return gpt, model


def init_params(num_sublayers, n, dim, dtype=F64, phi_scale=0.0, seed=0):
    """(phi, alpha, bias) at the model's init (phi_scale = 0) or with a random phi."""
    g = torch.Generator().manual_seed(seed)
    phi = phi_scale * torch.randn(num_sublayers, n, dim, 2 * n, generator=g, dtype=F64)
    alpha = torch.full((num_sublayers, 2), hs.HC_ALPHA_INIT, dtype=F64)
    return phi.to(dtype), alpha, hs.initial_bias(num_sublayers, n).to(F64)


# ---------------------------------------------------------------------------------------------------
# The toy net: model/gpt.py's residual wiring at D = 16, with the same site types in the same order.
# streams = 0 is the record's single-stream wiring written out plainly (no hyper_streams call).

TOY_D, TOY_T, TOY_K = 16, 6, 5           # model dim, tokens, n-gram slice width
TOY_SUBLAYERS = 8                        # s0..s7; s4 and s6 are write-only (they read norm(cache[7]))
TOY_WRITE_ONLY = (4, 6)


def toy_weights(seed=0, dtype=F64):
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape, s=1.0: (s * torch.randn(*shape, generator=g, dtype=F64)).to(dtype)
    return dict(
        x0=r(1, TOY_T, TOY_D), bigram=r(1, TOY_T, TOY_K),
        W=r(TOY_SUBLAYERS, TOY_D, TOY_D, s=0.4), lam=(1.0 + 0.1 * torch.rand(6, generator=g, dtype=F64)).to(dtype),
        wg=r(TOY_D, 3, s=0.3), wmu=r(TOY_D, 14, s=0.3), wmix=r(TOY_D, 2, s=0.3), wout=r(TOY_D, 7, s=0.5),
    )


def toy_forward(w, streams, hc=None):
    """Output (1, T, 7). streams = 0: the single-stream wiring; else n streams with hc = (phi, alpha, bias)."""
    norm = lambda t: F.rms_norm(t, (t.size(-1),))
    sub = lambda s, inp: 0.5 * torch.tanh(norm(inp) @ w["W"][s])            # a sublayer's F
    lam, x0, bigram, K = w["lam"], w["x0"], w["bigram"], TOY_K

    def coefs(x, s):
        return hs.coefficients(x, hc[0][s], hc[1][s], hc[2][s])

    def read(x, s):
        if not streams:
            return x, None
        pre, post = coefs(x, s)
        return hs.read(x, pre), post

    def write(x, r, post, y):
        return r * x + y if not streams else hs.write(x, r, post, y)

    R = (lambda t: t) if not streams else hs.readout

    def inject(x, gate):                                                     # _inject: x0 and the slice
        x = x + x0 * gate[..., :1]
        x[..., :K] = x[..., :K] + bigram * gate[..., 1:2]
        return x

    x = x0.clone()
    x[..., :K] = x[..., :K] + bigram * 0.3                                   # layer-0 bigram injection
    cache = {0: x}
    if streams:
        x = x.unsqueeze(0).repeat(streams, 1, 1, 1)
    gate = torch.sigmoid(x0 @ w["wg"])                                       # "pre gate" from x0
    u, post = read(x, 0)                                                     # 0a: read, F, write, inject
    x = inject(write(x, lam[0], post, sub(0, u)), gate)
    u, post = read(x, 1)                                                     # 0m
    x = write(x, lam[1], post, sub(1, u))
    cache[3] = R(x)
    x = inject(lam[2] * x, gate)                                             # a scale-only row (4a)
    gate = torch.sigmoid(R(x) @ w["wg"])                                     # "post gate" from R(X)
    u, post = read(x, 2)                                                     # 4m
    x = write(x, lam[3], post, sub(2, u))
    x = x + gate[..., 2:3] * cache[3]                                        # layer-6 skip
    u, post = read(x, 3)                                                     # 6m
    x = write(x, lam[4], post, sub(3, u))
    x = lam[5] * inject(lam[4] * x, gate)                                    # 7a, 7m
    cache[7] = R(x)
    late_in = norm(cache[7])
    post = coefs(x, 4)[1] if streams else None                               # 8a: write-only
    x = write(x, lam[0], post, sub(4, late_in))
    u, post = read(x, 5)                                                     # 8m
    x = write(x, lam[1], post, sub(5, u))
    cache[9] = R(x)                                                          # layer 10 (MUDD)
    mu = (cache[9] @ w["wmu"]).split(1, dim=-1)
    v = mu[2] * cache[9]                                                     # a value use of R(X)
    x = (1 + mu[5]) * x + mu[3] * cache[0] + mu[4] * cache[7]
    post = coefs(x, 6)[1] if streams else None                               # 10a: write-only
    x = write(x, mu[8], post, mu[9] * sub(6, late_in + v)) + mu[10] * cache[0]
    x[..., :K] = x[..., :K] + mu[11] * bigram
    u, post = read(x, 7)                                                     # 10m
    x = write(x, mu[12], post, mu[13] * sub(7, u))
    x = R(x)                                                                 # post-loop mix
    mix = (x @ w["wmix"]).split(1, dim=-1)
    x = x + mix[0] * cache[0] + mix[1] * cache[7]
    return norm(x) @ w["wout"]


class CoefficientTests(unittest.TestCase):
    def test_rstd_einsum_equals_flatten_rmsnorm_matmul(self):
        torch.manual_seed(0)
        n, B, T, D = 4, 2, 3, 24
        x = torch.randn(n, B, T, D, dtype=F64)
        phi = torch.randn(n, D, 2 * n, dtype=F64)
        alpha = torch.tensor([0.7, -1.3], dtype=F64)
        bias = torch.randn(2 * n, dtype=F64)
        pre, post = hs.coefficients(x, phi, alpha, bias)
        flat = x.permute(1, 2, 0, 3).reshape(B, T, n * D)
        normed = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + RMS_NORM_EPS)
        h = normed @ phi.reshape(n * D, 2 * n)
        torch.testing.assert_close(pre, torch.sigmoid(alpha[0] * h[..., :n] + bias[:n]), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(post, 2 * torch.sigmoid(alpha[1] * h[..., n:] + bias[n:]), rtol=1e-12, atol=1e-12)
        self.assertEqual(tuple(pre.shape), (B, T, n))

    def test_bf16_state_gives_fp32_coefficients(self):
        x = torch.randn(4, 1, 8, 32).bfloat16()
        phi = torch.zeros(4, 32, 8).bfloat16()
        pre, post = hs.coefficients(x, phi, torch.full((2,), 0.01), hs.initial_bias(1, 4)[0])
        self.assertEqual((pre.dtype, post.dtype), (torch.float32, torch.float32))
        self.assertTrue(torch.equal(post, torch.ones_like(post)))  # phi = 0, b_post = 0: H_post = 1 exactly
        torch.testing.assert_close(pre[0, 0], torch.tensor([0.7, 0.1, 0.1, 0.1]))

    def test_initial_bias_rotates_the_main_stream(self):
        bias = hs.initial_bias(17, 4)
        self.assertEqual(tuple(bias.shape), (17, 8))
        pre = torch.sigmoid(bias[:, :4].double())
        for s in range(17):
            expected = torch.full((4,), 0.1, dtype=F64)
            expected[s % 4] = 0.7
            torch.testing.assert_close(pre[s], expected, rtol=1e-6, atol=1e-7)
        self.assertTrue(torch.equal(bias[:, 4:], torch.zeros(17, 4)))


class ReadWriteTests(unittest.TestCase):
    def test_match_hand_loops(self):
        torch.manual_seed(1)
        n, B, T, D = 3, 1, 5, 12
        x, y = torch.randn(n, B, T, D, dtype=F64), torch.randn(B, T, D, dtype=F64)
        pre, post = torch.rand(B, T, n, dtype=F64), 2 * torch.rand(B, T, n, dtype=F64)
        r = torch.tensor(1.05, dtype=F64)
        mu = torch.randn(B, T, 1, dtype=F64)
        u = sum(pre[..., j:j + 1] * x[j] for j in range(n))
        torch.testing.assert_close(hs.read(x, pre), u, rtol=1e-14, atol=1e-14)
        for lam in (r, mu):
            ref = torch.stack([lam * x[j] + post[..., j:j + 1] * y for j in range(n)])
            torch.testing.assert_close(hs.write(x, lam, post, y), ref, rtol=1e-14, atol=1e-14)
        torch.testing.assert_close(hs.readout(x), sum(x[j] for j in range(n)) / n, rtol=1e-14, atol=1e-14)

    def test_readout_accumulates_in_fp32(self):
        x = torch.randn(4, 1, 64, 32).bfloat16()
        self.assertTrue(torch.equal(hs.readout(x), x.float().mean(0).bfloat16()))
        self.assertEqual(hs.readout(x).dtype, torch.bfloat16)

    def test_gradcheck(self):
        torch.manual_seed(2)
        n, B, T, D = 2, 1, 3, 6
        x = torch.randn(n, B, T, D, dtype=F64, requires_grad=True)
        phi = torch.randn(n, D, 2 * n, dtype=F64, requires_grad=True)
        alpha = torch.tensor([0.5, 0.8], dtype=F64, requires_grad=True)
        bias = torch.randn(2 * n, dtype=F64, requires_grad=True)
        y = torch.randn(B, T, D, dtype=F64, requires_grad=True)
        r = torch.tensor(1.1, dtype=F64, requires_grad=True)

        def step(x, phi, alpha, bias, y, r):
            pre, post = hs.coefficients(x, phi, alpha, bias)
            return hs.readout(hs.write(x, r, post, y * hs.read(x, pre)))
        self.assertTrue(torch.autograd.gradcheck(step, (x, phi, alpha, bias, y, r)))


class EquivalenceTests(unittest.TestCase):
    """phi = 0 and H_post = 1: the n-stream toy net is the single-stream net, for any positive H_pre."""

    def test_streams_reproduce_one_stream_at_init(self):
        w = toy_weights()
        ref = toy_forward(w, 0)
        for n, seed in ((2, 0), (4, 1), (8, 2)):
            with self.subTest(n=n):
                phi, alpha, bias = init_params(TOY_SUBLAYERS, n, TOY_D)
                g = torch.Generator().manual_seed(seed)
                bias[:, :n] = 3 * torch.randn(TOY_SUBLAYERS, n, generator=g, dtype=F64)  # any H_pre in (0, 1)
                alpha = torch.randn(TOY_SUBLAYERS, 2, generator=g, dtype=F64)       # any alpha: h = 0
                out = toy_forward(w, n, (phi, alpha, bias))
                torch.testing.assert_close(out, ref, rtol=0, atol=1e-12)

    def test_gradients_of_shared_weights_match(self):
        w = toy_weights(seed=3)
        leaves = {k: v.clone().requires_grad_(True) for k, v in w.items()}
        ref = torch.autograd.grad(toy_forward(leaves, 0).square().sum(), list(leaves.values()))
        out = toy_forward(leaves, 4, init_params(TOY_SUBLAYERS, 4, TOY_D))
        got = torch.autograd.grad(out.square().sum(), list(leaves.values()))
        for name, a, b in zip(leaves, got, ref):
            with self.subTest(weight=name):
                torch.testing.assert_close(a, b, rtol=0, atol=1e-12)

    def test_post_one_over_n_does_not_reproduce(self):
        # H_post = 1/n shrinks every sublayer's update n-fold under the mean readout.
        w, n = toy_weights(), 4
        phi, alpha, bias = init_params(TOY_SUBLAYERS, n, TOY_D)
        bias[:, n:] = math.log((1 / (2 * n)) / (1 - 1 / (2 * n)))  # 2 sigmoid(b) = 1/n
        diff = (toy_forward(w, n, (phi, alpha, bias)) - toy_forward(w, 0)).abs().max().item()
        self.assertGreater(diff, 1e-3)


class SymmetryTests(unittest.TestCase):
    def test_one_backward_breaks_the_post_symmetry(self):
        w, n = toy_weights(seed=4), 4
        phi, alpha, bias = init_params(TOY_SUBLAYERS, n, TOY_D)
        bias.requires_grad_(True)
        out = toy_forward(w, n, (phi, alpha, bias))
        (grad,) = torch.autograd.grad(out.square().sum(), [bias])
        post = grad[:, n:]
        spread = post.amax(-1) - post.amin(-1)
        scale = post.abs().amax()
        # Every sublayer but the last: the streams' post gradients differ (rotating H_pre biases).
        for s in range(TOY_SUBLAYERS - 1):
            self.assertGreater(spread[s].item(), 1e-8 * scale.item(), f"sublayer {s}")
        # The first sublayer sees every stream read with a different weight later: all n differ.
        first = post[0].tolist()
        self.assertEqual(len({round(v, 12) for v in first}), n)
        # The last write has no later read; the mean readout weighs all streams alike (inherent).
        torch.testing.assert_close(post[-1], post[-1, :1].expand(n), rtol=1e-10, atol=1e-14)


class CompileTests(unittest.TestCase):
    def test_fullgraph_trace_matches_eager(self):
        # The trainer compiles the model with fullgraph=True; aot_eager traces the same forward and backward
        # graphs on the CPU, without Inductor's code generation. bf16 state and phi, fp32 alpha and bias.
        n = 4
        w = {k: v.to(torch.bfloat16) for k, v in toy_weights(seed=5).items()}
        phi, alpha, bias = init_params(TOY_SUBLAYERS, n, TOY_D, phi_scale=0.05, seed=5)
        params = [nn.Parameter(phi.bfloat16()), nn.Parameter(alpha.float()), nn.Parameter(bias.float())]
        fn = lambda phi, alpha, bias: toy_forward(w, n, (phi, alpha, bias)).float().square().sum()
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
        eager = fn(*params)
        eager_grads = torch.autograd.grad(eager, params)
        traced = compiled(*params)
        traced_grads = torch.autograd.grad(traced, params)
        self.assertTrue(torch.equal(eager, traced))
        for a, b in zip(eager_grads, traced_grads):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(all(bool(g.any()) for g in traced_grads))


class KnobTests(unittest.TestCase):
    def test_default_is_off(self):
        self.assertEqual(import_config().HC_STREAMS, 0)
        self.assertEqual(import_config("").HC_STREAMS, 0)
        self.assertEqual(import_config("0").HC_STREAMS, 0)

    def test_two_to_eight_only(self):
        for value in range(2, 9):
            self.assertEqual(import_config(str(value)).HC_STREAMS, value)
        for value in ("1", "9", "-1"):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                import_config(value)


class GateTests(unittest.TestCase):
    """tests/check_rtx5090.py wipes RTX_* (tools/run_pair.py runs it with the candidate's knobs): the
    knob must survive, or the gate silently checks the single-stream model."""

    def configure(self, **env):
        sys.path.insert(0, str(ROOT / "tests"))
        try:
            check = importlib.import_module("check_rtx5090")
        finally:
            sys.path.remove(str(ROOT / "tests"))
        with patch.dict(os.environ, RTX_STALE_FLAG="1", **env):
            if "RTX_HC_STREAMS" not in env:
                os.environ.pop("RTX_HC_STREAMS", None)
            streams = check.configure(SimpleNamespace(seed=999, val_seq_len=65536))
            return streams, dict(os.environ)

    def test_knob_survives_the_wipe(self):
        streams, env = self.configure(RTX_HC_STREAMS="4")
        self.assertEqual(streams, 4)
        self.assertEqual(env["RTX_HC_STREAMS"], "4")
        self.assertNotIn("RTX_STALE_FLAG", env)
        self.assertEqual(env["RTX_MAX_STEPS"], "2")

    def test_off_without_the_knob(self):
        streams, env = self.configure()
        self.assertEqual(streams, 0)
        self.assertNotIn("RTX_HC_STREAMS", env)

    def test_gate_uses_the_trainers_allocator(self):
        # The gate initializes CUDA before importing the trainer, so the trainer's own PYTORCH_ALLOC_CONF
        # came too late and the smoke measured ~4 GiB of slack the training run does not have.
        source = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        trainer_conf = re.search(r'os\.environ\["PYTORCH_ALLOC_CONF"\] = "([^"]+)"', source).group(1)
        with patch.dict(os.environ, PYTORCH_ALLOC_CONF="stale"):
            _, env = self.configure(RTX_HC_STREAMS="4")
        self.assertEqual(env["PYTORCH_ALLOC_CONF"], trainer_conf)

    def test_configure_runs_before_torch_is_imported(self):
        # The allocator reads PYTORCH_ALLOC_CONF once, when CUDA initializes: configure() must come first.
        for script, function in (("check_rtx5090.py", "run_check"), ("check_hc_equivalence.py", "run")):
            tree = ast.parse((ROOT / "tests" / script).read_text(encoding="utf-8"))
            top_imports = [a.name for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
                           for a in node.names] + [node.module for node in tree.body
                                                   if isinstance(node, ast.ImportFrom)]
            self.assertNotIn("torch", top_imports, script)
            body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function).body
            lines = lambda pred: [n.lineno for n in body for sub in ast.walk(n) if pred(sub)]
            configure_at = lines(lambda s: isinstance(s, ast.Call) and getattr(s.func, "id", None) == "configure")
            torch_at = lines(lambda s: isinstance(s, ast.Import) and any(a.name == "torch" for a in s.names))
            self.assertTrue(configure_at and torch_at, script)
            self.assertLess(min(configure_at), min(torch_at), script)


class ModelWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpt, cls.off = build_gpt(0)
        _, cls.on = build_gpt(4)

    def test_sublayer_table(self):
        gpt = self.gpt
        names = [f"{i}{'am'[kind]}" for i, kind in gpt.HC_SUBLAYERS]
        self.assertEqual(names, SPEC_SUBLAYERS)
        self.assertEqual(gpt.HC_WRITE_ONLY, ((8, 0), (10, 0)))
        self.assertEqual([gpt.HC_INDEX[s] for s in gpt.HC_SUBLAYERS], list(range(17)))

    def test_off_has_no_hc_parameters(self):
        self.assertEqual(self.off.hc_n, 0)
        self.assertFalse([n for n, _ in self.off.named_parameters() if n.startswith("hc_")])
        self.assertFalse([n for n in self.off.state_dict() if n.startswith("hc_")])

    def test_on_adds_only_hc_parameters(self):
        # Registered after the GPT's own parameters; named_parameters lists the submodules' weights
        # (lm_head, embed, smear_gate) after those, so the record's parameters keep their relative order.
        off = [(n, tuple(p.shape), p.dtype) for n, p in self.off.named_parameters()]
        on = [(n, tuple(p.shape), p.dtype) for n, p in self.on.named_parameters()]
        self.assertEqual([e for e in on if not e[0].startswith("hc_")], off)
        self.assertEqual([e for e in on if e[0].startswith("hc_")], [("hc_phi", (17, 4, 768, 8), torch.bfloat16),
                                                                     ("hc_alpha", (17, 2), torch.float32),
                                                                     ("hc_bias", (17, 8), torch.float32)])
        self.assertEqual([p.label for n, p in self.on.named_parameters() if n.startswith("hc_")],
                         ["hc_phi", "hc_alpha", "hc_bias"])

    def test_init_values_and_proof_line(self):
        m = self.on
        self.assertFalse(m.hc_phi.any().item())
        self.assertTrue(torch.equal(m.hc_alpha.data, torch.full((17, 2), 0.01)))
        self.assertTrue(torch.equal(m.hc_bias.data, hs.initial_bias(17, 4)))
        self.assertEqual(m.hc_proof_line(), "RTX_HC_STREAMS=4 hc_last_layer=10 hc_sublayers=17 hc_reads=15 "
                                            "hc_params=417962 init=replicate readout=mean h_res=identity")
        sys.path.insert(0, str(ROOT / "tests"))
        try:
            check = importlib.import_module("check_rtx5090")
        finally:
            sys.path.remove(str(ROOT / "tests"))
        self.assertEqual(check.hc_proof_line(4), m.hc_proof_line())  # the gate's expected line
        lines = m.hc_report_lines()
        self.assertEqual(len(lines), 17)
        self.assertEqual(lines[0], "HC_STREAMS sublayer=0a pre=0.7000 0.1000 0.1000 0.1000 "
                                   "post=1.0000 1.0000 1.0000 1.0000 alpha=0.0100 0.0100")
        self.assertTrue(lines[12].startswith("HC_STREAMS sublayer=8a ") and lines[12].endswith("(pre unused)"))

    def test_every_forward_change_sits_behind_the_knob(self):
        """In GPT.forward every hyper_streams call and hc_* name is under `if self.hc_n` (or its
        conditional expression), so the knob-off forward runs the record's ops only."""
        tree = ast.parse((ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8"))
        forward = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "forward")
        parents = {}
        for node in ast.walk(forward):
            for child in ast.iter_child_nodes(node):
                parents[child] = node

        # hc_live (RTX_HC_STREAMS_LAST_LAYER) is `bool(self.hc_n) and i <= self.hc_last_layer`: off when hc_n is.
        hc_live_defs = [n for n in ast.walk(forward) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == "hc_live" for t in n.targets)]
        self.assertEqual([ast.unparse(n.value) for n in hc_live_defs], ["bool(self.hc_n) and i <= self.hc_last_layer"])

        def tests_knob(test):
            return any((isinstance(n, ast.Attribute) and n.attr == "hc_n") or (isinstance(n, ast.Name) and n.id == "hc_live")
                       for n in ast.walk(test))

        def guarded(node):
            child, parent = node, parents.get(node)
            while parent is not None:
                if isinstance(parent, (ast.If, ast.IfExp)) and tests_knob(parent.test):
                    in_true = child in (parent.body if isinstance(parent, ast.If) else [parent.body])
                    if in_true and not (isinstance(parent.test, ast.UnaryOp) and isinstance(parent.test.op, ast.Not)):
                        return True
                child, parent = parent, parents.get(parent)
            return False

        uses = [n for n in ast.walk(forward)
                if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "hyper_streams")
                or (isinstance(n, ast.Name) and n.id.startswith("hc_") and n.id not in ("hc_params", "hc_live"))]
        self.assertGreater(len(uses), 20)
        self.assertEqual([ast.unparse(n) for n in uses if not guarded(n)], [])


class RealForwardTests(unittest.TestCase):
    """GPT.forward itself in fp64 on the CPU, with each GPU kernel replaced by a plain-torch stand-in of the
    same interface (attention, MLP with the folded post-lambda, n-gram and value-embedding lookups, loss).
    The residual wiring under test is the model's own code, in both the training and the validation path."""
    T = 128

    @classmethod
    def setUpClass(cls):
        _, cls.off = build_gpt(0)
        _, cls.on = build_gpt(4)
        for model in (cls.off, cls.on):
            g = torch.Generator().manual_seed(7)  # the same draws for both models
            for p in model.parameters():
                p.data = p.data.double()
            model.ngram_sign_pool = model.ngram_sign_pool.double()
            model.ngram_cache = torch.randn(model.ngram_cache.shape, generator=g, dtype=F64)
            # The record's zero inits (c_proj, MUDD and gate output weights) would hide wiring mistakes.
            with torch.no_grad():
                model.mlp_bank[:, 1].normal_(0, 0.02, generator=g)
                for name in ("mudd_w2", "mudd_w2g", "mudd_gate_w2", "smear_gate.weight", "ve_gate_bank"):
                    model.get_parameter(name).normal_(0, 0.05, generator=g)
        cls.off.load_state_dict({k: v for k, v in cls.on.state_dict().items() if not k.startswith("hc_")})
        cls.inputs = torch.randint(0, 50257, (cls.T,), generator=g)
        cls.slots = torch.randint(0, cls.off.ngram_cache.size(0), (2 * cls.T,), generator=g)

    def forward(self, model, train, fp64_head_norm=False, patches=None):
        """fp64_head_norm: rms_norm_with_head (layers 1, 2, 8) computed in fp64 like F.rms_norm, instead of
        its fp32 upcast (exact for bf16 input), which rounds norm(c u) and norm(u) differently at ~1e-7.
        patches: extra gpt module globals for this call (e.g. a recording `scale`)."""
        # Each build_gpt is a fresh import: patch the model's own class and module globals.
        T, cls, module = self.T, type(model), type(model).forward.__globals__
        attn_cls = type(model.attn["0"])
        def fp64_norm_with_head(x, width):
            normed = F.rms_norm(x, (x.size(-1),))
            return normed, normed[..., :width]
        head_norm = fp64_norm_with_head if fp64_head_norm else module["rms_norm_with_head"]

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
            rms_norm_with_head=head_norm,
            **(patches or {}),
        )
        cfg = module["ForwardScheduleConfig"](mtp_weights=None, prefix_weight=None, ws_short=1, ws_long=1,
                                              train_max_seq_len=T)
        with patch.dict(module, kernels), patch.object(attn_cls, "forward", attention), \
                patch.object(cls, "_attn_fp8_weights", lambda self: {i: (None,) * 3 for i in module["ATTN_LAYERS"]}), \
                patch.object(cls, "_mlp_fp8_args", lambda self, slot, up, x_f8, fold_p: () if fold_p is None else (fold_p,)), \
                patch.object(cls, "_mlp", mlp), patch.object(cls, "_loss", loss):
            model.train(train)
            return model(self.inputs, self.inputs, None, self.slots, cfg, window_masks=(None, None, None))

    def test_streams_reproduce_the_record_forward_at_init(self):
        for train in (True, False):
            with self.subTest(train=train):
                ref = self.forward(self.off, train, fp64_head_norm=True)
                out = self.forward(self.on, train, fp64_head_norm=True)
                torch.testing.assert_close(out, ref, rtol=0, atol=1e-12)
                self.assertGreater(ref.std().item(), 1e-3)

    def test_record_head_norm_leaves_only_an_fp32_rounding_gap(self):
        # With rms_norm_with_head's own fp32 upcast, norm(u) and norm(x) round apart at ~1e-7 on layers
        # 1 and 2; the loss gap stays at that level, far below the bf16 run's rounding (4e-3).
        for train in (True, False):
            with self.subTest(train=train):
                gap = (self.forward(self.on, train) - self.forward(self.off, train)).abs().max().item()
                self.assertLess(gap, 1e-8)

    def test_streams_are_live(self):
        on = self.on
        saved = on.hc_phi.data.clone(), on.hc_bias.data.clone()
        try:
            with torch.no_grad():
                on.hc_phi.normal_(0, 0.5)
                on.hc_bias[:, 4:].normal_(0, 1.0)
            diff = (self.forward(on, True) - self.forward(self.off, True)).abs().max().item()
        finally:
            on.hc_phi.data, on.hc_bias.data = saved
        self.assertGreater(diff, 1e-4)

    def test_one_backward_from_init(self):
        on, n = self.on, 4
        on.zero_grad(set_to_none=True)
        self.forward(on, True).sum().backward()
        bias, phi, alpha = on.hc_bias.grad, on.hc_phi.grad, on.hc_alpha.grad
        try:
            # phi = 0 makes h = 0: phi gets alpha * dL/dh, alpha gets h * dL/d(arg) = 0 until phi moves.
            self.assertTrue(bool(phi.any()))
            self.assertFalse(bool(alpha.any()))
            post = bias[:, n:]
            spread = post.amax(-1) - post.amin(-1)
            last = len(SPEC_SUBLAYERS) - 1
            for s in range(last):
                self.assertGreater(spread[s].item(), 1e-9 * post.abs().amax().item(), SPEC_SUBLAYERS[s])
            torch.testing.assert_close(post[last], post[last, :1].expand(n), rtol=1e-9, atol=1e-15)
            # 8a and 10a read norm(cache[7]), not the streams: their pre slots get no gradient at all.
            for s in (SPEC_SUBLAYERS.index("8a"), SPEC_SUBLAYERS.index("10a")):
                self.assertFalse(bool(bias[s, :n].any()), SPEC_SUBLAYERS[s])
        finally:
            on.zero_grad(set_to_none=True)


class OptimizerWiringTests(unittest.TestCase):
    def manager(self, hc_n):
        with stubbed_track_modules():
            training = importlib.import_module("track_1_short.training")
            with patch.object(training, "AnvilAndAdam", MagicMock()), \
                    patch.object(training.TrainingManager, "reset", lambda self, state=None: None):
                return training.TrainingManager(SimpleNamespace(hc_n=hc_n, named_parameters=lambda: []),
                                                SimpleNamespace(split_step=0), bank_update=None)

    def test_off_table_has_no_hc_entries(self):
        off = self.manager(0)
        for table in (off.param_table, off.scatter_order, off.work_order):
            self.assertFalse([k for k in table if k.startswith("hc_")])

    def test_on_adds_three_entries_next_to_post_lambdas(self):
        off, on = self.manager(0), self.manager(4)
        hc = ["hc_bias", "hc_phi", "hc_alpha"]
        self.assertEqual({k: v for k, v in on.param_table.items() if k not in hc}, off.param_table)
        self.assertEqual(on.param_table["hc_bias"], off.param_table["post_lambdas"])
        self.assertEqual(on.param_table["hc_phi"], off.param_table["mudd_w2"])
        self.assertEqual(on.param_table["hc_alpha"], off.param_table["_mudd_gate_scale"])
        for name in ("scatter_order", "work_order"):
            a, b = getattr(off, name), getattr(on, name)
            at = a.index("post_lambdas") + 1
            self.assertEqual(b, a[:at] + hc + a[at:])

    def test_orders_cover_exactly_the_model_labels(self):
        # AnvilAndAdam asserts scatter_order and work_order equal the present labels.
        for hc_n in (0, 4):
            with self.subTest(hc_n=hc_n):
                _, model = build_gpt(hc_n)
                labels = {p.label for p in model.parameters()}
                m = self.manager(hc_n)
                self.assertEqual(set(m.scatter_order), labels)
                self.assertEqual(set(m.work_order), labels)
                self.assertTrue(labels <= set(m.param_table))



# ---------------------------------------------------------------------------------------------------
# RTX_HC_STREAMS_LAST_LAYER = L: streams in layers 0..L, collapsed to R(X) right after layer L.

ACTIVE_SUBLAYERS = {L: [s for s in SPEC_SUBLAYERS if int(s[:-1]) <= L] for L in range(11)}
R7A = 1.5  # a bf16-exact resid lambda given only to layer 7's attention row: marks layer 7's scale() call


class LastLayerKnobTests(unittest.TestCase):
    def test_default_is_all_layers(self):
        self.assertEqual(import_config("4").HC_STREAMS_LAST_LAYER, 10)
        self.assertEqual(import_config("4", "").HC_STREAMS_LAST_LAYER, 10)
        self.assertEqual(import_config().HC_STREAMS_LAST_LAYER, 10)  # off: unused

    def test_range_and_needs_streams(self):
        for value in range(11):
            self.assertEqual(import_config("2", str(value)).HC_STREAMS_LAST_LAYER, value)
        for value in ("11", "-1"):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                import_config("4", value)
        for streams in (None, "0"):
            with self.subTest(streams=streams), self.assertRaises(AssertionError):
                import_config(streams, "6")

    def test_seven_counts_as_six(self):
        self.assertEqual([hs.effective_last_layer(L) for L in range(11)], [0, 1, 2, 3, 4, 5, 6, 6, 8, 9, 10])


class LastLayerGateTests(GateTests):
    def configure(self, **env):
        with patch.dict(os.environ):
            if "RTX_HC_STREAMS_LAST_LAYER" not in env:
                os.environ.pop("RTX_HC_STREAMS_LAST_LAYER", None)
            return super().configure(**env)

    def test_last_layer_survives_the_wipe(self):
        streams, env = self.configure(RTX_HC_STREAMS="4", RTX_HC_STREAMS_LAST_LAYER="6")
        self.assertEqual((streams, env["RTX_HC_STREAMS_LAST_LAYER"]), (4, "6"))
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(self.check().hc_last_layer(), 6)
        _, env = self.configure(RTX_HC_STREAMS="4")
        self.assertNotIn("RTX_HC_STREAMS_LAST_LAYER", env)
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(self.check().hc_last_layer(), 10)

    @staticmethod
    def check():
        sys.path.insert(0, str(ROOT / "tests"))
        try:
            return importlib.import_module("check_rtx5090")
        finally:
            sys.path.remove(str(ROOT / "tests"))

    def test_gate_proof_line_matches_the_model(self):
        check = self.check()
        for L in (0, 3, 4, 6, 7, 8, 9, 10):
            with self.subTest(L=L), patch.dict(os.environ, RTX_HC_STREAMS_LAST_LAYER=str(L)):
                _, model = build_gpt(2, L)
                self.assertEqual(check.hc_proof_line(2, check.hc_last_layer()), model.hc_proof_line())
                self.assertEqual(check.hc_num_sublayers(check.hc_last_layer()), model.hc_bias.size(0))


class LastLayerModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpt, cls.all = build_gpt(4)
        _, cls.explicit = build_gpt(4, 10)
        _, cls.six = build_gpt(4, 6)
        _, cls.seven = build_gpt(4, 7)

    def test_explicit_ten_is_the_default(self):
        shapes = lambda m: [(n, tuple(p.shape), p.dtype) for n, p in m.named_parameters()]
        self.assertEqual(shapes(self.explicit), shapes(self.all))
        self.assertEqual(self.explicit.hc_proof_line(), self.all.hc_proof_line())
        self.assertEqual(self.explicit.hc_sublayers, self.gpt.HC_SUBLAYERS)

    def test_six_keeps_layers_zero_to_six(self):
        m = self.six
        self.assertEqual(m.hc_last_layer, 6)
        self.assertEqual([f"{i}{'am'[k]}" for i, k in m.hc_sublayers], ACTIVE_SUBLAYERS[6])
        self.assertEqual(len(ACTIVE_SUBLAYERS[6]), 12)
        self.assertEqual([(n, tuple(p.shape)) for n, p in m.named_parameters() if n.startswith("hc_")],
                         [("hc_phi", (12, 4, 768, 8)), ("hc_alpha", (12, 2)), ("hc_bias", (12, 8))])
        # The rows are the default model's first 12 (same init, same rotation).
        self.assertTrue(torch.equal(m.hc_bias.data, self.all.hc_bias.data[:12]))
        self.assertEqual(m.hc_proof_line(), "RTX_HC_STREAMS=4 hc_last_layer=6 hc_sublayers=12 hc_reads=12 "
                                            "hc_params=295032 init=replicate readout=mean h_res=identity")
        lines = m.hc_report_lines()
        self.assertEqual([re.search(r"sublayer=(\S+)", line).group(1) for line in lines], ACTIVE_SUBLAYERS[6])
        self.assertFalse(any("(pre unused)" in line for line in lines))

    def test_seven_is_six(self):
        self.assertEqual(self.seven.hc_last_layer, 6)
        self.assertEqual(self.seven.hc_proof_line(), self.six.hc_proof_line())

    def test_eight_and_nine(self):
        for L, line in ((8, "hc_last_layer=8 hc_sublayers=14 hc_reads=13"), (9, "hc_last_layer=9 hc_sublayers=15 hc_reads=14")):
            with self.subTest(L=L):
                _, m = build_gpt(2, L)
                self.assertIn(line, m.hc_proof_line())
                self.assertEqual(len(m.hc_report_lines()), len(ACTIVE_SUBLAYERS[L]))
                self.assertTrue(m.hc_report_lines()[12].endswith("(pre unused)"))  # 8a


class LastLayerForwardTests(RealForwardTests):
    """GPT.forward in fp64 (RealForwardTests' stand-ins) with RTX_HC_STREAMS_LAST_LAYER=6 against the knob-off
    model and the default (all layers)."""

    @classmethod
    def setUpClass(cls):
        _, cls.off = build_gpt(0)
        _, cls.on = build_gpt(4)
        _, cls.six = build_gpt(4, 6)
        g = torch.Generator().manual_seed(7)
        for model in (cls.off, cls.on, cls.six):
            for p in model.parameters():
                p.data = p.data.double()
            model.ngram_sign_pool = model.ngram_sign_pool.double()
        g = torch.Generator().manual_seed(7)
        cls.off.ngram_cache = torch.randn(cls.off.ngram_cache.shape, generator=g, dtype=F64)
        with torch.no_grad():
            cls.off.mlp_bank[:, 1].normal_(0, 0.02, generator=g)
            for name in ("mudd_w2", "mudd_w2g", "mudd_gate_w2", "smear_gate.weight", "ve_gate_bank"):
                cls.off.get_parameter(name).normal_(0, 0.05, generator=g)
            cls.off.resid_lambdas[7, 0] = R7A
        shared = cls.off.state_dict()
        for model in (cls.on, cls.six):
            model.load_state_dict(shared | {k: v for k, v in model.state_dict().items() if k.startswith("hc_")})
            model.ngram_cache = cls.off.ngram_cache
        cls.inputs = torch.randint(0, 50257, (cls.T,), generator=g)
        cls.slots = torch.randint(0, cls.off.ngram_cache.size(0), (2 * cls.T,), generator=g)

    # RealForwardTests' own tests run here too, on this class's models (off vs the default on): still green.

    def traced(self, model, train, swap_layer7_x=None):
        """forward() with a log of hyper_streams calls and layer 7's scale() (its x recorded, or replaced)."""
        module = type(model).forward.__globals__
        events, seen = [], {}
        real_scale = module["scale"]

        def scale(r, x):
            if float(r) == R7A:
                events.append("layer7")
                seen["x7"] = x
                if swap_layer7_x is not None:
                    x = swap_layer7_x
            return real_scale(r, x)

        hs_module = module["hyper_streams"]
        wrap = lambda name, fn: (lambda *a, **k: (events.append(name), fn(*a, **k))[1])
        patches = [patch.object(hs_module, name, wrap(name, getattr(hs_module, name)))
                   for name in ("coefficients", "read", "write", "readout")]
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            out = self.forward(model, train, fp64_head_norm=True, patches={"scale": scale})
        return out, events, seen.get("x7")

    def test_six_collapses_after_layer_six(self):
        for train in (True, False):
            with self.subTest(train=train):
                _, events, x7 = self.traced(self.six, train)
                at7 = events.index("layer7")
                self.assertEqual(events.count("layer7"), 1)
                before, after = events[:at7], events[at7 + 1:]
                self.assertEqual(after, [])                                    # no stream op after layer 6
                self.assertEqual(before.count("coefficients"), 12)             # 0a..6m, each once
                self.assertEqual(before.count("read"), 12)
                self.assertEqual(before.count("write"), 12)
                self.assertEqual(before.count("readout"), 3)                   # cache[3], post gate, collapse
                self.assertEqual(before[-1], "readout")                        # the collapse is the last
                self.assertEqual(x7.dim(), 3)                                  # layer 7 sees one stream
                _, events_all, _ = self.traced(self.on, train)
                self.assertNotIn("layer7", events_all)                         # the default: layer 7 on streams
                self.assertEqual(events_all.count("coefficients"), 17)
                self.assertEqual(events_all[-1], "readout")                    # the collapse after layer 10

    def test_after_the_collapse_is_the_record_path(self):
        """Streams identical through 5m (init), live at 6m (random phi, H_post != 1): from the collapsed x on,
        the L=6 model equals the knob-off model run from that same x at layer 7. Everything else the later
        layers read (cache[0], cache[3], the post gate) is the off model's (to rounding) by the init
        equivalence."""
        six, s6m = self.six, ACTIVE_SUBLAYERS[6].index("6m")
        saved = six.hc_phi.data.clone(), six.hc_bias.data.clone()
        g = torch.Generator().manual_seed(21)
        try:
            with torch.no_grad():
                six.hc_phi[s6m].normal_(0, 0.5, generator=g)
                six.hc_bias[s6m, 4:].normal_(0, 1.0, generator=g)
            for train in (True, False):
                with self.subTest(train=train):
                    out, _, z = self.traced(six, train)
                    ref_plain, _, x7_off = self.traced(self.off, train)
                    self.assertGreater((z - x7_off).abs().max().item(), 1e-4)  # the streams changed x
                    self.assertGreater((out - ref_plain).abs().max().item(), 1e-4)
                    ref, _, _ = self.traced(self.off, train, swap_layer7_x=z)
                    torch.testing.assert_close(out, ref, rtol=0, atol=1e-12)
        finally:
            six.hc_phi.data, six.hc_bias.data = saved

    def test_six_reproduces_the_record_at_init(self):
        for train in (True, False):
            with self.subTest(train=train):
                ref = self.forward(self.off, train, fp64_head_norm=True)
                torch.testing.assert_close(self.forward(self.six, train, fp64_head_norm=True), ref, rtol=0, atol=1e-12)

    def test_six_one_backward_from_init(self):
        six, n = self.six, 4
        six.zero_grad(set_to_none=True)
        try:
            self.forward(six, True).sum().backward()
            post = six.hc_bias.grad[:, n:]
            self.assertEqual(tuple(post.shape), (12, n))
            self.assertTrue(bool(six.hc_phi.grad.any()))
            spread = post.amax(-1) - post.amin(-1)
            for s in range(11):  # 0a..6a: a later read tells the streams apart
                self.assertGreater(spread[s].item(), 1e-9 * post.abs().amax().item(), ACTIVE_SUBLAYERS[6][s])
            # 6m is the last write before the mean collapse: all streams alike (inherent, as 10m at L = 10).
            torch.testing.assert_close(post[11], post[11, :1].expand(n), rtol=1e-9, atol=1e-15)
        finally:
            six.zero_grad(set_to_none=True)


if __name__ == "__main__":
    unittest.main()
