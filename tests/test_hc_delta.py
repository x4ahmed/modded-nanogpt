"""CPU tests of the lean two-stream residual (RTX_HC_DELTA, experiment/hc-delta).

portable/hc_delta.py against an explicit n = 2 stream reference (H_pre = ((1 + a) / 2, (1 - a) / 2),
H_post = (1 + d, 1 - d), mean readout) on a toy net with model/gpt.py's residual wiring; gradcheck; the
knobs; GPT.forward itself in fp64 (GPU kernels replaced by plain-torch stand-ins) at init against the knob-off
forward, in the training and the validation path; the read / write order; gradients; the optimizer table; the
smoke gate; fullgraph traces. GPU integration: tests/check_rtx5090.py with RTX_HC_DELTA=1.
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
SPEC_SUBLAYERS = "0a 0m 1a 1m 2a 2m 3a 3m 4m 5a 5m 6m".split()
SUBLAYERS = tuple((int(name[:-1]), "am".index(name[-1])) for name in SPEC_SUBLAYERS)
KNOBS = ("RTX_HC_DELTA", "RTX_HC_DELTA_LAST_LAYER", "RTX_HC_DELTA_A_INIT", "RTX_HC_DELTA_D_INIT")


def sub(name):
    return int(name[:-1]), "am".index(name[-1])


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
# The toy net: model/gpt.py's residual wiring at D = 16, with the same site types in the same order
# (writes with injections, the 4a scale-only row, the post gate and caches read as values, the layer-6
# skip, layer 7, then late sublayers past the merge). mode "off" = the record's single stream, "lean" =
# portable/hc_delta.py, "ref" = two explicit streams X (2, B, T, D).

TOY_D, TOY_T, TOY_K = 16, 6, 5
TOY_NAMES = SPEC_SUBLAYERS + ["8a", "8m"]


def toy_weights(seed=0, dtype=F64):
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape, s=1.0: (s * torch.randn(*shape, generator=g, dtype=F64)).to(dtype)
    lam = lambda: (1.0 + 0.2 * torch.rand(len(TOY_NAMES) + 2, generator=g, dtype=F64)).to(dtype)
    return dict(x0=r(1, TOY_T, TOY_D), bigram=r(1, TOY_T, TOY_K), W=r(len(TOY_NAMES), TOY_D, TOY_D, s=0.4),
                r=lam(), p=lam(), wg=r(TOY_D, 3, s=0.3), wout=r(TOY_D, 7, s=0.5))


def toy_forward(w, mode, last_layer=6, a=None, d=None):
    norm = lambda t: F.rms_norm(t, (t.size(-1),))
    reads, writes = hc_delta.sites(SUBLAYERS, last_layer)
    K, x0, bigram = TOY_K, w["x0"], w["bigram"]
    idx = {name: k for k, name in enumerate(TOY_NAMES)}
    st = dict(x=x0.clone(), D=None, s=None)  # a dict: dynamo traces its mutation
    st["x"][..., :K] = st["x"][..., :K] + bigram * 0.3
    cache = {0: st["x"]}
    if mode == "ref":
        st["x"] = torch.stack([st["x"], st["x"]])

    def value():                                            # the residual as a value: C = mean readout
        return st["x"].mean(0) if mode == "ref" else st["x"]

    def read(name):
        s = sub(name)
        if mode == "ref":
            ak = a[reads[s]] if s in reads else 0.0
            return (1 + ak) / 2 * st["x"][0] + (1 - ak) / 2 * st["x"][1]
        if mode == "lean" and s in reads:
            return hc_delta.read(st["x"], st["D"], st["s"], a[reads[s]])
        return st["x"]

    def write(name, u):
        s, k = sub(name), idx[name]
        r, y = w["r"][k], w["p"][k] * 0.5 * torch.tanh(norm(u) @ w["W"][k])
        if mode == "ref":
            dk = d[writes[s]] if s in writes else 0.0
            st["x"] = torch.stack([r * st["x"][0] + (1 + dk) * y, r * st["x"][1] + (1 - dk) * y])
            return
        st["x"] = r * st["x"] + y
        if mode == "lean" and s in writes:
            st["D"], st["s"] = hc_delta.write(st["D"], st["s"], r, d[writes[s]], y)

    def scale_row(layer, r):
        st["x"] = r * st["x"]
        if mode == "lean" and layer <= last_layer:
            st["s"] = hc_delta.rescale(st["s"], r)

    def inject(gate):                                       # both streams alike
        add = x0 * gate[..., :1]
        add = torch.cat([add[..., :K] + bigram * gate[..., 1:2], add[..., K:]], dim=-1)
        st["x"] = st["x"] + add

    def sublayer(name):
        write(name, read(name))

    gate = torch.sigmoid(x0 @ w["wg"])
    for layer in range(9):
        if mode == "ref" and layer == last_layer + 1:       # the merge: both streams become C
            st["x"] = st["x"].mean(0).expand(2, *st["x"].shape[1:]).clone()
        if layer in (0, 1, 2, 3, 5):
            sublayer(f"{layer}a")
            if layer != 3:
                inject(gate)
        elif layer == 4:
            gate = torch.sigmoid(value() @ w["wg"])         # the post gate reads C
            scale_row(4, w["r"][-2])
            inject(gate)
        elif layer == 6:
            st["x"] = st["x"] + gate[..., 2:3] * cache[3]         # the skip adds to C only
        elif layer == 7:
            scale_row(7, w["r"][-2])
            inject(gate)
            scale_row(7, w["r"][-1])
            cache[7] = value()
            continue
        else:                                               # 8a reads norm(cache[7]), not the residual
            write("8a", cache[7])
        sublayer(f"{layer}m")
        if layer == 3:
            cache[3] = value()
    return norm(value()) @ w["wout"]


def random_gains(n, seed, scale=0.6):
    g = torch.Generator().manual_seed(seed)
    return (scale * torch.randn(n, generator=g, dtype=F64)).unbind(0)


class SiteTests(unittest.TestCase):
    def test_default_sites_match_the_spec(self):
        reads, writes = hc_delta.sites(SUBLAYERS, 6)
        self.assertEqual([hc_delta.sublayer_name(s) for s in reads], SPEC_SUBLAYERS[1:])
        self.assertEqual([hc_delta.sublayer_name(s) for s in writes], SPEC_SUBLAYERS[:-1])
        self.assertEqual(list(reads.values()), list(range(11)))
        self.assertEqual(list(writes.values()), list(range(11)))

    def test_every_last_layer(self):
        gate = load_gate()
        for last in range(7):
            with self.subTest(last_layer=last):
                reads, writes = hc_delta.sites(SUBLAYERS, last)
                live = [s for s in SUBLAYERS if s[0] <= last]
                self.assertEqual(list(reads), live[1:])
                self.assertEqual(list(writes), live[:-1])
                self.assertEqual(len(reads), gate.HC_DELTA_SITES[last])
        for bad in (-1, 7):
            with self.assertRaises(AssertionError):
                hc_delta.sites(SUBLAYERS, bad)

    def test_initial_a_alternates(self):
        a = hc_delta.initial_a(11, 0.75)
        self.assertEqual(a.dtype, torch.float32)
        self.assertEqual(a.tolist(), [0.75, -0.75] * 5 + [0.75])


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


class TwoStreamReferenceTests(unittest.TestCase):
    """The lean form is the n = 2 streams net with H_pre = ((1 + a) / 2, (1 - a) / 2), H_post = (1 + d, 1 - d)."""

    def test_lean_equals_two_streams(self):
        w = toy_weights()
        for last in range(7):
            n = len(hc_delta.sites(SUBLAYERS, last)[0])
            for seed in (0, 1):
                with self.subTest(last_layer=last, seed=seed):
                    a, d = random_gains(n, 10 + seed, 1.0), random_gains(n, 20 + seed)
                    ref = toy_forward(w, "ref", last, a, d)
                    lean = toy_forward(w, "lean", last, a, d)
                    torch.testing.assert_close(lean, ref, rtol=0, atol=1e-12)
                    self.assertGreater((lean - toy_forward(w, "off")).abs().max().item(), 1e-4)

    def test_d_zero_is_the_record(self):
        w = toy_weights(seed=3)
        a = hc_delta.initial_a(11, 0.75).double().unbind(0)
        d = torch.zeros(11, dtype=F64).unbind(0)
        self.assertTrue(torch.equal(toy_forward(w, "lean", 6, a, d), toy_forward(w, "off")))

    def test_gradients_match_the_reference(self):
        w = toy_weights(seed=4)
        a = torch.tensor(random_gains(11, 5, 1.0), requires_grad=True)
        d = torch.tensor(random_gains(11, 6), requires_grad=True)
        grads = {}
        for mode in ("ref", "lean"):
            out = toy_forward(w, mode, 6, a.unbind(0), d.unbind(0))
            grads[mode] = torch.autograd.grad(out.square().sum(), [a, d])
        for got, ref in zip(grads["lean"], grads["ref"]):
            torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-10)  # scale_add's scalar grads sum in fp32
            self.assertTrue(bool((got != 0).all()))


class CompileTests(unittest.TestCase):
    def test_fullgraph_trace_matches_eager(self):
        # The trainer compiles the model with fullgraph=True; aot_eager traces the same forward and backward
        # graphs on the CPU, without Inductor's code generation. bf16 activations, fp32 a and d.
        w = {k: v.to(torch.bfloat16) for k, v in toy_weights(seed=5).items()}
        params = [nn.Parameter(torch.tensor(random_gains(11, 7, 1.0)).float()),
                  nn.Parameter(torch.tensor(random_gains(11, 8)).float())]
        fn = lambda a, d: toy_forward(w, "lean", 6, a.unbind(0), d.unbind(0)).float().square().sum()
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
        eager = fn(*params)
        eager_grads = torch.autograd.grad(eager, params)
        traced = compiled(*params)
        traced_grads = torch.autograd.grad(traced, params)
        self.assertTrue(torch.equal(eager, traced))
        for a, b in zip(eager_grads, traced_grads):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(bool(a.any()))


class KnobTests(unittest.TestCase):
    def test_defaults(self):
        for env in ({}, {"RTX_HC_DELTA": ""}, {"RTX_HC_DELTA": "0"}):
            with self.subTest(env=env):
                config = import_config(**env)
                self.assertEqual((config.HC_DELTA, config.HC_DELTA_LAST_LAYER, config.HC_DELTA_A_INIT,
                                  config.HC_DELTA_D_INIT), (0, 6, 0.75, 0.0))

    def test_values(self):
        config = import_config(RTX_HC_DELTA="1", RTX_HC_DELTA_LAST_LAYER="3", RTX_HC_DELTA_A_INIT="0.5",
                               RTX_HC_DELTA_D_INIT="0.1")
        self.assertEqual((config.HC_DELTA, config.HC_DELTA_LAST_LAYER, config.HC_DELTA_A_INIT,
                          config.HC_DELTA_D_INIT), (1, 3, 0.5, 0.1))
        for last in range(7):
            self.assertEqual(import_config(RTX_HC_DELTA="1", RTX_HC_DELTA_LAST_LAYER=str(last)).HC_DELTA_LAST_LAYER, last)

    def test_rejects(self):
        for env in ({"RTX_HC_DELTA": "2"}, {"RTX_HC_DELTA": "1", "RTX_HC_DELTA_LAST_LAYER": "7"},
                    {"RTX_HC_DELTA": "1", "RTX_HC_DELTA_LAST_LAYER": "-1"},
                    {"RTX_HC_DELTA_LAST_LAYER": "3"}, {"RTX_HC_DELTA": "0", "RTX_HC_DELTA_D_INIT": "0.1"}):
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
        on, env = self.configure(RTX_HC_DELTA="1", RTX_HC_DELTA_LAST_LAYER="5")
        self.assertTrue(on)
        self.assertEqual((env["RTX_HC_DELTA"], env["RTX_HC_DELTA_LAST_LAYER"]), ("1", "5"))
        self.assertNotIn("RTX_STALE_FLAG", env)
        self.assertEqual(env["RTX_MAX_STEPS"], "2")

    def test_off_without_the_knob(self):
        on, env = self.configure()
        self.assertFalse(on)
        self.assertFalse([k for k in env if k.startswith("RTX_HC_DELTA")])

    def test_gate_proof_line_is_the_models(self):
        check = load_gate()
        cases = ({}, {"RTX_HC_DELTA_LAST_LAYER": "3"}, {"RTX_HC_DELTA_A_INIT": "0.5", "RTX_HC_DELTA_D_INIT": "0.01"})
        for env in cases:
            with self.subTest(env=env):
                config = import_config(RTX_HC_DELTA="1", **env)
                reads, writes = hc_delta.sites(SUBLAYERS, config.HC_DELTA_LAST_LAYER)
                model_line = hc_delta.proof_line(config.HC_DELTA_LAST_LAYER, len(reads), len(writes),
                                                 len(reads) + len(writes), config.HC_DELTA_A_INIT, config.HC_DELTA_D_INIT)
                self.assertEqual(check.hc_delta_proof_line(env), model_line)
        self.assertEqual(check.hc_delta_proof_line({}),
                         "RTX_HC_DELTA=1 last_layer=6 reads=11 writes=11 params=22 init=a+-0.75,d0 static")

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

    def test_sublayer_table(self):
        self.assertEqual([hc_delta.sublayer_name(s) for s in self.gpt.HC_DELTA_SUBLAYERS], SPEC_SUBLAYERS)

    def test_off_builds_nothing(self):
        self.assertFalse(self.off.hc_delta)
        self.assertFalse([n for n, _ in self.off.named_parameters() if "hc_" in n])
        self.assertFalse([n for n in self.off.state_dict() if "hc_" in n])
        self.assertFalse([n for n in vars(self.off) if n.startswith("hc_delta_")])

    def test_on_adds_only_two_fp32_parameters(self):
        off = [(n, tuple(p.shape), p.dtype) for n, p in self.off.named_parameters()]
        on = [(n, tuple(p.shape), p.dtype) for n, p in self.on.named_parameters()]
        self.assertEqual([e for e in on if not e[0].startswith("hc_delta_")], off)
        self.assertEqual([e for e in on if e[0].startswith("hc_delta_")],
                         [("hc_delta_a", (11,), torch.float32), ("hc_delta_d", (11,), torch.float32)])
        self.assertEqual([p.label for n, p in self.on.named_parameters() if n.startswith("hc_delta_")],
                         ["hc_delta_a", "hc_delta_d"])

    def test_init_proof_and_report_lines(self):
        m = self.on
        self.assertEqual(m.hc_delta_a.tolist(), [0.75, -0.75] * 5 + [0.75])
        self.assertFalse(bool(m.hc_delta_d.any()))
        self.assertEqual(m.hc_delta_proof_line(),
                         "RTX_HC_DELTA=1 last_layer=6 reads=11 writes=11 params=22 init=a+-0.75,d0 static")
        self.assertEqual(load_gate().hc_delta_proof_line({}), m.hc_delta_proof_line())
        lines = m.hc_delta_report_lines()
        self.assertEqual(len(lines), 12)
        self.assertEqual(lines[0], "HC_DELTA sublayer=0a a=- d=+0.0000")
        self.assertEqual(lines[1], "HC_DELTA sublayer=0m a=+0.7500 d=+0.0000")
        self.assertEqual(lines[-1], "HC_DELTA sublayer=6m a=+0.7500 d=-")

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
        self.assertGreater(len(uses), 25)
        self.assertEqual([ast.unparse(n) for n in uses if not guarded(n)], [])


class RealForwardTests(unittest.TestCase):
    """GPT.forward itself in fp64 on the CPU, with each GPU kernel replaced by a plain-torch stand-in of the
    same interface (attention, MLP with the folded post-lambda, n-gram and value-embedding lookups, loss).
    The residual wiring under test is the model's own code, in both the training and the validation path.
    A small vocabulary keeps the fp64 models small; nothing in the residual path depends on it."""
    T, VOCAB = 128, 1000

    @classmethod
    def setUpClass(cls):
        _, cls.off = build_gpt(cls.VOCAB)
        _, cls.on = build_gpt(cls.VOCAB, RTX_HC_DELTA="1")
        for model in (cls.off, cls.on):
            g = torch.Generator().manual_seed(7)  # the same draws for both models
            for p in model.parameters():
                p.data = p.data.double()
            model.ngram_sign_pool = model.ngram_sign_pool.double()
            model.ngram_cache = torch.randn(model.ngram_cache.shape, generator=g, dtype=F64)
            # The record's zero inits (c_proj, MUDD and gate output weights) would hide wiring mistakes, and
            # non-unit lambdas tell r and the post-lambda apart.
            with torch.no_grad():
                model.mlp_bank[:, 1].normal_(0, 0.02, generator=g)
                for name in ("mudd_w2", "mudd_w2g", "mudd_gate_w2", "smear_gate.weight", "ve_gate_bank", "lm_head.weight"):
                    model.get_parameter(name).normal_(0, 0.05, generator=g)
                model.resid_lambdas.add_(0.2 * torch.rand(model.resid_lambdas.shape, generator=g, dtype=F64))
                model.post_lambdas.add_(0.4 * torch.rand(model.post_lambdas.shape, generator=g, dtype=F64) - 0.2)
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

    def test_init_reproduces_the_record_forward(self):
        for train in (True, False):
            with self.subTest(train=train), torch.no_grad():
                ref = self.forward(self.off, train)
                out = self.forward(self.on, train)
                torch.testing.assert_close(out, ref, rtol=0, atol=1e-12)
                self.assertTrue(torch.equal(out, ref))  # D = 0 exactly: x + 0 * D == x
                self.assertGreater(ref.std().item(), 1e-3)

    def test_deviation_stream_is_live(self):
        for train in (True, False):
            with self.subTest(train=train), self.gains(d=torch.full((11,), 0.3, dtype=F64)), torch.no_grad():
                diff = (self.forward(self.on, train) - self.forward(self.off, train)).abs().max().item()
                self.assertGreater(diff, 1e-4)

    def test_reads_and_writes_in_spec_order(self):
        """Distinct gains name each site: write k, then read k, from 0a to 6m, with the 4a rescale before 4m's
        read; validation runs the same sites."""
        a, d = torch.arange(1, 12, dtype=F64) / 16, -torch.arange(1, 12, dtype=F64) / 16
        index = lambda g: int(round(abs(g.item()) * 16)) - 1
        expected = [e for k in range(11) for e in ((("W", k), ("S",), ("R", k)) if k == 7 else (("W", k), ("R", k)))]
        module = type(self.on).forward.__globals__
        real = module["hc_delta"]
        for train in (True, False):
            events = []
            fake = SimpleNamespace(
                read=lambda x, D, s, g: (events.append(("R", index(g))), real.read(x, D, s, g))[1],
                write=lambda D, s, r, g, y: (events.append(("W", index(g))), real.write(D, s, r, g, y))[1],
                rescale=lambda s, r: (events.append(("S",)), real.rescale(s, r))[1])
            with self.subTest(train=train), self.gains(a, d), torch.no_grad(), patch.dict(module, hc_delta=fake):
                self.forward(self.on, train)
                if train:
                    self.assertEqual(events, expected)
                else:  # validation passes d * post_lambda to the MLP writes: only the kinds and the reads checked
                    self.assertEqual([e[0] for e in events], [e[0] for e in expected])
                    self.assertEqual([e for e in events if e[0] == "R"], [e for e in expected if e[0] == "R"])

    def test_one_backward_from_init(self):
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

    def test_read_gains_learn_once_d_moves(self):
        on = self.on
        on.zero_grad(set_to_none=True)
        try:
            with self.gains(d=torch.linspace(-0.3, 0.3, 11, dtype=F64)):
                self.forward(on, True).sum().backward()
            self.assertTrue(bool((on.hc_delta_a.grad != 0).all()), on.hc_delta_a.grad)
            self.assertTrue(bool((on.hc_delta_d.grad != 0).all()), on.hc_delta_d.grad)
        finally:
            on.zero_grad(set_to_none=True)

    def test_fullgraph_trace_of_the_model_forward(self):
        # model/gpt.py's own forward with the knob on, traced with fullgraph=True (aot_eager: the trainer's
        # dynamo trace and AOT graphs, without Inductor), forward and backward equal to eager.
        on = self.on
        with self.gains(d=torch.linspace(-0.3, 0.3, 11, dtype=F64)):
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
        for env in ({}, {"RTX_HC_DELTA": "1"}):
            with self.subTest(env=env):
                _, model = build_gpt(1000, **env)
                labels = {p.label for p in model.parameters()}
                m = self.manager(model.hc_delta)
                self.assertEqual(set(m.scatter_order), labels)
                self.assertEqual(set(m.work_order), labels)
                self.assertTrue(labels <= set(m.param_table))


if __name__ == "__main__":
    unittest.main()
