"""CPU tests of the per-token mid-layer reads (RTX_MUDD_MID, experiment/mudd-mid).

GPT.forward itself in fp64 (GPU kernels replaced by plain-torch stand-ins, the harness of experiment/hc-delta's
tests): knob off against the frozen baseline's model/gpt.py (git show 5be1ba0), bit for bit, forward and
gradients; knob on at init against knob off; with nonzero read rows every sublayer input against an fp64
reference loop norm(x + sum c * src), c recomputed from the gate, in the training and the validation path; the
diagnostics; gradcheck of the read; a fullgraph aot_eager trace; the site parser and lane order; the knobs; the
smoke gate; the optimizer table; the record's Adam step leaves the unused rows at 0 with the knob off.
GPU integration: tests/check_rtx5090.py with RTX_MUDD_MID=1.
"""
import ast
import contextlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch import nn
import torch.nn.functional as F

from track_1_short.portable import mudd_mid

# torch caches whether triton is installed on the first ask; asked under the kernel stubs it would cache True
# (the stub's triton_key is a mock) and break later Dynamo traces. Ask now, with the real (absent) triton.
import torch.utils._triton  # noqa: E402
torch.utils._triton.has_triton_package()

ROOT = Path(__file__).resolve().parents[1]
BASELINE_COMMIT = "5be1ba0ca09293a007997cdce51c036bca3e89ae"
F64 = torch.float64
KNOBS = ("RTX_MUDD_MID", "RTX_MUDD_MID_SITES")
POST_LANES = 13  # the record's post gate: attn[10] 6 + x0[4,5,7] 3 + bigram[4,5,9] 3 + skip 1
SPEC_PROOF = "RTX_MUDD_MID=1 sites=4m:0,5a:0+3,5m:0+3,6m:0,8m:0+3,9m:0+3 lanes=10 gate=post rows=13..22 init=0"
# The default sites as the spec lists them: (site, sources, first lane).
SPEC_LANES = (((4, 1), (0,), 13), ((5, 0), (0, 3), 14), ((5, 1), (0, 3), 16), ((6, 1), (0,), 18),
              ((8, 1), (0, 3), 19), ((9, 1), (0, 3), 21))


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
    """Fresh imports of track_1_short under PORTABLE=1 and exactly the RTX_MUDD_MID* knobs in env, with GPU
    kernels stubbed; every module and environment entry is restored on exit."""
    finder = _KernelStubs()
    ours = lambda n: n.split(".")[0] in ("track_1_short", "triton")
    # Only track_1_short and triton are restored: torch modules first imported inside (Dynamo, Inductor) register
    # global state on import and must stay imported.
    saved = {n: m for n, m in sys.modules.items() if ours(n)}
    with patch.dict(os.environ, PORTABLE="1", **env):
        for key in KNOBS:
            if key not in env:
                os.environ.pop(key, None)
        for name in saved:
            del sys.modules[name]
        sys.meta_path.insert(0, finder)
        try:
            yield
        finally:
            sys.meta_path.remove(finder)
            for name in [n for n in sys.modules if ours(n)]:
                del sys.modules[name]
            sys.modules.update(saved)


def import_config(**env):
    with stubbed_track_modules(**env):
        return importlib.import_module("track_1_short.portable.config")


class _Fp8CacheStub(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


def _construct(gpt, vocab_size):
    with patch.object(gpt, "PackedQKVFP8Cache", _Fp8CacheStub), \
            patch.object(gpt, "lm_head_inverse_scale", lambda w_s, device: torch.ones(1)), \
            patch.object(gpt, "quantize_weights_dual_ntiles", lambda h, d: 1):
        torch.manual_seed(0)
        model = gpt.GPT(vocab_size=vocab_size, num_layers=11, num_heads=6, head_dim=128, model_dim=768,
                        max_seq_len=256, ngram_dim=importlib.import_module("track_1_short.ngram_table").NGRAM_DIM,
                        world_size=1, device=torch.device("cpu"))
    model.cast_matrix_weights_bf16()
    return model


def build_gpt(vocab_size=50257, **env):
    """This branch's GPT, built on the CPU with the given knobs (kernel helpers stubbed), cast as main() does."""
    with stubbed_track_modules(**env):
        gpt = importlib.import_module("track_1_short.model.gpt")
        return gpt, _construct(gpt, vocab_size)


def build_baseline_gpt(vocab_size):
    """The frozen baseline's model/gpt.py (git show 5be1ba0), on this tree's unchanged sibling modules."""
    source = subprocess.check_output(["git", "show", f"{BASELINE_COMMIT}:track_1_short/model/gpt.py"], cwd=ROOT)
    with stubbed_track_modules():
        importlib.import_module("track_1_short.model.gpt")
        spec = importlib.util.spec_from_loader("track_1_short.model.gpt_baseline", loader=None)
        gpt = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = gpt
        exec(compile(source, f"{BASELINE_COMMIT[:7]}:track_1_short/model/gpt.py", "exec"), gpt.__dict__)
        return _construct(gpt, vocab_size)


def load_gate():
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        return importlib.import_module("check_rtx5090")
    finally:
        sys.path.remove(str(ROOT / "tests"))


def gate_reference(model, g_in, num_coef):
    """The post gate recomputed from its weights in fp64: (gelu(x W1^T) W2^T + b2) * scale."""
    h = F.gelu(g_in @ model.mudd_gate_w1[1].T)
    return (h @ model.mudd_gate_w2[1, :num_coef].T + model.mudd_gate_b2[1, :num_coef]) * model._mudd_gate_scale


# ---------------------------------------------------------------------------------------------------

class ParserTests(unittest.TestCase):
    def test_default_sites_and_lane_order(self):
        sites = mudd_mid.parse_sites(mudd_mid.DEFAULT_SITES)
        self.assertEqual(sites, tuple((s, src) for s, src, _ in SPEC_LANES))
        self.assertEqual(mudd_mid.num_lanes(sites), 10)
        self.assertEqual(mudd_mid.format_sites(sites), mudd_mid.DEFAULT_SITES)
        self.assertEqual(mudd_mid.proof_line(sites, POST_LANES), SPEC_PROOF)

    def test_legal(self):
        cases = {"8m:7": (((8, 1), (7,)),), "9m:0+3+7": (((9, 1), (0, 3, 7)),), "5a:3": (((5, 0), (3,)),),
                 "4m:3+0,6m:0": (((4, 1), (3, 0)), ((6, 1), (0,))),  # sources keep their listed order
                 "9m:3,4m:0": (((9, 1), (3,)), ((4, 1), (0,))),       # sites keep their listed order
                 "4m:0+3,5a:0+3,5m:0+3,6m:0+3,8m:0+3": tuple(((l, k), (0, 3)) for l, k in
                                                            ((4, 1), (5, 0), (5, 1), (6, 1), (8, 1)))}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(mudd_mid.parse_sites(text), expected)

    def test_illegal(self):
        for text in ("", "4a:0", "8a:0", "10a:0", "10m:0", "7m:0", "3m:0", "0m:0", "04m:0", "5m:7", "6m:3+7",
                     "4m:0,4m:3", "5m:0+0", "5m:1", "5m:", "5m", "5m:0,", " 5m:0", "5m:0 ", "5x:0", "5m;0",
                     "4m:0+3,5a:0+3,5m:0+3,6m:0+3,8m:0+3+7", "5m:+0", "5m:0++3"):
            with self.subTest(text=text), self.assertRaises(AssertionError):
                mudd_mid.parse_sites(text)

    def test_gradcheck_of_the_read(self):
        g = torch.Generator().manual_seed(1)
        r = lambda *shape: torch.randn(*shape, generator=g, dtype=F64, requires_grad=True)
        x, s0, s3, c0, c3 = r(1, 5, 8), r(1, 5, 8), r(1, 5, 8), r(1, 5, 1), r(1, 5, 1)
        read = lambda x, s0, s3, c0, c3: F.rms_norm(mudd_mid.read(x, [(c0, s0), (c3, s3)]), (8,))
        self.assertTrue(torch.autograd.gradcheck(read, (x, s0, s3, c0, c3)))
        before = x.detach().clone()
        out = mudd_mid.read(x, [(c0, s0), (c3, s3)])
        self.assertTrue(torch.equal(x, before))  # the stream is not modified
        torch.testing.assert_close(out, x + c0 * s0 + c3 * s3, rtol=0, atol=0)


class KnobTests(unittest.TestCase):
    def test_defaults(self):
        for env in ({}, {"RTX_MUDD_MID": ""}, {"RTX_MUDD_MID": "0"}, {"RTX_MUDD_MID": "0", "RTX_MUDD_MID_SITES": ""}):
            with self.subTest(env=env):
                config = import_config(**env)
                self.assertEqual((config.MUDD_MID, config.MUDD_MID_SITES), (0, mudd_mid.DEFAULT_SITES))

    def test_values(self):
        self.assertEqual(import_config(RTX_MUDD_MID="1").MUDD_MID, 1)
        config = import_config(RTX_MUDD_MID="1", RTX_MUDD_MID_SITES="8m:7")
        self.assertEqual((config.MUDD_MID, config.MUDD_MID_SITES), (1, "8m:7"))

    def test_rejects(self):
        for env in ({"RTX_MUDD_MID": "2"}, {"RTX_MUDD_MID_SITES": "4m:0"}, {"RTX_MUDD_MID": "0", "RTX_MUDD_MID_SITES": "4m:0"},
                    {"RTX_MUDD_MID": "1", "RTX_MUDD_MID_SITES": "8a:0"}, {"RTX_MUDD_MID": "1", "RTX_MUDD_MID_SITES": "5m:7"}):
            with self.subTest(env=env), self.assertRaises(AssertionError):
                import_config(**env)


class GateTests(unittest.TestCase):
    """tests/check_rtx5090.py wipes RTX_* (tools/run_pair.py runs it with the candidate's knobs): the knobs
    must survive, or the gate silently checks the record's model."""

    def configure(self, **env):
        check = load_gate()
        with patch.dict(os.environ, RTX_STALE_FLAG="1", RTX_MUDD_MID_STALE="1", **env):
            for key in KNOBS:
                if key not in env:
                    os.environ.pop(key, None)
            on = check.configure(SimpleNamespace(seed=999, val_seq_len=65536))
            return on, dict(os.environ)

    def test_knobs_survive_the_wipe(self):
        on, env = self.configure(RTX_MUDD_MID="1", RTX_MUDD_MID_SITES="8m:0+7")
        self.assertTrue(on)
        self.assertEqual((env["RTX_MUDD_MID"], env["RTX_MUDD_MID_SITES"]), ("1", "8m:0+7"))
        self.assertNotIn("RTX_STALE_FLAG", env)
        self.assertNotIn("RTX_MUDD_MID_STALE", env)
        self.assertEqual(env["RTX_MAX_STEPS"], "2")

    def test_off_without_the_knob(self):
        on, env = self.configure()
        self.assertFalse(on)
        self.assertFalse([k for k in env if k.startswith("RTX_MUDD_MID")])

    def test_gate_proof_line_is_the_models(self):
        check = load_gate()
        for sites in (None, "8m:7", "9m:0+3+7,5a:3"):
            with self.subTest(sites=sites):
                env = {"RTX_MUDD_MID": "1"} | ({"RTX_MUDD_MID_SITES": sites} if sites else {})
                _, model = build_gpt(1000, **env)
                self.assertEqual(check.MUDD_MID_FIRST_ROW, model._mudd_gate_post_num_coef)
                parsed = mudd_mid.parse_sites(sites or mudd_mid.DEFAULT_SITES)
                self.assertEqual(mudd_mid.proof_line(parsed, check.MUDD_MID_FIRST_ROW), model.mudd_mid_proof_line())
        self.assertEqual(build_gpt(1000, RTX_MUDD_MID="1")[1].mudd_mid_proof_line(), SPEC_PROOF)

    def test_gate_uses_the_trainers_allocator(self):
        # dc97aff: the gate initializes CUDA before importing the trainer, so the trainer's own
        # PYTORCH_ALLOC_CONF came too late and the smoke measured ~4 GiB of slack the training run does not have.
        source = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        trainer_conf = re.search(r'os\.environ\["PYTORCH_ALLOC_CONF"\] = "([^"]+)"', source).group(1)
        with patch.dict(os.environ, PYTORCH_ALLOC_CONF="stale"):
            _, env = self.configure(RTX_MUDD_MID="1")
        self.assertEqual(env["PYTORCH_ALLOC_CONF"], trainer_conf)

    def test_configure_runs_before_torch_is_imported(self):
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

    def test_gate_parses_the_report_lines(self):
        # The gate's MUDD_MID line parser takes exactly the four numbers of mudd_mid.report_line.
        line = mudd_mid.report_line((5, 0), 3, tuple(torch.tensor(v) for v in (-0.00123, 0.0456, 0.25, 0.071)))
        self.assertEqual(line, "MUDD_MID site=5a src=cache3 c_mean=-0.00123 c_sd=0.0456 c_absmax=0.25 mix_ratio=0.071")
        source = (ROOT / "tests" / "check_rtx5090.py").read_text(encoding="utf-8")
        pattern = re.search(r're\.findall\(r"(\(\?:c_mean[^"]+)", message\)', source).group(1)
        self.assertEqual([float(v) for v in re.findall(pattern, line)], [-0.00123, 0.0456, 0.25, 0.071])


class TrainerWiringTests(unittest.TestCase):
    def test_proof_line_and_report_order(self):
        """The proof line right after the model is built; the report after the parsed result line, off the clock."""
        source = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        at = lambda text: source.index(text)
        self.assertLess(at("model.cast_matrix_weights_bf16()"), at("print0(model.mudd_mid_proof_line()"))
        self.assertLess(at("print0(model.mudd_mid_proof_line()"), at("torch.compile(model"))
        self.assertLess(at('print0(f"final_val_loss='), at("uncompiled.mudd_mid_report_lines("))
        self.assertLess(at("uncompiled.mudd_mid_report_lines("), at("dist.destroy_process_group()\n\n\nif __name__"))

    def test_fused_flex_attention_swaps_and_restores(self):
        # torch.compile is stood in for: a first import of Inductor inside the stubbed sys.modules would not
        # survive its restore.
        compiled = []
        fake_compile = lambda fn, **kw: compiled.append((fn, kw)) or (lambda *a, **k: ("compiled", fn))
        with stubbed_track_modules(), patch.object(torch, "compile", fake_compile):
            attention = importlib.import_module("track_1_short.model.attention")
            eager = attention.flex_attention
            with mudd_mid.fused_flex_attention():
                self.assertEqual(attention.flex_attention(), ("compiled", eager))
            self.assertIs(attention.flex_attention, eager)
            self.assertEqual(compiled, [(eager, {"dynamic": False})])


class ModelWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpt, cls.off = build_gpt(1000)
        _, cls.on = build_gpt(1000, RTX_MUDD_MID="1")

    def test_gate_layout_is_the_specs(self):
        for m in (self.off, self.on):
            self.assertEqual((m._mudd_gate_pre_num_coef, m._mudd_gate_post_num_coef), (23, POST_LANES))
            self.assertEqual(tuple(m.mudd_gate_w2.shape), (2, 23, 64))
            self.assertEqual(tuple(m.mudd_gate_b2.shape), (2, 23))
            self.assertFalse(bool(m.mudd_gate_w2[1, POST_LANES:].any()))
            self.assertFalse(bool(m.mudd_gate_b2[1, POST_LANES:].any()))

    def test_off_builds_nothing(self):
        self.assertFalse(self.off.mudd_mid)
        self.assertFalse([n for n in vars(self.off) if "mudd_mid" in n and n != "mudd_mid"])

    def test_on_adds_no_parameter(self):
        params = lambda m: [(n, tuple(p.shape), p.dtype, p.label) for n, p in m.named_parameters()]
        self.assertEqual(params(self.on), params(self.off))
        self.assertEqual(list(self.on.state_dict()), list(self.off.state_dict()))

    def test_lanes(self):
        self.assertEqual(self.on.mudd_mid_lanes, 10)
        self.assertEqual(self.on.mudd_mid_at, {site: (lane, src) for site, src, lane in SPEC_LANES})
        self.assertEqual(self.on.mudd_mid_proof_line(), SPEC_PROOF)

    def test_every_forward_change_sits_behind_the_knob(self):
        """In GPT.forward every mudd_mid name sits under `if self.mudd_mid`, so the knob-off forward runs the
        record's ops only."""
        tree = ast.parse((ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8"))
        forward = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "forward")
        parents = {child: node for node in ast.walk(forward) for child in ast.iter_child_nodes(node)}

        def tests_knob(test):
            return any(isinstance(n, ast.Attribute) and n.attr == "mudd_mid" and isinstance(n.value, ast.Name)
                       and n.value.id == "self" for n in ast.walk(test))

        def guarded(node):
            child, parent = node, parents.get(node)
            while parent is not None:
                if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.And) and child in parent.values[1:] \
                        and tests_knob(parent.values[0]):
                    return True
                if isinstance(parent, ast.If) and child in parent.body and (
                        (isinstance(parent.test, ast.Attribute) and tests_knob(parent.test)) or (
                        isinstance(parent.test, ast.BoolOp) and isinstance(parent.test.op, ast.And)
                        and any(tests_knob(v) for v in parent.test.values))):
                    return True
                child, parent = parent, parents.get(parent)
            return False

        uses = [n for n in ast.walk(forward)
                if (isinstance(n, ast.Name) and n.id == "mudd_mid")
                or (isinstance(n, ast.Attribute) and "mudd_mid" in n.attr and n.attr != "mudd_mid")]
        self.assertGreaterEqual(len(uses), 5)
        self.assertEqual([ast.unparse(n) for n in uses if not guarded(n)], [])


# ---------------------------------------------------------------------------------------------------
# GPT.forward itself in fp64 on the CPU, with each GPU kernel replaced by a plain-torch stand-in of the same
# interface (experiment/hc-delta's harness). The residual wiring under test is the model's own code, in both
# the training and the validation path. A small vocabulary keeps the fp64 models small.

T, VOCAB = 128, 1000


def prepare(model, read_rows=False):
    """fp64; the record's zero inits (c_proj, MUDD and gate output weights) replaced, but the post gate's rows
    13.. kept at 0 (they are 0 in the record) unless read_rows; distinct resid / post lambdas, exact in bf16
    (resid 1 + n/64, post 0.5 + n/128 for sublayer n = 2 * layer + kind + 1), so each scale call names its
    sublayer. The same draws for every model."""
    g = torch.Generator().manual_seed(7)
    for p in model.parameters():
        p.data = p.data.double()
    model.ngram_sign_pool = model.ngram_sign_pool.double()
    model.ngram_cache = torch.randn(model.ngram_cache.shape, generator=g, dtype=F64)
    with torch.no_grad():
        model.mlp_bank[:, 1].normal_(0, 0.02, generator=g)
        for name in ("mudd_w2", "mudd_w2g", "mudd_gate_w2", "smear_gate.weight", "ve_gate_bank", "lm_head.weight"):
            model.get_parameter(name).normal_(0, 0.05, generator=g)
        rows_w2 = 0.3 * torch.randn(23 - POST_LANES, 64, generator=g, dtype=F64)
        rows_b2 = 2.0 * torch.randn(23 - POST_LANES, generator=g, dtype=F64)
        model.mudd_gate_w2[1, POST_LANES:] = rows_w2 if read_rows else 0
        model.mudd_gate_b2[1, POST_LANES:] = rows_b2 if read_rows else 0
        n = torch.arange(1, 23, dtype=F64).view(11, 2)
        model.resid_lambdas.copy_(1 + n / 64)
        model.post_lambdas.copy_(0.5 + n / 128)
    return g


class _Harness:
    ENV = {"RTX_MUDD_MID": "1"}
    SITES = mudd_mid.DEFAULT_SITES

    @classmethod
    def setUpClass(cls):
        _, cls.off = build_gpt(VOCAB)
        _, cls.on = build_gpt(VOCAB, **cls.ENV)
        cls.base = build_baseline_gpt(VOCAB)
        for model in (cls.base, cls.off, cls.on):
            g = prepare(model)
        cls.inputs = torch.randint(0, VOCAB, (T,), generator=g)
        cls.slots = torch.randint(0, cls.off.ngram_cache.size(0), (2 * T,), generator=g)
        _, donor = build_gpt(VOCAB, **cls.ENV)
        prepare(donor, read_rows=True)
        cls.rows = donor.mudd_gate_w2.data[1, POST_LANES:].clone(), donor.mudd_gate_b2.data[1, POST_LANES:].clone()

    @contextlib.contextmanager
    def stand_ins(self, model, record=None):
        """record (a list) collects ("attn", layer, input), ("mlp", slot, input), ("scale", r, x, out) and
        ("gate", id, x) events."""
        cls, module = type(model), type(model).forward.__globals__
        attn_cls = type(model.attn["0"])
        attn_layer = {id(m): int(k) for k, m in model.attn.items()}
        slot_of = {model.mlp_bank[s, 0].data_ptr(): s for s in range(model.mlp_bank.size(0))}
        log = record.append if record is not None else None

        def attention(self, x, args, qk_w, v_w, o_w, qkv_fp8=None):
            if log:
                log(("attn", attn_layer[id(self)], x))
            y = F.linear(torch.tanh(F.linear(x, v_w)), o_w)
            y = y * args.o_gain if args.o_gain is not None else y
            return y + 0.1 * args.aux_v.mean(-1, keepdim=True) if args.aux_v is not None else y

        def mlp(self, x, c_fc, c_proj, fp8_args):
            if log:
                log(("mlp", slot_of[c_fc.data_ptr()], x))
            y = torch.relu(F.linear(x, c_fc)).square() @ c_proj
            return y * fp8_args[-1] if fp8_args else y  # fp8: the post-lambda folded in (fold_p rides last)

        def loss(self, x, input_seq, target_seq, mtp, prefix, sampled):
            return (x.view(-1, x.size(-1)) @ self.lm_head.weight[:, :97]).logsumexp(-1)

        real_scale, real_scale_add, real_gate = module["scale"], module["scale_add"], cls.forward_mudd_gate

        def scale(r, x):
            out = real_scale(r, x)
            log(("scale", r.item(), x, out))
            return out

        def scale_add(r, x, p, y):
            out = real_scale_add(r, x, p, y)
            log(("scale", r.item(), x, out))
            return out

        def gate(self, x, id, num_coef):
            log(("gate", id, x))
            return real_gate(self, x, id, num_coef)

        kernels = dict(
            ngram_embedding=lambda cache, slots, pool, ids, sink: cache[slots[:T]] + cache[slots[T:]],
            value_embed_lookup=lambda table, ids, k, grad: table.view(k, -1, table.size(-1))[:, ids].unbind(0),
            quantize_dual_layout_fused=lambda x, s, fmt: (x, x),
        )
        if log:  # the recorders read r.item(): eager only
            kernels.update(scale=scale, scale_add=scale_add)
        with patch.dict(module, kernels), patch.object(attn_cls, "forward", attention), \
                patch.object(cls, "_attn_fp8_weights", lambda self: {i: (None,) * 3 for i in module["ATTN_LAYERS"]}), \
                patch.object(cls, "_mlp_fp8_args", lambda self, slot, up, x_f8, fold_p: () if fold_p is None else (fold_p,)), \
                patch.object(cls, "_mlp", mlp), patch.object(cls, "_loss", loss), \
                patch.object(cls, "forward_mudd_gate", gate if log else real_gate):
            yield module

    def forward(self, model, train, fn=None, record=None):
        with self.stand_ins(model, record) as module:
            cfg = module["ForwardScheduleConfig"](mtp_weights=None, prefix_weight=None, ws_short=1, ws_long=1,
                                                  train_max_seq_len=T)
            model.train(train)
            run = fn(model) if fn else model
            return run(self.inputs, self.inputs, None, self.slots, cfg, window_masks=(None, None, None))

    @contextlib.contextmanager
    def nonzero_rows(self):
        m = self.on
        saved = m.mudd_gate_w2.data.clone(), m.mudd_gate_b2.data.clone()
        try:
            with torch.no_grad():
                m.mudd_gate_w2[1, POST_LANES:] = self.rows[0]
                m.mudd_gate_b2[1, POST_LANES:] = self.rows[1]
            yield
        finally:
            m.mudd_gate_w2.data, m.mudd_gate_b2.data = saved

    @staticmethod
    def backward(model, out):
        model.zero_grad(set_to_none=True)
        out.square().sum().backward()
        grads = {n: None if p.grad is None else p.grad.clone() for n, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        return grads

    def sublayer_of(self, r):
        """A scale call's lambda -> ("resid" | "post", layer, kind) (prepare's distinct values)."""
        n = round((r - 1) * 64) if r >= 1 else round((r - 0.5) * 128)
        return ("resid" if r >= 1 else "post", (n - 1) // 2, (n - 1) % 2)

    def check_site_inputs(self, train):
        """Every sublayer input the stand-ins receive against an fp64 reference: norm(x + sum c * src) at the
        sites, norm(x) elsewhere; x = the stream the sublayer's write scales (the scale call's x), cache[0] = 0a's
        stream, cache[3] = the post gate's input, cache[7] = the 7m row's output, c recomputed from the gate."""
        events = []
        with torch.no_grad(), self.nonzero_rows():
            self.forward(self.on, train, record=events)
            stream = {self.sublayer_of(e[1])[1:]: e[2] for e in events if e[0] == "scale" and e[1] >= 1}
            out = {self.sublayer_of(e[1])[1:]: e[3] for e in events if e[0] == "scale" and e[1] >= 1}
            g_in = [e[2] for e in events if e[0] == "gate" and e[1] == 1]
            self.assertEqual(len(g_in), 1)
            src = {0: stream[0, 0], 3: g_in[0], 7: out[7, 1]}
            sites = mudd_mid.parse_sites(self.SITES)
            c = gate_reference(self.on, g_in[0], POST_LANES + mudd_mid.num_lanes(sites))
            norm = lambda t: F.rms_norm(t, (t.size(-1),))
            expected, lane, lanes = {}, POST_LANES, []
            for site, sources in sites:
                u = stream[site]
                for s in sources:
                    term = c[..., lane:lane + 1] * src[s]
                    lanes.append((site, s, c[..., lane:lane + 1], term, stream[site]))
                    u = u + term
                    lane += 1
                expected[site] = norm(u)
            got = {}
            for e in events:
                if e[0] == "attn" and e[1] < 7:
                    got[e[1], 0] = e[2]
                elif e[0] == "mlp" and e[1] != 11:
                    got[e[1], 1] = e[2]
                elif e[0] == "mlp":
                    got["parallel"] = e[2]
            self.assertEqual(set(got), {(l, 0) for l in (0, 1, 2, 3, 5)} | {(l, 1) for l in (0, 1, 2, 3, 4, 5, 6, 8, 9, 10)}
                             | {"parallel"})
            for key, received in got.items():
                site = (8, 1) if key == "parallel" else key
                with self.subTest(train=train, sublayer=key):
                    if site in expected:
                        torch.testing.assert_close(received, expected[site], rtol=1e-12, atol=1e-12)
                        self.assertGreater((received - norm(stream[site])).abs().max().item(), 1e-3)
                    elif site in stream:  # 1a / 2a: rms_norm_with_head computes in fp32
                        torch.testing.assert_close(received, norm(stream[site]), rtol=1e-6, atol=1e-6)
            return lanes

    def check_report_lines(self):
        lanes = self.check_site_inputs(False)
        with self.nonzero_rows():
            lines = self.on.mudd_mid_report_lines(lambda: self.forward(self.on, False))
        self.assertEqual(len(lines), len(lanes))
        rms = lambda t: t.square().mean().sqrt().item()
        for line, (site, s, c, term, x) in zip(lines, lanes):
            with self.subTest(line=line):
                self.assertTrue(line.startswith(f"MUDD_MID site={mudd_mid.site_name(site)} src=cache{s} c_mean="))
                got = [float(v) for v in re.findall(r"(?:c_mean|c_sd|c_absmax|mix_ratio)=(\S+)", line)]
                ref = [c.mean().item(), c.std(correction=0).item(), c.abs().max().item(), rms(term) / rms(x)]
                for a, b in zip(got, ref):
                    self.assertAlmostEqual(a, b, delta=1e-3 * abs(b) + 1e-12)
                self.assertGreater(ref[3], 0.01)
        self.assertIsNone(self.on._mudd_mid_probe)


class RealForwardTests(_Harness, unittest.TestCase):
    """The default 10 lanes."""

    def test_knob_off_is_the_baseline_bit_for_bit(self):
        for train in (True, False):
            with self.subTest(train=train):
                ref, out = self.forward(self.base, train), self.forward(self.off, train)
                self.assertTrue(torch.equal(out, ref))
                self.assertGreater(ref.std().item(), 1e-3)
        ref, out = self.backward(self.base, self.forward(self.base, True)), self.backward(self.off, self.forward(self.off, True))
        self.assertEqual(list(ref), list(out))
        for name in ref:
            with self.subTest(param=name):
                self.assertEqual(ref[name] is None, out[name] is None)
                if ref[name] is not None:
                    self.assertTrue(torch.equal(out[name], ref[name]))

    def test_knob_on_at_init_is_knob_off(self):
        for train in (True, False):
            with self.subTest(train=train), torch.no_grad():
                torch.testing.assert_close(self.forward(self.on, train), self.forward(self.off, train), rtol=1e-12, atol=1e-12)
        ref, out = self.backward(self.off, self.forward(self.off, True)), self.backward(self.on, self.forward(self.on, True))
        rows = slice(POST_LANES, POST_LANES + self.on.mudd_mid_lanes)
        for name in ref:
            with self.subTest(param=name):
                self.assertEqual(ref[name] is None, out[name] is None)
                if ref[name] is None:
                    continue
                got, want = out[name], ref[name]
                if name in ("mudd_gate_w2", "mudd_gate_b2"):
                    # The read rows learn from step 1 (c = 0, d loss / d c != 0); the record's rows are unchanged.
                    self.assertTrue(bool((got[1, rows] != 0).any(-1).all()) if got.dim() == 3 else bool((got[1, rows] != 0).all()))
                    self.assertFalse(bool(want[1, POST_LANES:].any()))
                    got, want = torch.cat([got[0].flatten(), got[1, :POST_LANES].flatten()]), \
                        torch.cat([want[0].flatten(), want[1, :POST_LANES].flatten()])
                torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12 * max(want.abs().max().item(), 1.0))

    def test_site_inputs_match_the_reference_in_training(self):
        self.check_site_inputs(True)

    def test_site_inputs_match_the_reference_in_validation(self):
        self.check_site_inputs(False)

    def test_report_lines(self):
        self.check_report_lines()

    def test_fullgraph_trace_of_the_model_forward(self):
        # model/gpt.py's own forward with the knob on and nonzero read rows, traced with fullgraph=True (aot_eager:
        # the trainer's dynamo trace and AOT graphs, without Inductor), forward and backward equal to eager.
        on = self.on
        names = ("mudd_gate_w1", "mudd_gate_w2", "mudd_gate_b2", "_mudd_gate_scale", "mlp_bank")
        with self.nonzero_rows():
            on.zero_grad(set_to_none=True)
            eager = self.forward(on, True).sum()
            eager.backward()
            eager_grads = [on.get_parameter(n).grad.clone() for n in names]
            on.zero_grad(set_to_none=True)
            torch._dynamo.reset()
            try:
                traced = self.forward(on, True, lambda m: torch.compile(m, backend="aot_eager", fullgraph=True)).sum()
                traced.backward()
                torch.testing.assert_close(traced, eager, rtol=1e-12, atol=1e-12)
                for n, want in zip(names, eager_grads):
                    torch.testing.assert_close(on.get_parameter(n).grad, want, rtol=1e-10, atol=1e-12)
                self.assertTrue(bool(on.mudd_gate_w2.grad[1, POST_LANES:].any(-1).all()))
            finally:
                on.zero_grad(set_to_none=True)

    def test_knob_off_adam_step_keeps_the_unused_rows_at_zero(self):
        """One backward of the knob-off model, then the record's Adam step (AnvilAndAdam._adam_update_step, the
        arithmetic the fused replicated kernel mirrors) with the gate rows' optimizer settings: rows 13.. of the
        post gate get an exactly-zero gradient and stay exactly 0; the record's rows move."""
        grads = self.backward(self.off, self.forward(self.off, True))
        with stubbed_track_modules():
            anvil = importlib.import_module("track_1_short.optim.anvil")
            training = importlib.import_module("track_1_short.training")
            with patch.object(training, "AnvilAndAdam", MagicMock()), \
                    patch.object(training.TrainingManager, "reset", lambda self, state=None: None):
                manager = training.TrainingManager(SimpleNamespace(named_parameters=lambda: []),
                                                   SimpleNamespace(split_step=0), bank_update=None)
        step = anvil.AnvilAndAdam._adam_update_step._torchdynamo_orig_callable
        defaults = manager.adam_defaults
        for name in ("mudd_gate_w2", "mudd_gate_b2"):
            with self.subTest(param=name):
                cfg = manager.param_table[name]
                self.assertEqual((cfg["optim"], cfg["adam_betas"], cfg["lr_mul"]), ("adam", [0.9, 0.99], 0.1))
                p = self.off.get_parameter(name).detach().clone()
                g = grads[name]
                self.assertTrue(torch.equal(g[1, POST_LANES:], torch.zeros_like(g[1, POST_LANES:])))
                self.assertFalse(bool(p[1, POST_LANES:].any()))
                before = p.clone()
                lr = defaults["lr"] * cfg["lr_mul"]
                beta1, beta2 = cfg["adam_betas"]
                step(p, g, torch.zeros_like(p), torch.zeros_like(p), beta1, beta2, defaults["eps"],
                     torch.tensor(lr * (1 - beta2) ** 0.5 / (1 - beta1), dtype=F64),
                     torch.tensor(lr * lr * defaults["weight_decay"] * cfg.get("wd_mul", 1.0), dtype=F64))
                self.assertFalse(bool(p[1, POST_LANES:].any()))
                self.assertTrue(bool((p[1, :POST_LANES] != before[1, :POST_LANES]).any()))


class SourceSevenTests(_Harness, unittest.TestCase):
    """Source 7 (cache[7]) at 8m / 9m, sources out of default order, a lone attention site."""
    SITES = "9m:7+0+3,5a:3,8m:7"
    ENV = {"RTX_MUDD_MID": "1", "RTX_MUDD_MID_SITES": SITES}

    def test_lanes(self):
        self.assertEqual(self.on.mudd_mid_at, {(9, 1): (13, (7, 0, 3)), (5, 0): (16, (3,)), (8, 1): (17, (7,))})
        self.assertIn("lanes=5 gate=post rows=13..17 init=0", self.on.mudd_mid_proof_line())

    def test_knob_on_at_init_is_knob_off(self):
        for train in (True, False):
            with self.subTest(train=train), torch.no_grad():
                torch.testing.assert_close(self.forward(self.on, train), self.forward(self.off, train), rtol=1e-12, atol=1e-12)

    def test_site_inputs_match_the_reference_in_training(self):
        self.check_site_inputs(True)

    def test_site_inputs_match_the_reference_in_validation(self):
        self.check_site_inputs(False)

    def test_report_lines(self):
        self.check_report_lines()


class OptimizerWiringTests(unittest.TestCase):
    def test_table_and_orders_cover_the_same_labels(self):
        # No new parameter and no table change: the knob-on model's labels are the record's, all in the table
        # and both orders (AnvilAndAdam asserts the orders equal the present labels).
        with stubbed_track_modules():
            training = importlib.import_module("track_1_short.training")
            with patch.object(training, "AnvilAndAdam", MagicMock()), \
                    patch.object(training.TrainingManager, "reset", lambda self, state=None: None):
                manager = training.TrainingManager(SimpleNamespace(named_parameters=lambda: []),
                                                   SimpleNamespace(split_step=0), bank_update=None)
        off_labels = {p.label for p in build_gpt(1000)[1].parameters()}
        on_labels = {p.label for p in build_gpt(1000, RTX_MUDD_MID="1")[1].parameters()}
        self.assertEqual(on_labels, off_labels)
        self.assertEqual(set(manager.scatter_order), on_labels)
        self.assertEqual(set(manager.work_order), on_labels)
        self.assertTrue(on_labels <= set(manager.param_table))
        self.assertFalse((ROOT / "track_1_short" / "training.py").read_text(encoding="utf-8").count("mudd_mid"))


if __name__ == "__main__":
    unittest.main()
