"""CPU checks of the RTX 5090 port of PR #414 (branch pr-baseline): what the port adds on top of the record's code.

No GPU, no triton. Covered: the truncated attention backward as a FlexAttention mask (against an fp64 reference of
FA3's truncated estimator), the in-place bank gradients in the fp32 accumulator, the sampled lm_head dW decision
(stage mapping, and that a compiled graph re-specializes when the port changes it), the microbatch loader on the new
Shard API, and the trainer's wiring (source checks). The CUDA kernels themselves need the GPU smoke check.

    python -m unittest discover -s tests -p test_pr414_port.py -v
"""
import ast
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PORTABLE", "1")

from track_1_short.config import (  # noqa: E402
    LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, WS_POST_YARN_EXT, Hyperparameters, short_bwd_window_tokens,
)
from track_1_short.portable import attention as pattn  # noqa: E402
from track_1_short.portable.config import VIRTUAL_WORLD  # noqa: E402
from track_1_short.portable.grads import GradAccumulator  # noqa: E402
from track_1_short.schedule import TrainingSchedule  # noqa: E402

TRAINER = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")


def schedule():
    args = Hyperparameters()
    return TrainingSchedule(TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations,
                            device="cpu", cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE,
                            ws_post_yarn_ext=WS_POST_YARN_EXT)


def module_source(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------------
# Truncated attention backward


def reference_attention(q, k, v, doc, window, window_bwd, scale, grad_out):
    """fp64 FA3 varlen attention with window `window`, and the truncated backward of PR #371 / record #404: P rebuilt
    from the forward's LSE, kept only where q - kv <= window_bwd, no renormalization; D from the forward's output."""
    T = q.shape[-2]
    i = torch.arange(T)[:, None]
    j = torch.arange(T)[None, :]
    same = doc[:, None] == doc[None, :]
    fwd_mask = (i >= j) & (i - j <= window) & same
    bwd_mask = (i >= j) & (i - j <= window_bwd) & same
    s = (q @ k.transpose(-1, -2)) * scale
    s = s.masked_fill(~fwd_mask, float("-inf"))
    lse = torch.logsumexp(s, dim=-1, keepdim=True)
    out = torch.exp(s - lse) @ v
    p = torch.exp(s - lse) * bwd_mask
    dv = p.transpose(-1, -2) @ grad_out
    dp = grad_out @ v.transpose(-1, -2)
    d = (grad_out * out).sum(-1, keepdim=True)
    ds = p * (dp - d)
    dq = ds @ k * scale
    dk = ds.transpose(-1, -2) @ q * scale
    return out, dq, dk, dv


class TruncatedBackwardTests(unittest.TestCase):
    T, H, D = 512, 2, 16

    def inputs(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        q, k, v = (torch.randn(1, self.H, self.T, self.D, generator=g, dtype=torch.float64) for _ in range(3))
        doc = torch.zeros(self.T, dtype=torch.int32)
        doc[150:] = 1
        doc[400:] = 2  # three documents, boundaries off the 128-token blocks
        grad_out = torch.randn(1, self.H, self.T, self.D, generator=g, dtype=torch.float64)
        return q, k, v, doc, grad_out

    def run_flex(self, q, k, v, doc, window, window_bwd, grad_out):
        from torch.nn.attention.flex_attention import flex_attention
        q, k, v = (t.clone().requires_grad_(True) for t in (q, k, v))
        short = pattn.ShortWindow(window, window_bwd, torch.device("cpu")) if window_bwd < window else None
        mask = pattn._build_document_block_mask(doc, window, short)
        out = flex_attention(q, k, v, block_mask=mask, scale=self.D ** -0.5)
        if short is not None:
            short.enter_backward()
        out.backward(grad_out)
        return out.detach(), q.grad, k.grad, v.grad, mask

    def test_flex_backward_is_the_truncated_estimator(self):
        q, k, v, doc, grad_out = self.inputs()
        out, dq, dk, dv, _ = self.run_flex(q, k, v, doc, 300, 130, grad_out)
        ref = reference_attention(q[0], k[0], v[0], doc, 300, 130, self.D ** -0.5, grad_out[0])
        for name, got, want in zip(("out", "dq", "dk", "dv"), (out, dq, dk, dv), ref):
            torch.testing.assert_close(got[0], want, rtol=1e-9, atol=1e-9, msg=name)

    def test_truncation_changes_the_gradient_and_not_the_forward(self):
        q, k, v, doc, grad_out = self.inputs(1)
        out_t, dq_t, *_ = self.run_flex(q, k, v, doc, 300, 130, grad_out)
        out_e, dq_e, *_ = self.run_flex(q, k, v, doc, 300, 300, grad_out)
        torch.testing.assert_close(out_t, out_e, rtol=0, atol=0)
        self.assertGreater((dq_t - dq_e).abs().max().item(), 1e-3)
        exact = reference_attention(q[0], k[0], v[0], doc, 300, 300, self.D ** -0.5, grad_out[0])
        torch.testing.assert_close(dq_e[0], exact[1], rtol=1e-9, atol=1e-9)

    def test_full_blocks_lie_inside_the_backward_window(self):
        doc = torch.zeros(1024, dtype=torch.int32)
        plain = pattn._build_document_block_mask(doc, 640)
        short = pattn._build_document_block_mask(doc, 640, pattn.ShortWindow(640, 384, torch.device("cpu")))
        # Same blocks visited (the forward window), fewer of them skip the mask.
        dense = lambda m: (m.to_dense() > 0)
        self.assertTrue(torch.equal(dense(plain), dense(short)))
        self.assertLess(int(short.full_kv_num_blocks.sum()), int(plain.full_kv_num_blocks.sum()))
        num = short.full_kv_num_blocks[0, 0]
        idx = short.full_kv_indices[0, 0]
        for qb in range(8):
            for kb in idx[qb, :num[qb]].tolist():
                self.assertLessEqual(qb * 128 + 127 - kb * 128, 384)  # every element inside 384

    def test_training_masks_follow_the_stage_backward_window(self):
        seqlens = torch.tensor([0, 300, 700] + [1024] * 5, dtype=torch.int32)
        masks, window = pattn.build_training_window_masks(seqlens, 1024, 384, 896, 384)
        self.assertIsNone(window)
        self.assertEqual(len(masks), 3)
        masks, window = pattn.build_training_window_masks(seqlens, 1024, 384, 896, 256)
        self.assertEqual((window.forward_tokens, window.backward_tokens, int(window.tokens)), (384, 256, 384))
        window.enter_backward()
        self.assertEqual(int(window.tokens), 256)
        self.assertEqual(window.tokens._version, 0)  # autograd saved it: its version must not move

    def test_start_up_check_passes_on_the_eager_kernel(self):
        """The trainer's GPU check (compiled there) on CPU, eagerly: it accepts the truncated gradient ..."""
        self.assertIsNone(pattn.check_truncated_backward(torch.device("cpu"), compile=False, tokens=512))

    def test_start_up_check_rejects_an_exact_backward(self):
        """... and fails loudly if the backward ignored the narrowed window."""
        with patch.object(pattn.ShortWindow, "enter_backward", lambda self: None):
            problem = pattn.check_truncated_backward(torch.device("cpu"), compile=False, tokens=512)
        self.assertIn("differs from the truncated reference", problem)

    def test_stage_windows_are_the_records(self):
        bwd = [short_bwd_window_tokens(s) for s in TRAINING_STAGES]
        fwd = [s.window_sizes[0] * 128 for s in TRAINING_STAGES]
        self.assertEqual(list(zip(fwd, bwd)), [(128, 128), (384, 256), (640, 384), (640, 640), (768, 768)])


# ---------------------------------------------------------------------------------------------------------------------
# In-place bank gradients


class InplaceGradientTests(unittest.TestCase):
    def setUp(self):
        cfg = lambda label, optim: types.SimpleNamespace(label=label, optim=optim)
        self.bank = torch.nn.Parameter(torch.zeros(4, 3, dtype=torch.bfloat16))
        self.dense = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
        self.buffer = torch.zeros(4, 3, dtype=torch.bfloat16)
        self.acc = GradAccumulator({self.bank: cfg("moe_bank", "anvil"), self.dense: cfg("scalars", "adam")},
                                   {self.bank: self.buffer})

    def test_each_backward_overwrites_and_the_accumulator_sums(self):
        for value in (1.0, 2.0, 3.0):
            self.buffer.fill_(value)  # what the experts' dw_into_bank does on every backward
            self.dense.grad = torch.full((2,), value, dtype=torch.bfloat16)
            self.acc.collect()
            self.assertIsNone(self.dense.grad)
        self.acc.release(do_adam=True)
        torch.testing.assert_close(self.bank.grad.float(), torch.full((4, 3), 6.0 / VIRTUAL_WORLD))
        torch.testing.assert_close(self.dense.grad.float(), torch.full((2,), 6.0 / VIRTUAL_WORLD))
        self.assertEqual(self.bank.grad.dtype, torch.bfloat16)
        self.acc.release(do_adam=True)  # the window restarts: nothing seen, no gradient
        self.assertIsNone(self.bank.grad)

    def test_inplace_bank_after_params_of_other_shapes(self):
        """Regression (5090 smoke, 86e6f01): membership of a parameter in a list compared tensors elementwise
        (`p in list` falls back to ==) and failed on the first parameter of another shape before the bank."""
        cfg = lambda label, optim: types.SimpleNamespace(label=label, optim=optim)
        gate = torch.nn.Parameter(torch.zeros(6, 12, dtype=torch.bfloat16))
        lm = torch.nn.Parameter(torch.zeros(768, 50, dtype=torch.bfloat16))
        bank = torch.nn.Parameter(torch.zeros(5, 2, 768, dtype=torch.bfloat16))
        buffer = torch.zeros(5, 2, 768, dtype=torch.bfloat16)
        acc = GradAccumulator({gate: cfg("scalars", "adam"), lm: cfg("lm_head", "adam"),
                               bank: cfg("moe_bank", "anvil")}, {bank: buffer})
        buffer.fill_(1.0)
        acc.collect()
        acc.release(do_adam=False)
        torch.testing.assert_close(bank.grad.float(), torch.full((5, 2, 768), 1.0 / VIRTUAL_WORLD))
        with self.assertRaises(AssertionError):  # a buffer for a parameter the optimizer does not own
            GradAccumulator({gate: cfg("scalars", "adam")}, {bank: buffer})

    def test_an_autograd_gradient_on_an_inplace_bank_fails(self):
        self.bank.grad = torch.ones(4, 3, dtype=torch.bfloat16)
        with self.assertRaises(AssertionError):
            self.acc.collect()


# ---------------------------------------------------------------------------------------------------------------------
# Sampled lm_head dW


def sampled_head_constants():
    """MIN_ROWS, GROUP and sample_dw from perf/kernels/sampled_head.py without importing triton."""
    tree = ast.parse(module_source("track_1_short/perf/kernels/sampled_head.py"))
    namespace = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            name = node.targets[0].id if isinstance(node, ast.Assign) else node.target.id
            if name in ("GROUP", "MIN_ROWS", "STEP_ROWS"):
                exec(compile(ast.Module([node], []), "sampled_head", "exec"), namespace)
        if isinstance(node, ast.FunctionDef) and node.name == "sample_dw":
            exec(compile(ast.Module([node], []), "sampled_head", "exec"), namespace)
    return namespace


class SampledDwTests(unittest.TestCase):
    def test_the_port_follows_the_records_rows_per_rank(self):
        ns = sampled_head_constants()
        self.assertEqual(ns["MIN_ROWS"], 32768)
        rows = [s.batch_size // VIRTUAL_WORLD for s in TRAINING_STAGES]
        self.assertEqual(rows, [16384, 32768, 49152, 40960, 16384])
        ns["STEP_ROWS"] = None
        self.assertFalse(ns["sample_dw"](16384))  # the record on a 16384-row microbatch ...
        decided = []
        for r in rows:
            ns["STEP_ROWS"] = r
            decided.append(ns["sample_dw"](16384))  # ... and the port on its 16384-row microbatches
        self.assertEqual(decided, [False, True, True, True, False])

    def test_both_cplm_losses_decide_in_the_forward(self):
        tree = ast.parse(module_source("track_1_short/perf/kernels/cplm.py"))
        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        for name in ("FusedCPLMCrossEntropy", "SampledCPLMCrossEntropy"):
            methods = {m.name: ast.unparse(m) for m in classes[name].body if isinstance(m, ast.FunctionDef)}
            self.assertIn("ctx.sample_dw = sampled_head.sample_dw(", methods["forward"], name)
            self.assertIn("if ctx.sample_dw:", methods["backward"], name)
            self.assertNotIn("MIN_ROWS", methods["backward"], name)

    def test_a_compiled_graph_respecializes_on_the_step_rows(self):
        """The mechanism the port relies on: a module global read in an autograd.Function's forward is guarded, so
        changing it recompiles instead of replaying the stale branch."""
        holder = types.ModuleType("rows_holder")
        holder.STEP_ROWS = 16384
        sys.modules["rows_holder"] = holder

        class Scaled(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.sample = sys.modules["rows_holder"].STEP_ROWS >= 32768
                return x * 2

            @staticmethod
            def backward(ctx, grad):
                return grad * (4.0 if ctx.sample else 1.0)

        torch._dynamo.reset()
        fn = torch.compile(lambda x: Scaled.apply(x).sum(), backend="aot_eager", fullgraph=True)
        grads = []
        for rows in (16384, 49152, 16384):
            holder.STEP_ROWS = rows
            x = torch.ones(3, requires_grad=True)
            fn(x).backward()
            grads.append(x.grad[0].item())
        self.assertEqual(grads, [1.0, 4.0, 1.0])


# ---------------------------------------------------------------------------------------------------------------------
# Data: the microbatch loader on the record's new Shard API


def write_shard(path: Path, tokens: np.ndarray):
    header = np.zeros(256, dtype=np.int32)
    header[:3] = (20240520, 1, tokens.size)
    with path.open("wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())


class LoaderTests(unittest.TestCase):
    def test_microbatches_on_a_synthetic_shard(self):
        stub = types.ModuleType("track_1_short.ngram_table")
        stub.ngram_row_ids = lambda x: torch.zeros(2 * x.numel(), dtype=torch.int32)

        class Staging:
            def upload(self, *tensors):
                return tensors
        rng = np.random.default_rng(0)
        tokens = rng.integers(1, 50000, size=200_000)
        tokens[rng.choice(tokens.size, size=600, replace=False)] = 50256  # BOS
        tokens[0] = 50256
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, patch.dict(sys.modules, {"track_1_short.ngram_table": stub}):
            for name in ("track_1_short.data", "track_1_short.portable.data"):
                sys.modules.pop(name, None)
            from track_1_short import data as record_data
            from track_1_short.portable import data as pdata

            def pread(fd, out, offset, nbytes):  # os.preadv is POSIX-only; the same bytes, one read
                os.lseek(fd, offset, os.SEEK_SET)
                out.view(np.uint8)[:nbytes] = np.frombuffer(os.read(fd, nbytes), dtype=np.uint8)
                return nbytes
            record_data.pread_parallel = pread
            for i in range(2):
                write_shard(Path(folder) / f"train_{i:06d}.bin", tokens)
            loader = pdata.MicrobatchLoader(str(Path(folder) / "train_*.bin"), 2048, Staging())
            for _ in range(3):
                batches = loader.next_step(4, 896)
                self.assertEqual(len(batches), 4)
                for b in batches:
                    self.assertEqual(b.inputs.numel(), 2048)
                    self.assertEqual(b.targets.numel(), 2048)
                    cu = b.cum_seqlens
                    self.assertEqual(int(cu[0]), 0)
                    self.assertTrue(bool((cu[1:] >= cu[:-1]).all()))
                    self.assertEqual(int(cu[-1]), 2048)
            for name in ("track_1_short.data", "track_1_short.portable.data"):
                sys.modules.pop(name, None)


# ---------------------------------------------------------------------------------------------------------------------
# The local tables' update event, through the record's own merge Adam entry point (its Python checks run for real)


def exec_nodes(path, names, namespace):
    """Run the named top-level assignments / functions of a module's source in `namespace` (no imports of it)."""
    for node in ast.parse(module_source(path)).body:
        target = (node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                  else getattr(node, "name", None))
        if target in names:
            exec(compile(ast.Module([node], []), path, "exec"), namespace)
    return namespace


class LocalTablesTests(unittest.TestCase):
    ROWS = 32

    def import_tables(self):
        launches = []

        class Kernel:  # stands in for the Triton launch; records the grid and the row-entry count
            def __getitem__(self, grid):
                return lambda *args, **kwargs: launches.append((grid, args[8], kwargs))
        ngram = exec_nodes("track_1_short/ngram_table.py",
                           {"NGRAM_DIM", "NGRAM_LR_MUL", "NGRAM_WD_MUL", "NGRAM_ADAM_BETA2", "NGRAM_ADAM_PERIOD4_START",
                            "NGRAM_WD_MUL_PERIOD4", "GRAD_ACCUM_DTYPE", "adam_beta2_and_wd_mul"}, {"torch": torch})
        adam = exec_nodes("track_1_short/perf/kernels/ngram_adam.py", {"merge_adam_rows_", "_check_state"},
                          {"torch": torch, "_merge_adam_kernel": Kernel(),
                           "triton": types.SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length())})
        modules = {
            "track_1_short.ngram_table": types.SimpleNamespace(NGRAM_VOCAB_SIZE=self.ROWS, **{
                k: ngram[k] for k in ("GRAD_ACCUM_DTYPE", "NGRAM_ADAM_BETA2", "NGRAM_DIM", "NGRAM_LR_MUL",
                                      "adam_beta2_and_wd_mul")}),
            "track_1_short.optim.anvil": types.SimpleNamespace(AnvilAndAdam=object),
            "track_1_short.perf.kernels.ngram_adam": types.SimpleNamespace(merge_adam_rows_=adam["merge_adam_rows_"]),
            "track_1_short.perf.kernels.row_scatter": types.SimpleNamespace(
                scatter_add_rows=lambda src, idx, dst: dst.index_add_(0, idx.long(), src.to(dst.dtype))),
            "track_1_short.perf.kernels.value_embed": types.SimpleNamespace(GRAD_DTYPE=torch.float16),
        }
        with patch.dict(sys.modules, modules):
            sys.modules.pop("track_1_short.portable.tables", None)
            from track_1_short.portable import tables
        sys.modules.pop("track_1_short.portable.tables", None)
        return tables, launches

    def test_the_event_runs_the_records_merge_adam_over_every_row(self):
        tables, launches = self.import_tables()
        ngram = tables.LocalNgramTable(max_events=8, device=torch.device("cpu"))
        sink = ngram.grad_sink(4)
        ids = torch.tensor([3, 3, 9, 31, 0, 5, 3, 7], dtype=torch.int32)
        ngram.accumulate_grad(ids, torch.ones(8, 768, dtype=torch.bfloat16))
        self.assertIsNotNone(sink)
        shard_calls = []
        optimizer = types.SimpleNamespace(adam_update_shard=lambda p, g: shard_calls.append((p, g.clone())))
        param = torch.nn.Parameter(torch.zeros(10, 4))
        value_embeds = tables.LocalValueEmbeds(param, optimizer, torch.device("cpu"))
        value_embeds.grad_accum.fill_(8.0)
        event = tables.LocalTables(ngram, value_embeds, lambda step: step == 1).optimizer_event(1, 0.01, 0.0, 1e-8)
        self.assertIsNone(tables.LocalTables(ngram, value_embeds, lambda step: False).optimizer_event(2, 0.01, 0.0, 1e-8))
        for phase in ("launch_ngram", "launch_value_embeds", "update", "finish"):  # AnvilAndAdam.step's order
            getattr(event, phase)()
        self.assertEqual(len(launches), 1)
        grid, entries, kwargs = launches[0]
        self.assertEqual((grid, entries, kwargs["D"]), ((self.ROWS,), self.ROWS, 768))  # one own entry per row
        self.assertEqual(int(ngram.grad.abs().sum()), 0)  # cleared for the next cycle
        self.assertEqual(ngram.adam_events, 1)
        self.assertIs(shard_calls[0][0], param)
        torch.testing.assert_close(shard_calls[0][1], torch.full((10, 4), 1.0, dtype=torch.float16))  # 8 / 8 ranks
        self.assertEqual(int(value_embeds.grad_accum.abs().sum()), 0)


# ---------------------------------------------------------------------------------------------------------------------
# portable/kernel_checks.py check_moe_kernels: its references, against a torch model of moe_mlp.py's kernels


def fake_moe_kernels(broken_mm_dtype=None):
    """moe_mlp.py's kernels as their docstrings define them, in torch (CPU). broken_mm_dtype: grouped_mm returns NaN
    for that A dtype unless it is in MM_TORCH_FALLBACK (what the 5090 did to the MoE dx)."""
    R = 128
    e4, e5 = torch.float8_e4m3fn, torch.float8_e5m2
    fake = types.SimpleNamespace(BLOCK_M=R, MM_TORCH_FALLBACK=set(), LRS_TORCH_FALLBACK=set())

    def quant(t, fmt, scale):
        limit = 448.0 if fmt == e4 else 57344.0
        return (t.float() * (1.0 / scale)).clamp(-limit, limit).to(fmt)

    def dispatch(expert, E):
        T = expert.numel()
        counts = torch.bincount(expert, minlength=E)
        padded = (counts + R - 1) // R * R
        offs = padded.cumsum(0)
        m_pad = (T + R - 1) // R * R + (E - 1) * R
        src = torch.full((m_pad,), T, dtype=torch.int32)
        dest = torch.empty(T, dtype=torch.int32)
        tile_expert = torch.full((m_pad // R,), E - 1, dtype=torch.int32)
        start = 0
        for e in range(E):
            tokens = (expert == e).nonzero(as_tuple=True)[0]
            src[start:start + tokens.numel()] = tokens.int()
            dest[tokens] = torch.arange(start, start + tokens.numel(), dtype=torch.int32)
            tile_expert[start // R:(start + int(padded[e])) // R] = e
            start += int(padded[e])
        return dest, src, offs.int(), tile_expert, counts.int()

    def rows_of(t, src):
        return torch.cat([t, t.new_zeros(1, t.shape[1])])[src.long()]

    def row_expert(tile_expert):
        return tile_expert.long().repeat_interleave(R)

    def per_expert(a, w, n, te):
        re = row_expert(te)
        out = torch.zeros(a.shape[0], n)
        for e in range(int(re.max()) + 1):
            idx = (re == e).nonzero(as_tuple=True)[0]
            out[idx] = a.float()[idx] @ w[e * n:(e + 1) * n].float().T
        return out

    def gather_x(x, src, scale):
        f8 = quant(rows_of(x, src), e4, scale)
        return f8, f8.T.contiguous()

    def lrs(a, b, te, dequant, dq2, n, *, forward, post_scale, amax, aux=None, dpre_scale=None):
        acc = per_expert(a, b, n, te) * (dequant[row_expert(te)][:, None] * dq2)
        if forward:
            out = quant(torch.relu(acc.bfloat16()).square(), e4, post_scale)
        else:
            c = (2.0 * acc * torch.sqrt(aux.float() * post_scale)).bfloat16()
            out = quant(c, e5, dpre_scale)
        return out, out.T.contiguous()

    def mm(a, b, te, dequant, dq2, n):
        out = (per_expert(a, b, n, te) * (dequant[row_expert(te)][:, None] * dq2)).bfloat16()
        if a.dtype == broken_mm_dtype and a.dtype not in fake.MM_TORCH_FALLBACK:
            out[::7] = float("nan")
        return out

    def gather_g(grad, y_pad, src, gate, scale):
        valid = (src < grad.shape[0])
        g = rows_of(grad.float() * gate[:, None], src)
        f8 = quant(g, e5, scale)
        ds = (rows_of(grad.float(), src) * y_pad.float()).sum(1) * valid
        return f8, f8.T.contiguous(), ds

    def dw(a_t, b_t, offs, scale_a, scale_b, E, out, acc_flag):
        H = a_t.shape[0]
        ends = offs.tolist()
        for e in range(E):
            lo, hi = (ends[e - 1] if e else 0), ends[e]
            block = (a_t[:, lo:hi].float() @ b_t[:, lo:hi].float().T) * (scale_a * scale_b)
            out[e * H:(e + 1) * H] = block.bfloat16()
        return out

    def dx_combine(dx_pad, dest, dlogits, router):
        return (dx_pad.float()[dest.long()] + dlogits @ router.float()).bfloat16()

    fake.moe_dispatch, fake.gather_quant_dual, fake.grouped_linear_relu_square = dispatch, gather_x, lrs
    fake.grouped_mm, fake.grad_gather_quant, fake._grouped_weight_grad_impl, fake.dx_combine = mm, gather_g, dw, dx_combine
    return fake


class MoeKernelCheckTests(unittest.TestCase):
    def run_check(self, fake):
        from track_1_short.portable import kernel_checks
        lines = []
        with patch.dict(sys.modules, {"track_1_short.perf.kernels.moe_mlp": fake}):
            with patch.object(kernel_checks, "moe_kernel_report",
                              lambda: kernel_checks.__dict__["_report_impl"](experts=4, hidden=256, dim=256,
                                                                             tokens=1024, device="cpu")):
                problem = kernel_checks.check_moe_kernels(lambda message, console=False: lines.append(message))
        return problem, lines

    def setUp(self):
        from track_1_short.portable import kernel_checks
        kernel_checks._report_impl = kernel_checks.moe_kernel_report

    def test_the_references_accept_correct_kernels(self):
        problem, lines = self.run_check(fake_moe_kernels())
        self.assertIsNone(problem, lines)
        self.assertEqual(len(lines), 10)  # one line per kernel, no fallback
        self.assertTrue(all(" ok " in line for line in lines), lines)

    def test_a_nan_grouped_gemm_moves_to_cublas_and_passes(self):
        fake = fake_moe_kernels(broken_mm_dtype=torch.float8_e5m2)
        problem, lines = self.run_check(fake)
        self.assertIsNone(problem, lines)
        self.assertEqual(fake.MM_TORCH_FALLBACK, {torch.float8_e5m2})
        self.assertTrue(any(line.startswith("[moe-check] mm_backward_e5m2 FAIL rel=nan") for line in lines), lines)
        self.assertTrue(any(line.startswith("[moe-check] mm_backward_e5m2(cublas) ok") for line in lines), lines)

    def test_the_cublas_fallback_is_the_grouped_gemm(self):
        """moe_mlp._grouped_mm_scaled (the fallback itself, run on CPU) against the per-tile definition."""
        ns = {"torch": torch, "BLOCK_M": 128}
        for node in ast.parse(module_source("track_1_short/perf/kernels/moe_mlp.py")).body:
            if isinstance(node, ast.FunctionDef) and node.name == "_grouped_mm_scaled":
                exec(compile(ast.Module([node], []), "moe_mlp", "exec"), ns)
        g = torch.Generator().manual_seed(3)
        E, N, K = 3, 32, 64
        tile_expert = torch.tensor([0, 0, 2, 2, 2, 1, 2], dtype=torch.int32)  # runs, and a tail tile of E - 1
        a = (torch.randn(128 * 7, K, generator=g) * 4).to(torch.float8_e5m2)
        b = (torch.randn(E * N, K, generator=g) * 4).to(torch.float8_e4m3fn)
        dequant, dq2 = torch.tensor([0.5, 0.25, 2.0]), torch.tensor([0.125])
        out = ns["_grouped_mm_scaled"](a, b, tile_expert, dequant, dq2, N)
        rows = tile_expert.long().repeat_interleave(128)
        want = torch.stack([a.float()[r] @ b[rows[r] * N:(rows[r] + 1) * N].float().T for r in range(a.shape[0])])
        want = want * (dequant[rows][:, None] * dq2)
        torch.testing.assert_close(out.float(), want, rtol=1e-2, atol=1e-2)

    def test_a_broken_lrs_backward_moves_to_torch(self):
        """What the 5090 did (669e5d4): the fused backward wrong, its row and transposed outputs disagreeing."""
        fake = fake_moe_kernels()
        good = fake.grouped_linear_relu_square

        def broken(*a, **k):
            out, out_t = good(*a, **k)
            if k["forward"] or False in fake.LRS_TORCH_FALLBACK:
                return out, out_t
            return out, out_t.flip(0)
        fake.grouped_linear_relu_square = broken
        problem, lines = self.run_check(fake)
        self.assertIsNone(problem, lines)
        self.assertEqual(fake.LRS_TORCH_FALLBACK, {False})
        self.assertTrue(any(l.startswith("[moe-check] lrs_backward FAIL") and "transposed_equal=False" in l for l in lines))
        self.assertTrue(any(l.startswith("[moe-check] lrs_backward(torch) ok") for l in lines), lines)

    def test_a_broken_kernel_without_fallback_is_reported(self):
        fake = fake_moe_kernels()
        good = fake.dx_combine
        fake.dx_combine = lambda *a: good(*a) * 2
        problem, _ = self.run_check(fake)
        self.assertIn("dx_combine", problem)

    def test_the_torch_lrs_is_the_kernels_arithmetic(self):
        """moe_mlp._grouped_lrs_torch (the fallback itself, on CPU) against the kernel's epilogue, both directions."""
        ns = {"torch": torch, "BLOCK_M": 128, "E4M3": torch.float8_e4m3fn, "E5M2": torch.float8_e5m2}
        for node in ast.parse(module_source("track_1_short/perf/kernels/moe_mlp.py")).body:
            if isinstance(node, ast.FunctionDef) and node.name == "_grouped_lrs_torch":
                exec(compile(ast.Module([node], []), "moe_mlp", "exec"), ns)
        fake = fake_moe_kernels()
        g = torch.Generator().manual_seed(4)
        E, N, K = 3, 256, 128
        tile_expert = torch.tensor([0, 2, 2, 1, 2], dtype=torch.int32)
        a = (torch.randn(128 * 5, K, generator=g) * 4).to(torch.float8_e4m3fn)
        b = (torch.randn(E * N, K, generator=g) * 4).to(torch.float8_e4m3fn)
        dequant, dq2, ps = torch.tensor([0.01, 0.02, 0.005]), torch.tensor([0.0625]), torch.tensor([0.25])
        amax_t, amax_f = torch.zeros(1), torch.zeros(1)
        post, post_t = ns["_grouped_lrs_torch"](a, b, tile_expert, dequant, dq2, N, forward=True, post_scale=ps,
                                                amax=amax_t)
        want, _ = fake.grouped_linear_relu_square(a, b, tile_expert, dequant, dq2, N, forward=True, post_scale=ps,
                                                  amax=amax_f)
        self.assertLess(float((post.float() - want.float()).norm() / want.float().norm()), 2e-2)
        self.assertTrue(torch.equal(post_t.view(torch.uint8), post.view(torch.uint8).T))
        self.assertGreater(float(amax_t), 0)
        grad = (torch.randn(128 * 5, K, generator=g)).to(torch.float8_e5m2)
        ds = torch.tensor([2.0 ** -6])
        dpre, _ = ns["_grouped_lrs_torch"](grad, b, tile_expert, dequant, dq2, N, forward=False, post_scale=ps,
                                           amax=torch.zeros(1), aux=post, dpre_scale=ds)
        want, _ = fake.grouped_linear_relu_square(grad, b, tile_expert, dequant, dq2, N, forward=False, post_scale=ps,
                                                  amax=torch.zeros(1), aux=post, dpre_scale=ds)
        self.assertLess(float((dpre.float() - want.float()).norm() / want.float().norm()), 2e-2)


# ---------------------------------------------------------------------------------------------------------------------
# tests/diagnose_pr414.py: the probes and the plain-torch stand-ins it bisects with


def import_diagnose():
    import importlib.util
    spec = importlib.util.spec_from_file_location("diagnose_pr414", ROOT / "tests/diagnose_pr414.py")
    diag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diag)
    return diag


class DiagnoseTests(unittest.TestCase):
    def test_probes_name_the_block_whose_backward_went_non_finite(self):
        diag = import_diagnose()
        log = diag.ProbeLog()
        probe = diag.make_probe(log)

        class Breaks(torch.autograd.Function):  # a finite forward whose backward makes NaN
            @staticmethod
            def forward(ctx, x):
                return x * 2

            @staticmethod
            def backward(ctx, g):
                return g * float("nan")
        x = torch.ones(4, requires_grad=True)
        h = probe(x, "embed.out")
        h = probe(h * 3, "block1.out")
        h = probe(Breaks.apply(h), "block2.out")
        loss = probe(h.sum(), "loss.out")
        loss.backward()
        self.assertIsNone(log.first_bad(log.forward))
        self.assertEqual([n for n, *_ in log.backward], ["loss.out", "block2.out", "block1.out", "embed.out"])
        self.assertEqual(log.first_bad(log.backward), "block1.out")  # the first gradient after block2's backward
        self.assertEqual(log.last_good_before_bad(log.backward), "block2.out")

    def test_moe_reference_routes_top1_and_gates(self):
        diag = import_diagnose()
        g = torch.Generator().manual_seed(0)
        E, D, H, T = 4, 8, 16, 32
        x = torch.randn(T, D, generator=g, dtype=torch.float64)
        w_fc, w_proj, router = (torch.randn(E, H, D, generator=g, dtype=torch.float64),
                                torch.randn(E, H, D, generator=g, dtype=torch.float64),
                                torch.randn(E, D, generator=g, dtype=torch.float64))
        post = torch.tensor(0.5, dtype=torch.float64)
        out, aux = diag.moe_reference(x, w_fc, w_proj, router, post, E)
        probs = torch.softmax(x @ router.T, -1)
        for t in range(T):
            e = int(probs[t].argmax())
            want = torch.relu(x[t] @ w_fc[e].T).square() @ w_proj[e] * probs[t, e] * 0.5
            torch.testing.assert_close(out[t], want, rtol=1e-5, atol=1e-5)  # the router runs in fp32
        counts = torch.bincount(probs.argmax(-1), minlength=E).double()
        torch.testing.assert_close(aux.double(), E * (counts / T * probs.mean(0)).sum(), rtol=1e-5, atol=1e-6)

    def test_sampled_ce_reference(self):
        diag = import_diagnose()
        g = torch.Generator().manual_seed(1)
        x, w = torch.randn(6, 8, generator=g), torch.randn(8, 20, generator=g)
        cand = torch.tensor([1, 4, 7, 9, 15])
        pos = torch.tensor([0, 1, 2, 3, 4, 0])
        z = 23 * torch.sigmoid((x @ w[:, cand] + 5) / 7.5)
        torch.testing.assert_close(diag.sampled_ce_reference(x, w, cand, pos),
                                   torch.nn.functional.cross_entropy(z, pos, reduction="none"))

    def test_every_case_is_reachable(self):
        diag = import_diagnose()
        source_text = module_source("tests/diagnose_pr414.py")
        for case in diag.CASES:
            self.assertIn(f'"{case}"', source_text)


# ---------------------------------------------------------------------------------------------------------------------
# The trainer's wiring


class TrainerWiringTests(unittest.TestCase):
    def step_body(self):
        tree = ast.parse(TRAINER)
        trainer = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Trainer")
        methods = {m.name: m for m in trainer.body if isinstance(m, ast.FunctionDef)}
        self.assertEqual([ast.unparse(stmt) for stmt in methods["train_step"].body[1:]], [
            "loss_sum = self.accumulate_step(step, batches)",
            "self.finish_step(step, tables)",
            "return loss_sum",
        ])
        return ast.unparse(methods["accumulate_step"]) + "\n" + ast.unparse(methods["finish_step"])

    def test_train_step_order(self):
        body = self.step_body()
        order = ["sampled_head.STEP_ROWS = tm.schedule.lookup(step)[0].batch_size // rtx.VIRTUAL_WORLD",
                 "build_training_window_masks(", "short_window.enter_backward()", "loss.backward()",
                 "self.grads.collect()", "self.grads.release(do_adam)", "def finish_step(", "tm.step_optimizers(",
                 "self.uncompiled.quantize_attn_fp8()",
                 "self.uncompiled.build_moe_cols()", "self.uncompiled.quantize_mlp_fp8(refresh_lm=do_adam)"]
        positions = [body.find(item) for item in order]
        self.assertTrue(all(p >= 0 for p in positions), dict(zip(order, positions)))
        self.assertEqual(positions, sorted(positions))

    def test_setup_and_validation(self):
        for text in ("inplace_grads = {uncompiled.moe_bank: uncompiled.moe_bank_grad}",
                     "inplace_grads[uncompiled.mlp_bank] = uncompiled.mlp_bank_grad",
                     "moe_publish=publish_moe", "uncompiled.quantize_moe_local()", "return uncompiled.gather_moe_f8()",
                     "prime_grouped_stage_cache(MOE_EXPERTS, MOE_TOPK", "sampled_head.init(device, 0)",
                     "cplm.cplm_init(ALL_CANDIDATE_COUNTS)", "training_manager.optimizer.land_bf16_replicas()",
                     "canon_mask_builder.release(model.canon_mask)", "canon_mask_builder.poll_upload(model.canon_mask)",
                     "uncompiled.cplm_diag.zero_()", "check_cplm_lut_matches_plain(sorted(cplm.CPLM_CE_KERNELS))"):
            self.assertIn(text, TRAINER)
        self.assertEqual(TRAINER.count("quantize_moe_full()"), 2)  # at init and after the post-warmup reset
        # The result lines run_pair.py and the pool statistics parse are unchanged.
        self.assertIn('f"step:{step}/{total_steps} val_loss:{val_loss.item():.6f} train_time:', TRAINER)
        self.assertIn('f"final_val_loss={val_loss.item():.6f} training_time_ms={training_time_ms:.0f} "', TRAINER)

    def test_local_tables_speak_the_optimizers_sparse_protocol(self):
        anvil = ast.parse(module_source("track_1_short/optim/anvil.py"))
        protocol = next(n for n in anvil.body if isinstance(n, ast.ClassDef) and n.name == "SparseUpdate")
        wanted = {m.name for m in protocol.body if isinstance(m, ast.FunctionDef)}
        tables = ast.parse(module_source("track_1_short/portable/tables.py"))
        event = next(n for n in tables.body if isinstance(n, ast.ClassDef) and n.name == "LocalTableEvent")
        self.assertEqual(wanted, {m.name for m in event.body if isinstance(m, ast.FunctionDef)})
        self.assertIn("merge_adam_rows_(", module_source("track_1_short/portable/tables.py"))

    def test_h100_tiled_optimizer_kernels_fit_their_pipeline_depth(self):
        """Every Triton launch in anvil_opt.py with a tile config steps its num_stages down on an SM120 overflow."""
        tree = ast.parse(module_source("track_1_short/perf/kernels/anvil_opt.py"))
        launches, fitted = [], []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
                launches.append(ast.unparse(node.func.value))
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_launch_fitting":
                fitted += [ast.unparse(c.func.value) for c in ast.walk(node.args[2])
                           if isinstance(c, ast.Call) and isinstance(c.func, ast.Subscript)]
        self.assertEqual(sorted(set(launches) - set(fitted)), ["_pre_kernel"])  # elementwise, no shared memory
        self.assertEqual(len(fitted), 6)

    def test_schedule_is_the_records(self):
        s = schedule()
        self.assertEqual(s.total_steps, 1049)
        self.assertEqual(s.boundaries, [(0, 280), (280, 595), (595, 970), (970, 1029), (1029, 1049)])
        for stage in TRAINING_STAGES:
            self.assertEqual(stage.batch_size % 16384, 0)


if __name__ == "__main__":
    unittest.main()
