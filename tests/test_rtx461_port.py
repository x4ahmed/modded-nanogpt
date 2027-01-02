"""CPU tests of the record #461 port to one RTX 5090 (branch rtx-461): what the port adds or changes, against fp64
references or the record's own code. No GPU, no Triton (modules that need it are stubbed or read as source).

Run: python -m unittest discover -s tests -p 'test_rtx461_port.py' -v
"""
import ast
import os
import shutil
import subprocess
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
# #461's run.sh environment (the modules read it at import), and the port switch.
for _key, _value in (("PORTABLE", "1"), ("TAPER_BATCH_UNITS", "20"), ("NUM_SCHEDULED_ITERATIONS", "1455"),
                     ("SPEC_LARGE", "1"), ("SPEC_SMALL", "1"), ("FILTER_POWER", "1024"), ("FILTER_BANKS", "vo_bank")):
    os.environ.setdefault(_key, _value)

from track_1_short.config import (  # noqa: E402
    LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, WS_POST_YARN_EXT, Hyperparameters,
)
from track_1_short.portable import attention as pattn  # noqa: E402
from track_1_short.portable import config as rtx  # noqa: E402
from track_1_short.schedule import TrainingSchedule  # noqa: E402

TRAINER = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
BASH = ("C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else shutil.which("bash"))


def module_source(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def exec_function(relative: str, name: str, namespace: dict) -> dict:
    """Run one top-level function definition of a module's source in `namespace` (the module itself is not imported)."""
    for node in ast.parse(module_source(relative)).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            exec(compile(ast.Module([node], []), relative, "exec"), namespace)
            return namespace
    raise AssertionError(f"{name} not in {relative}")


def schedule():
    args = Hyperparameters()
    return TrainingSchedule(TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations,
                            device="cpu", cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE,
                            ws_post_yarn_ext=WS_POST_YARN_EXT)


# ---------------------------------------------------------------------------------------------------------------------
# Attention: per-layer windows and their FlexAttention masks


def load_layer_windows():
    ns = {}
    tree = ast.parse(module_source("track_1_short/model/gpt.py"))
    for node in tree.body:  # the topology constants the function reads, evaluated from the record's source
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in (
                "NUM_LAYERS", "LONG_WINDOW_LAYERS", "PAIRED_HEAD_LAYERS"):
            exec(compile(ast.Module([node], []), "gpt.py", "exec"), ns)
    return exec_function("track_1_short/model/gpt.py", "layer_windows", ns)["layer_windows"]


def reference_attention(q, k, v, doc, window, window_bwd, scale, grad_out):
    """fp64 varlen attention with window `window` and the record's truncated backward (P from the forward's LSE, kept
    where q - kv <= window_bwd, no renormalization; D from the forward's output)."""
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
    return out, ds @ k * scale, ds.transpose(-1, -2) @ q * scale, dv


class LayerWindowTests(unittest.TestCase):
    def cfg(self, ws_short, ws_long, ws_paired, ws_short_bwd):
        return types.SimpleNamespace(ws_short=ws_short, ws_long=ws_long, ws_paired=ws_paired, ws_short_bwd=ws_short_bwd)

    def test_the_forward_reads_its_windows_from_layer_windows(self):
        src = module_source("track_1_short/model/gpt.py")
        self.assertIn("bm_sizes, bm_sizes_bwd = layer_windows(schedule_cfg, self.training, self.num_layers)", src)
        self.assertEqual(src.count("ws_long_bwd = 640 if ws_long==896 else 1024"), 1)  # one copy of the rule

    def test_the_records_rules(self):
        lw = load_layer_windows()
        fw, bw = lw(self.cfg(384, 896, 256, 256), True, 11)
        # long layers 3, 10: 896 forward, 640 backward; short: 384 / min(256, 256); paired 0, 2, 5: 256 both ways
        self.assertEqual(fw, [256, 384, 256, 896, 384, 256, 384, 384, 384, 384, 896])
        self.assertEqual(bw, [256, 256, 256, 640, 256, 256, 256, 256, 256, 256, 640])
        fw, bw = lw(self.cfg(640, 1408, 256, 384), True, 11)
        self.assertEqual((fw[1], bw[1], fw[3], bw[3]), (640, 256, 1408, 1024))
        fw, bw = lw(self.cfg(640, 1408, 256, 384), False, 11)  # validation: exact everywhere
        self.assertEqual(fw, bw)
        fw, bw = lw(self.cfg(128, 384, 128, 128), True, 11)  # stage 0: nothing narrower
        self.assertEqual(fw, bw)


class FlexMaskTests(unittest.TestCase):
    T, H, D = 512, 2, 16

    def inputs(self, seed=0, T=None):
        T = T or self.T
        g = torch.Generator().manual_seed(seed)
        q, k, v = (torch.randn(1, self.H, T, self.D, generator=g, dtype=torch.float64) for _ in range(3))
        grad_out = torch.randn(1, self.H, T, self.D, generator=g, dtype=torch.float64)
        return q, k, v, grad_out

    def seqlens(self, T, cuts):
        return torch.tensor([0, *cuts] + [T] * 4, dtype=torch.int32)

    def run_flex(self, mask, live, q, k, v, grad_out):
        from torch.nn.attention.flex_attention import flex_attention
        q, k, v = (t.clone().requires_grad_(True) for t in (q, k, v))
        out = flex_attention(q, k, v, block_mask=mask, scale=self.D ** -0.5)
        for window in live:
            window.enter_backward()
        out.backward(grad_out)
        return out.detach(), q.grad, k.grad, v.grad

    def test_a_narrower_backward_is_the_truncated_estimator(self):
        seqlens = self.seqlens(self.T, (150, 400))
        doc = pattn.document_ids_from_seqlens(seqlens, self.T)
        q, k, v, grad_out = self.inputs()
        (mask,), live = pattn.build_layer_masks(seqlens, self.T, [300], [130], (0,), ())
        self.assertEqual(len(live), 1)
        got = self.run_flex(mask, live, q, k, v, grad_out)
        want = reference_attention(q[0], k[0], v[0], doc, 300, 130, self.D ** -0.5, grad_out[0])
        for name, g, w in zip(("out", "dq", "dk", "dv"), got, want):
            torch.testing.assert_close(g[0], w, rtol=1e-9, atol=1e-9, msg=name)

    def test_equal_windows_are_exact_and_build_no_live_window(self):
        seqlens = self.seqlens(self.T, (150, 400))
        doc = pattn.document_ids_from_seqlens(seqlens, self.T)
        q, k, v, grad_out = self.inputs(1)
        (mask,), live = pattn.build_layer_masks(seqlens, self.T, [300], [300], (0,), ())
        self.assertEqual(live, [])
        got = self.run_flex(mask, live, q, k, v, grad_out)
        want = reference_attention(q[0], k[0], v[0], doc, 300, 300, self.D ** -0.5, grad_out[0])
        for name, g, w in zip(("out", "dq", "dk", "dv"), got, want):
            torch.testing.assert_close(g[0], w, rtol=1e-9, atol=1e-9, msg=name)

    def test_paired_layers_attend_in_doubled_positions(self):
        """A paired layer's mask is the document-causal window over 2T positions, both halves of a token in its
        document: the same mask as one built from repeat_interleave(2) document ids."""
        T = 256
        seqlens = self.seqlens(T, (70, 190))
        q, k, v, grad_out = self.inputs(2, T=2 * T)
        masks, live = pattn.build_layer_masks(seqlens, T, [0, 200], [0, 200], (1,), (1,))
        self.assertIsNone(masks[0])
        self.assertEqual(live, [])
        doc2 = pattn.document_ids_from_seqlens(seqlens, T).repeat_interleave(2)
        got = self.run_flex(masks[1], live, q, k, v, grad_out)
        want = reference_attention(q[0], k[0], v[0], doc2, 200, 200, self.D ** -0.5, grad_out[0])
        for name, g, w in zip(("out", "dq", "dk", "dv"), got, want):
            torch.testing.assert_close(g[0], w, rtol=1e-9, atol=1e-9, msg=name)

    def test_layers_share_masks_by_window_and_kind(self):
        seqlens = self.seqlens(1024, (300, 700))
        windows = [256, 384, 256, 896, 384, 256, 384, 384, 384, 384, 896]
        windows_bwd = [256, 256, 256, 640, 256, 256, 256, 256, 256, 256, 640]
        attn, paired = (0, 1, 2, 3, 5, 8, 10), (0, 2, 5)
        masks, live = pattn.build_layer_masks(seqlens, 1024, windows, windows_bwd, attn, paired)
        self.assertTrue(all(masks[i] is None for i in (4, 6, 7, 9)))
        self.assertIs(masks[0], masks[2])
        self.assertIs(masks[0], masks[5])
        self.assertIs(masks[1], masks[8])
        self.assertIs(masks[3], masks[10])
        self.assertEqual(len({id(masks[i]) for i in attn}), 3)  # paired, short, long
        self.assertEqual(sorted((w.forward_tokens, w.backward_tokens) for w in live), [(384, 256), (896, 640)])
        for window in live:
            window.enter_backward()
            self.assertEqual(int(window.tokens), window.backward_tokens)
            self.assertEqual(window.tokens._version, 0)  # autograd saved it: its version must not move

    def test_a_wider_backward_is_refused(self):
        with self.assertRaises(AssertionError):
            pattn.build_layer_masks(self.seqlens(512, (100,)), 512, [128], [256], (0,), ())

    def test_start_up_check_passes_on_the_eager_kernel(self):
        self.assertIsNone(pattn.check_truncated_backward(torch.device("cpu"), compile=False, tokens=512))

    def test_start_up_check_rejects_an_exact_backward(self):
        with patch.object(pattn.LiveWindow, "enter_backward", lambda self: None):
            problem = pattn.check_truncated_backward(torch.device("cpu"), compile=False, tokens=512)
        self.assertIn("differs from the truncated reference", problem)

    def test_the_model_attends_through_the_mask_under_portable(self):
        src = module_source("track_1_short/model/attention.py")
        self.assertIn("if PORTABLE:\n            # The same document-causal windows", src)
        self.assertIn("block_mask=attn_args.block_mask, scale=yarn.attn_scale", src)
        self.assertIn("    from kernels import get_kernel\n", src)  # FA3's loader is never imported under PORTABLE


# ---------------------------------------------------------------------------------------------------------------------
# Data: the record's 8 rank slices per step, each cut into microbatches


def write_shard(path: Path, tokens: np.ndarray):
    header = np.zeros(256, dtype=np.int32)
    header[:3] = (20240520, 1, tokens.size)
    with path.open("wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())


class DataTests(unittest.TestCase):
    def test_microbatches_by_stage(self):
        rank_tokens = [s.batch_size // rtx.VIRTUAL_WORLD for s in TRAINING_STAGES]
        self.assertEqual(rank_tokens, [16384, 32768, 49152, 40960, 16384])
        counts = [rtx.microbatches_per_rank(t) for t in rank_tokens]
        self.assertEqual(counts, [1, 2, 2, 2, 1])
        self.assertEqual([t // n for t, n in zip(rank_tokens, counts)], [16384, 16384, 24576, 20480, 16384])

    def test_stratified_chunks_are_the_microbatches(self):
        """The record's stratified softmax cuts a rank's rows into two equal chunks (stage 2c: 24576, taper: 20480):
        on those stages each port microbatch is exactly one chunk (portable/sampled.py asserts it per step)."""
        src = module_source("track_1_short/stratified_softmax.py")
        self.assertIn("CHUNK_ROWS = 24576", src)
        for tokens in (49152, 40960):
            self.assertEqual(rtx.microbatches_per_rank(tokens), 2)

    def test_rank_slices_and_their_cuts_on_a_synthetic_shard(self):
        stub = types.ModuleType("track_1_short.ngram_table")
        # Distinct ids for bigram (first T) and trigram (last T) halves, so a wrong half slice shows.
        stub.ngram_row_ids = lambda x: torch.cat([x.to(torch.int32), -x.to(torch.int32)])
        pinned = types.ModuleType("track_1_short.perf.pinned_batches")
        pinned.PinnedBatchStaging = object

        class Staging:
            def upload(self, *tensors):
                return tensors
        rng = np.random.default_rng(0)
        tokens = rng.integers(1, 50000, size=400_000)
        tokens[rng.choice(tokens.size, size=900, replace=False)] = 50256  # BOS
        tokens[0] = 50256
        names = ("track_1_short.data", "track_1_short.portable.data")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, patch.dict(
                sys.modules, {"track_1_short.ngram_table": stub, "track_1_short.perf.pinned_batches": pinned}):
            for name in names:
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
            loader = pdata.RankSliceLoader(str(Path(folder) / "train_*.bin"))
            batch_size, n = 8 * 4096, 2
            for _ in range(3):
                slices = loader.next_step(batch_size, 896)
                self.assertEqual([s.rank for s in slices], list(range(8)))
                for s in slices:
                    T = s.inputs.numel()
                    self.assertEqual(T, 4096)
                    self.assertEqual(int(s.cum_lengths[-1]), T)
                    torch.testing.assert_close(s.ngram_ids, torch.cat([s.inputs.int(), -s.inputs.int()]))
                    mbs = s.microbatches(n, Staging())
                    self.assertEqual(len(mbs), n)
                    self.assertTrue(torch.equal(torch.cat([m.inputs for m in mbs]), s.inputs.int()))
                    self.assertTrue(torch.equal(torch.cat([m.targets for m in mbs]), s.targets))
                    for i, mb in enumerate(mbs):
                        inputs, cu, ids = mb.inputs, mb.cum_seqlens, mb.ngram_ids
                        self.assertTrue(torch.equal(ids, torch.cat([inputs, -inputs])))
                        self.assertEqual(int(cu[0]), 0)
                        self.assertTrue(bool((cu[1:] >= cu[:-1]).all()))
                        self.assertEqual(int(cu[-1]), T // n)
                        # every boundary of the slice inside this microbatch is kept, plus the cut
                        lo, hi = i * T // n, (i + 1) * T // n
                        inner = {int(b) - lo for b in s.cum_lengths if lo < int(b) < hi}
                        self.assertTrue(inner <= {int(b) for b in cu})
            for name in names:
                sys.modules.pop(name, None)

    def test_cut_boundaries(self):
        ns = exec_function("track_1_short/portable/data.py", "cut_boundaries", {"torch": torch})
        cum = torch.tensor([100, 300, 500, 1024])
        self.assertEqual(ns["cut_boundaries"](cum, 0, 512).tolist(), [100, 300, 500, 512])
        self.assertEqual(ns["cut_boundaries"](cum, 512, 1024).tolist(), [512])
        self.assertEqual(ns["cut_boundaries"](torch.tensor([512, 1024]), 0, 512).tolist(), [512])


# ---------------------------------------------------------------------------------------------------------------------
# The MoE start-up check and its torch / cuBLAS fallbacks (perf/kernels/moe_mlp.py)


def fake_moe_kernels(broken_mm_dtype=None):
    """moe_mlp.py's kernels as their docstrings define them, in torch (CPU). broken_mm_dtype: grouped_mm returns NaN
    for that A dtype unless it is in MM_TORCH_FALLBACK."""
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
        impl = kernel_checks.moe_kernel_report
        with patch.dict(sys.modules, {"track_1_short.perf.kernels.moe_mlp": fake}):
            with patch.object(kernel_checks, "moe_kernel_report",
                              lambda dim=512: impl(experts=4, hidden=256, dim=dim, tokens=1024, device="cpu")):
                problem = kernel_checks.check_moe_kernels(lambda message, console=False: lines.append(message), dim=256)
        return problem, lines

    def test_the_references_accept_correct_kernels(self):
        problem, lines = self.run_check(fake_moe_kernels())
        self.assertIsNone(problem, lines)
        self.assertEqual(len(lines), 10)
        self.assertTrue(all(" ok " in line for line in lines), lines)

    def test_a_nan_grouped_gemm_moves_to_cublas_and_passes(self):
        fake = fake_moe_kernels(broken_mm_dtype=torch.float8_e5m2)
        problem, lines = self.run_check(fake)
        self.assertIsNone(problem, lines)
        self.assertEqual(fake.MM_TORCH_FALLBACK, {torch.float8_e5m2})
        self.assertTrue(any(line.startswith("[moe-check] mm_backward_e5m2(cublas) ok") for line in lines), lines)

    def test_a_broken_lrs_backward_moves_to_torch(self):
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
        self.assertTrue(any(l.startswith("[moe-check] lrs_backward(torch) ok") for l in lines), lines)

    def test_a_broken_kernel_without_fallback_is_reported(self):
        fake = fake_moe_kernels()
        good = fake.dx_combine
        fake.dx_combine = lambda *a: good(*a) * 2
        problem, _ = self.run_check(fake)
        self.assertIn("dx_combine", problem)

    def test_the_cublas_fallback_is_the_grouped_gemm(self):
        ns = exec_function("track_1_short/perf/kernels/moe_mlp.py", "_grouped_mm_scaled", {"torch": torch, "BLOCK_M": 128})
        g = torch.Generator().manual_seed(3)
        E, N, K = 3, 32, 64
        tile_expert = torch.tensor([0, 0, 2, 2, 2, 1, 2], dtype=torch.int32)
        a = (torch.randn(128 * 7, K, generator=g) * 4).to(torch.float8_e5m2)
        b = (torch.randn(E * N, K, generator=g) * 4).to(torch.float8_e4m3fn)
        dequant, dq2 = torch.tensor([0.5, 0.25, 2.0]), torch.tensor([0.125])
        try:
            out = ns["_grouped_mm_scaled"](a, b, tile_expert, dequant, dq2, N)
        except RuntimeError as error:  # torch._scaled_mm has no CPU kernel in some builds
            self.skipTest(f"no CPU _scaled_mm: {error}")
        rows = tile_expert.long().repeat_interleave(128)
        want = torch.stack([a.float()[r] @ b[rows[r] * N:(rows[r] + 1) * N].float().T for r in range(a.shape[0])])
        torch.testing.assert_close(out.float(), want * (dequant[rows][:, None] * dq2), rtol=1e-2, atol=1e-2)

    def test_the_grouped_lrs_kernel_has_pointer_io_on_sm120(self):
        """The port's SM120 fix (pr422 669e5d4) carried to #461: every epilogue store and the backward's aux load go
        through the pointer path when shared memory is below H100 class; the record's descriptor path otherwise."""
        tree = ast.parse(module_source("track_1_short/perf/kernels/moe_mlp.py"))
        kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "grouped_lrs_kernel")
        calls = [n for n in ast.walk(kernel) if isinstance(n, ast.Call)]
        stores = [n for n in calls if getattr(n.func, "id", None) == "_lrs_store"]
        self.assertEqual(len(stores), 4)
        self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr == "store" for n in calls))
        src = module_source("track_1_short/perf/kernels/moe_mlp.py")
        self.assertIn("f8, f8_t, f8 if forward else aux, POINTER_IO=_pointer_io(a_f8.device)", src)
        self.assertIn("    if forward in LRS_TORCH_FALLBACK:\n        return _grouped_lrs_torch(", src)
        self.assertIn("    if a_f8.dtype in MM_TORCH_FALLBACK:\n        return _grouped_mm_scaled(", src)

    def test_routed_dx_on_sm120_fits_checks_and_falls_back(self):
        """5090 smoke failure 2026-12-31: #461's routed_dx asserted the record's per-rank token counts, which the
        port's 4096-token check and 24576 / 20480-token microbatches are not. On small-shared-memory cards the fused
        dot_dx shortens its pipeline until it fits, is checked once per shape against the unfused reference, and a
        shape that fails runs the reference."""
        class OutOfResources(Exception):
            pass

        calls = []
        ref = torch.ones(24576, 512)

        def run(wrong):
            def dot_dx(a, b, tile, scale, ds, src, dl, r, cfg):
                calls.append(cfg[-1])
                if cfg[-1] > 2:
                    raise OutOfResources()
                return ref * (2.0 if wrong else 1.0)
            ns = exec_function("track_1_short/perf/kernels/moe_mlp.py", "_routed_portable", {
                "torch": torch, "os": types.SimpleNamespace(write=lambda fd, b: None), "OutOfResources": OutOfResources,
                "dot_dx": dot_dx, "_dot_cfg": (128, 128, 128, 264, 2, 0, 0, 8, 3), "ROUTED_TORCH_FALLBACK": set(),
                "_routed_portable_stages": {}})
            a = torch.zeros(24576 + 1024, 1024)
            dl = torch.zeros(24576, 8, dtype=torch.bfloat16)
            r = torch.zeros(8, 512)
            first = ns["_routed_portable"](a, None, None, None, None, None, dl, r, lambda: ref)
            second = ns["_routed_portable"](a, None, None, None, None, None, dl, r, lambda: ref)
            return ns, first, second

        ns, first, second = run(wrong=False)
        self.assertEqual(calls, [3, 2, 2])  # fit once, then reuse the fitted pipeline depth
        self.assertEqual(ns["_routed_portable_stages"], {(24576, 512, 25600, None): 2})
        self.assertFalse(ns["ROUTED_TORCH_FALLBACK"])
        calls.clear()
        ns, first, second = run(wrong=True)
        self.assertEqual(calls, [3, 2])  # the wrong fused result is never used again
        self.assertTrue(torch.equal(first, ref) and torch.equal(second, ref))
        self.assertEqual(ns["ROUTED_TORCH_FALLBACK"], {(24576, 512, 25600, None)})
        src = module_source("track_1_short/perf/kernels/moe_mlp.py")
        self.assertIn("    if _pointer_io(a.device):\n        return _routed_portable(", src)
        self.assertIn("ROUTED_TORCH_FALLBACK", module_source("train_gpt_rtx.py"))


class NgramEventTests(unittest.TestCase):
    def test_adam_event_runs_and_clears_the_rows_it_read(self):
        """5090 smoke failure 2026-12-31: index_fill_(): Expected dtype int64 for index, at the first n-gram Adam
        event. Runs LocalNgramTable.adam_update on CPU with the record's kernel replaced by a recorder."""
        seen = {}

        def merge_adam_rows_(table, sq, last, betas, own_grad, rows, *rest, **kw):
            seen.update(rows=rows.clone(), grad=own_grad.clone(), kw=kw)

        ns = {"torch": torch, "Tensor": torch.Tensor, "nn": torch.nn, "dataclass": __import__("dataclasses").dataclass,
              "GRAD_ACCUM_DTYPE": torch.float16, "NGRAM_ADAM_BETA2": 0.99, "NGRAM_DIM": 8, "NGRAM_VOCAB_SIZE": 64,
              "ngram_step_schedule": lambda step, s, t: (1.0, 1.0, 0.99, 0.0, 0.0), "AnvilAndAdam": object,
              "merge_adam_rows_": merge_adam_rows_, "GRAD_DTYPE": torch.float16, "VIRTUAL_WORLD": 8}
        tree = ast.parse(module_source("track_1_short/portable/tables.py"))
        tree.body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
        exec(compile(tree, "tables.py", "exec"), ns)
        cls = ns["LocalNgramTable"]
        t = cls.__new__(cls)
        t.scheduled_iters, t.total_steps = 10, 12
        t.grad = torch.zeros(64, 8, dtype=torch.float16)
        t.grad[[3, 17]] = 1.0
        t.read = torch.zeros(64, dtype=torch.bool)
        t.read[[3, 17]] = True
        t.table = t.exp_avg_sq = t.last_event = t.no_grads = t.no_rows = None
        t.beta2_history = torch.zeros(13)
        t.adam_events, t.pending_grads = 0, 1
        t.adam_update(0, 0.1, 0.0, 1e-8)
        self.assertEqual(seen["rows"].dtype, torch.int32)
        self.assertEqual(seen["rows"].tolist(), [3, 17])
        self.assertTrue(bool((seen["grad"] == 1).all()))
        self.assertEqual(float(t.grad.abs().sum()), 0.0)
        self.assertFalse(bool(t.read.any()))
        self.assertEqual(seen["kw"]["grad_mul"], 1 / 8)


class KernelPatchTests(unittest.TestCase):
    def test_mlp_epilogues_use_the_store_helper(self):
        tree = ast.parse(module_source("track_1_short/perf/kernels/mlp.py"))
        kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "linear_relu_square_kernel")
        calls = [n for n in ast.walk(kernel) if isinstance(n, ast.Call)]
        stores = [n for n in calls if getattr(n.func, "id", None) == "_store_mlp_tile"]
        self.assertEqual(len(stores), 12)
        self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr == "store" for n in calls))
        routes = [n.value for n in ast.walk(tree) if isinstance(n, ast.keyword) and n.arg == "POINTER_STORES"]
        self.assertEqual([ast.unparse(r) for r in routes], ["BLOCK_SIZE_N == 128"])
        self.assertNotIn("<<<<<<<", module_source("track_1_short/perf/kernels/mlp.py"))

    def test_h100_tiled_optimizer_kernels_fit_their_pipeline_depth(self):
        tree = ast.parse(module_source("track_1_short/perf/kernels/anvil_opt.py"))
        launches, fitted = [], []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
                launches.append(ast.unparse(node.func.value))
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_launch_fitting":
                fitted += [ast.unparse(c.func.value) for c in ast.walk(node.args[2])
                           if isinstance(c, ast.Call) and isinstance(c.func, ast.Subscript)]
        self.assertEqual(sorted(set(launches) - set(fitted)), ["_pre_kernel"])  # elementwise, no shared memory
        self.assertNotIn("<<<<<<<", module_source("track_1_short/perf/kernels/anvil_opt.py"))


# ---------------------------------------------------------------------------------------------------------------------
# The trainer's wiring (read as source: it imports the GPU kernels)


class TrainerWiringTests(unittest.TestCase):
    def step_body(self):
        tree = ast.parse(TRAINER)
        trainer = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Trainer")
        return ast.unparse(next(m for m in trainer.body if isinstance(m, ast.FunctionDef) and m.name == "train_step"))

    def test_train_step_order(self):
        body = self.step_body()
        order = ["layer_windows(tm.get_forward_args(), True, um.num_layers)",
                 "self.sampled.build_rank(step, rank_slice.rank", "rank_slice.microbatches(n, self.staging)",
                 "build_layer_masks(batch.cum_seqlens", "self.sampled.microbatch(step, m, n, um.lm_head_f8_col)",
                 "window_masks=masks", "window.enter_backward()", "loss.backward()",
                 "self.ngram.accumulate_grad(batch.ngram_ids, sink.grad, um.ngram_sign_pool, um.ng_norm_map[batch.inputs])",
                 "self.grads.collect()", "self.grads.release(do_adam)", "tm.step_optimizers(step, tables, frozenset())",
                 "um.quantize_attn_fp8()", "um.build_moe_cols()", "um.quantize_mlp_fp8(refresh_lm=do_adam)"]
        positions = [body.find(item) for item in order]
        self.assertTrue(all(p >= 0 for p in positions), dict(zip(order, positions)))
        self.assertEqual(positions, sorted(positions))

    def test_setup_and_trials(self):
        for text in ("inplace_grads = {uncompiled.moe_bank: uncompiled.moe_bank_grad}",
                     "inplace_grads[uncompiled.mlp_bank] = uncompiled.mlp_bank_grad",
                     "moe_publish=publish_moe", "uncompiled.quantize_moe_local()", "return uncompiled.gather_moe_f8()",
                     "prime_grouped_stage_cache(MOE_EXPERTS, MOE_TOPK, g3_k=model.lm_head.in_features)",
                     "problem = check_moe_kernels(print0, dim=model.lm_head.in_features)",
                     "sampled_head.init(device, 0)", "cplm.cplm_init(ALL_CANDIDATE_COUNTS)",
                     "cplm.check_stratified_cplm_lut_matches_torch()", "check_truncated_backward(device)",
                     "model.ngram_cache = ngram.table", "training_manager.optimizer.monitor.step = step",
                     "settings = json.loads(os.environ[\"SCREEN_SETTINGS\"])",
                     "screening.should_run_trial(study, device)", "torch.set_rng_state(cpu_rng)",
                     "screening.apply_rates(training_manager, rates, study)",
                     "uncompiled.ngram_sign_pool.copy_(tmp.ngram_sign_pool)",
                     "screening.record(study, os.environ[\"SCREEN_SERIES\"], rates, run_seed, schedule",
                     "training_manager.optimizer.land_bf16_replicas()", "tail_averages.ship()",
                     "canon_mask_builder.release(model.canon_mask)", "canon_mask_builder.poll_upload(model.canon_mask)",
                     "uncompiled.cplm_diag.zero_()", "layer_windows(cfg, False, uncompiled.num_layers)"):
            self.assertIn(text, TRAINER)
        # at init, in every trial's reset, and in RTX_STEP_BENCH's copy of that reset (analysis/fp8-overhead-466)
        self.assertEqual(TRAINER.count("quantize_moe_full()"), 3)
        self.assertIn('f"step:{step}/{total_steps} val_loss:{val_loss.item():.7f} train_time:', TRAINER)
        self.assertIn('f"final_val_loss={val_loss.item():.6f} training_time_ms={training_time_ms:.0f} "', TRAINER)
        # The record's per-trial re-initialization uses the same model as the trainer.
        self.assertIn("MODEL_KW = dict(vocab_size=50257, num_layers=11, num_heads=4, head_dim=128, model_dim=512)", TRAINER)
        record = module_source("train_gpt.py")
        self.assertIn("vocab_size=50257, num_layers=11, num_heads=4, head_dim=128, model_dim=512,", record)

    def test_local_tables_speak_the_optimizers_sparse_protocol(self):
        anvil = ast.parse(module_source("track_1_short/optim/anvil.py"))
        protocol = next(n for n in anvil.body if isinstance(n, ast.ClassDef) and n.name == "SparseUpdate")
        wanted = {m.name for m in protocol.body if isinstance(m, ast.FunctionDef)}
        tables = ast.parse(module_source("track_1_short/portable/tables.py"))
        event = next(n for n in tables.body if isinstance(n, ast.ClassDef) and n.name == "LocalTableEvent")
        self.assertEqual(wanted, {m.name for m in event.body if isinstance(m, ast.FunctionDef)})
        self.assertIn("merge_adam_rows_(", module_source("track_1_short/portable/tables.py"))

    def test_portable_switches(self):
        self.assertIn("NGRAM_VOCAB_SIZE //= ", module_source("track_1_short/ngram_table.py"))
        self.assertIn("CPLM_EVAL_SLAB_ROWS = portable_config.EVAL_CE_SLAB_ROWS", module_source("track_1_short/model/gpt.py"))

    def test_schedule_is_the_records(self):
        s = schedule()
        self.assertEqual(s.total_steps, 1495)
        self.assertEqual(s.boundaries, [(0, 416), (416, 883), (883, 1439), (1439, 1475), (1475, 1495)])


# ---------------------------------------------------------------------------------------------------------------------
# run_rtx.sh


@unittest.skipUnless(BASH and Path(BASH).exists(), "Bash required")
class LauncherTests(unittest.TestCase):
    def launch(self, **overrides):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "run_rtx.sh").write_bytes((ROOT / "run_rtx.sh").read_bytes())
            hook = root / "hook.sh"
            hook.write_text('git() { echo abc1234; }\n'
                            'torchrun() { echo "FAKE settings=$SCREEN_SETTINGS out=$TRACK1_OUTPUT_DIR '
                            'iters=$NUM_SCHEDULED_ITERATIONS polar=$POLAR_MODE dir=${POLAR_SWITCH_DIR:-unset}"; return "${TEST_TRAIN_EXIT:-0}"; }\n',
                            encoding="utf-8")
            env = {k: v for k, v in os.environ.items() if not k.startswith(("RTX_", "SCREEN_", "TRACK1_"))}
            env.update(BASH_ENV=hook.as_posix(), TRAIN_SEED="500")
            env.pop("NUM_SCHEDULED_ITERATIONS", None)
            env.update(overrides)
            result = subprocess.run([BASH, "run_rtx.sh"], cwd=root, env=env, capture_output=True, text=True, timeout=30)
            consoles = list((root / "logs").glob("*/console.txt"))
            return result, consoles

    def test_default_is_one_trial_at_the_run_seed(self):
        result, consoles = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('settings=[{"name": "base_s500", "seed": 500, "gains": [0.25, 1]}]', result.stdout)
        self.assertIn("iters=1423 polar=ps3_64_moe", result.stdout)  # #466: 1,423 scheduled
        self.assertEqual(len(consoles), 1)

    def test_seeds_become_trials_after_one_warmup(self):
        result, _ = self.launch(RTX_SEEDS="1400 1401", RTX_LABEL="idea1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('settings=[{"name": "idea1_s1400", "seed": 1400, "gains": [0.25, 1]},'
                      '{"name": "idea1_s1401", "seed": 1401, "gains": [0.25, 1]}]', result.stdout)
        self.assertIn("rtx461-idea1-", result.stdout)

    def test_polar_switch_is_found_in_home_opt(self):
        """5090 smoke failure 2026-12-31: No module named 'polar_switch' (the cluster has it at ~/opt/polar-switch,
        the record's image at /opt/polar-switch)."""
        with tempfile.TemporaryDirectory() as home:
            (Path(home) / "opt" / "polar-switch").mkdir(parents=True)
            result, _ = self.launch(HOME=home)
            self.assertEqual(result.returncode, 0, result.stderr)
            if not Path("/opt/polar-switch").is_dir():
                self.assertIn(f"{Path(home).name}/opt/polar-switch\n", result.stdout)  # Git Bash spells HOME as /tmp/...
            result, _ = self.launch(HOME=home, POLAR_SWITCH_DIR="/x/ps")
            self.assertIn("dir=/x/ps", result.stdout)
        src = module_source("track_1_short/perf/kernels/ozl_polar.py")
        self.assertIn('polar_dir = os.environ.get("POLAR_SWITCH_DIR", "/opt/polar-switch")', src)

    def test_training_failure_is_the_exit_code(self):
        result, _ = self.launch(TEST_TRAIN_EXIT="7")
        self.assertEqual(result.returncode, 7)


if __name__ == "__main__":
    unittest.main()
