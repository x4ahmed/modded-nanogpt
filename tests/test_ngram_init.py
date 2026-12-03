"""CPU tests of experiment/ngram-init (track_1_short/portable/ngram_init.py).

Covered: the init's row and sign hashes are the record's (ngram_row_ids, the embedding kernel's sign
formula); the filled rows equal an fp64 reference, blocked or not; untouched rows stay zero; row * sign
gives back the shrunk mean next-token vector (what the forward reads); the end-to-end build from a shard
file; knob defaults (off) and parsing; the smoke gate keeps the knobs through its RTX_* wipe; the trainer
only adds guarded lines to the baseline's.
"""
import contextlib
import importlib
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINE_COMMIT = "5be1ba0ca09293a007997cdce51c036bca3e89ae"
KNOBS = ("RTX_NGRAM_INIT_SCALE", "RTX_NGRAM_INIT_TOKENS", "RTX_NGRAM_INIT_SHRINK")
INT32 = 1 << 32


class _KernelStubs(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Triton and the GPU kernel modules as empty mocks, so the trainer's modules import on a CPU-only torch."""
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
def fresh_track_modules(**env):
    """Fresh imports of track_1_short under PORTABLE=1 and exactly the knobs in env, GPU kernels stubbed;
    every module and environment entry is restored on exit."""
    finder = _KernelStubs()
    ours = lambda n: n.split(".")[0] in ("track_1_short", "triton")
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


def wrap32(v: int) -> int:
    """Python int -> the int32 two's-complement value (what int32 products wrap to)."""
    v %= INT32
    return v - INT32 if v >= 1 << 31 else v


def reference_fill(n_rows, dim, rows, signs, targets, pool, vectors, scale, shrink):
    """fp64 loop: row[r] = scale * sum pool[s] * vectors[y] / (c_r + shrink); untouched rows zero."""
    acc = np.zeros((n_rows, dim))
    count = np.zeros(n_rows)
    for r, s, y in zip(rows.tolist(), signs.tolist(), targets.tolist()):
        acc[r] += pool[s].double().numpy() * vectors[y].double().numpy()
        count[r] += 1
    out = np.zeros((n_rows, dim))
    hit = count > 0
    out[hit] = scale * acc[hit] / (count[hit] + shrink)[:, None]
    return torch.from_numpy(out), torch.from_numpy(count)


def random_case(seed=0, n_rows=37, dim=8, entries=600, pool_rows=16, vocab=23):
    g = torch.Generator().manual_seed(seed)
    rows = torch.randint(0, n_rows - 3, (entries,), generator=g, dtype=torch.int32)  # 3 rows never hit
    signs = torch.randint(0, pool_rows, (entries,), generator=g, dtype=torch.int32)
    targets = torch.randint(0, vocab, (entries,), generator=g, dtype=torch.int32)
    pool = torch.randn(pool_rows, dim, generator=g).sign()
    vectors = torch.randn(vocab, dim, generator=g)
    return n_rows, dim, rows, signs, targets, pool, vectors


class HashTests(unittest.TestCase):
    def test_rows_match_the_records_hash(self):
        with fresh_track_modules():
            from track_1_short.ngram_table import NGRAM_VOCAB_SIZE, ngram_row_ids
            from track_1_short.portable.ngram_init import row_ids
            x = torch.randint(0, 50257, (4096,), generator=torch.Generator().manual_seed(1), dtype=torch.int32)
            record = ngram_row_ids(x)
            bigram, trigram = row_ids(x, NGRAM_VOCAB_SIZE)
        n = x.numel()
        # From t = 2 both channels are the record's own hash (t < 2: reserved rows / batch-start quirk).
        self.assertTrue(torch.equal(bigram[2:], record[:n][2:]))
        self.assertTrue(torch.equal(trigram[2:], record[n:][2:]))
        self.assertEqual(int(trigram[0]), int(record[n]))
        self.assertTrue((bigram >= 0).all() and (bigram < NGRAM_VOCAB_SIZE // 2).all())
        self.assertTrue((trigram >= NGRAM_VOCAB_SIZE // 2).all() and (trigram < NGRAM_VOCAB_SIZE).all())

    def test_signs_match_the_kernel_formula(self):
        with fresh_track_modules():
            from track_1_short.ngram_table import BIGRAM_SIGN_MULS as B, NGRAM_SIGN_POOL_ROWS, TRIGRAM_SIGN_MULS as T
            from track_1_short.portable.ngram_init import sign_ids
            x = torch.randint(0, 50257, (2048,), generator=torch.Generator().manual_seed(2), dtype=torch.int32)
            bigram, trigram = sign_ids(x, NGRAM_SIGN_POOL_ROWS)
        mask = NGRAM_SIGN_POOL_ROWS - 1
        xs = x.tolist()
        for t in range(len(xs)):  # perf/kernels/ngram_embed.py _sign_rows, in Python ints with int32 wrap
            want_b = (wrap32(B[1] * xs[t - 1]) ^ wrap32(B[0] * xs[t])) & mask if t >= 1 else 0
            want_t = (wrap32(T[2] * xs[t - 2]) ^ wrap32(T[1] * xs[t - 1]) ^ wrap32(T[0] * xs[t])) & mask if t >= 2 else 0
            self.assertEqual(int(bigram[t]), want_b, t)
            self.assertEqual(int(trigram[t]), want_t, t)


    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
    def test_cuda_hashes_equal_the_hosts(self):
        with fresh_track_modules():
            from track_1_short.ngram_table import NGRAM_SIGN_POOL_ROWS, NGRAM_VOCAB_SIZE
            from track_1_short.portable.ngram_init import row_ids, sign_ids
            x = torch.randint(0, 50257, (1 << 16,), generator=torch.Generator().manual_seed(12), dtype=torch.int32)
            for host, device in zip((*row_ids(x, NGRAM_VOCAB_SIZE), *sign_ids(x, NGRAM_SIGN_POOL_ROWS)),
                                    (*row_ids(x.cuda(), NGRAM_VOCAB_SIZE), *sign_ids(x.cuda(), NGRAM_SIGN_POOL_ROWS))):
                self.assertTrue(torch.equal(host, device.cpu()))


class FillTests(unittest.TestCase):
    def setUp(self):
        self._ctx = fresh_track_modules()
        self._ctx.__enter__()
        from track_1_short.portable import ngram_init
        self.ni = ngram_init

    def tearDown(self):
        self._ctx.__exit__(None, None, None)

    def test_matches_fp64_reference(self):
        n_rows, dim, rows, signs, targets, pool, vectors = random_case()
        table = torch.zeros(n_rows, dim, dtype=torch.float32)
        counts = self.ni.fill_rows(table, rows, signs, targets, pool, vectors, scale=1.7, shrink=4.0)
        want, want_counts = reference_fill(n_rows, dim, rows, signs, targets, pool, vectors, 1.7, 4.0)
        torch.testing.assert_close(table.double(), want, rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.equal(counts.double(), want_counts))

    def test_bf16_table_rounds_once(self):
        n_rows, dim, rows, signs, targets, pool, vectors = random_case(seed=3)
        table = torch.zeros(n_rows, dim, dtype=torch.bfloat16)
        self.ni.fill_rows(table, rows, signs, targets, pool.bfloat16(), vectors, scale=2.0, shrink=1.0)
        want, _ = reference_fill(n_rows, dim, rows, signs, targets, pool, vectors, 2.0, 1.0)
        torch.testing.assert_close(table.double(), want.bfloat16().double(), rtol=0, atol=0)

    def test_blocked_equals_unblocked(self):
        n_rows, dim, rows, signs, targets, pool, vectors = random_case(seed=4)
        whole = torch.zeros(n_rows, dim)
        blocked = torch.zeros(n_rows, dim)
        self.ni.fill_rows(whole, rows, signs, targets, pool, vectors, 1.0, 4.0)
        self.ni.fill_rows(blocked, rows, signs, targets, pool, vectors, 1.0, 4.0, block_rows=5, chunk=7)
        torch.testing.assert_close(blocked, whole, rtol=1e-6, atol=1e-6)

    def test_untouched_rows_stay_zero(self):
        n_rows, dim, rows, signs, targets, pool, vectors = random_case(seed=5)
        table = torch.zeros(n_rows, dim)
        counts = self.ni.fill_rows(table, rows, signs, targets, pool, vectors, 1.0, 4.0)
        self.assertTrue((table[counts == 0] == 0).all())
        self.assertGreater(int((counts == 0).sum()), 0)

    def test_forward_reads_the_shrunk_mean(self):
        # One context owns row 2 and is always followed by token 5: row * sign (the embedding kernel's
        # product) is scale * c / (c + k) * vectors[5], whatever the sign row.
        dim, c, k, scale = 6, 12, 4.0, 3.0
        pool = torch.tensor([[1.0, -1, 1, -1, 1, 1], [-1.0, -1, 1, 1, -1, 1]])
        vectors = torch.randn(9, dim, generator=torch.Generator().manual_seed(6))
        table = torch.zeros(4, dim)
        rows = torch.full((c,), 2, dtype=torch.int32)
        signs = torch.full((c,), 1, dtype=torch.int32)
        targets = torch.full((c,), 5, dtype=torch.int32)
        self.ni.fill_rows(table, rows, signs, targets, pool, vectors, scale, k)
        torch.testing.assert_close(table[2] * pool[1], scale * c / (c + k) * vectors[5])

    def test_target_vectors_unit_rms_then_centred(self):
        embed = 0.005 * torch.randn(30, 16, generator=torch.Generator().manual_seed(7))
        targets = torch.randint(0, 30, (500,), generator=torch.Generator().manual_seed(8))
        original = embed.clone()
        v = self.ni.target_vectors(embed, targets)
        self.assertTrue(torch.equal(embed, original), "target_vectors changed the embedding")
        counts = torch.bincount(targets, minlength=30).float()
        torch.testing.assert_close(counts @ v / counts.sum(), torch.zeros(16), atol=1e-5, rtol=0)
        e_hat = embed / embed.pow(2).mean(1, keepdim=True).sqrt()
        torch.testing.assert_close(v - v[0], e_hat - e_hat[0], atol=1e-5, rtol=1e-5)

    def test_end_to_end_from_a_shard(self):
        n_rows, dim, vocab, n = 64, 8, 40, 3000
        tokens = np.random.default_rng(9).integers(0, vocab, n, dtype=np.uint16)
        pool = torch.randn(16, dim, generator=torch.Generator().manual_seed(10)).sign()
        embed = torch.randn(vocab, dim, generator=torch.Generator().manual_seed(11))
        with tempfile.TemporaryDirectory() as tmp:
            header = np.zeros(256, dtype=np.int32)
            header[:3] = (20240520, 1, n)
            with open(Path(tmp) / "fineweb_train_000001.bin", "wb") as f:
                f.write(header.tobytes() + tokens.tobytes())
            table = torch.zeros(n_rows, dim)

            def plain_pread(fd, array, offset, nbytes):  # os.preadv does not exist on Windows
                os.lseek(fd, offset, os.SEEK_SET)
                data = os.read(fd, nbytes)
                array.view(np.uint8)[:len(data)] = np.frombuffer(data, dtype=np.uint8)
                return len(data)

            with patch("track_1_short.data.pread_parallel", plain_pread):
                stats = self.ni.init_table(table, pool, embed, str(Path(tmp) / "fineweb_train_*.bin"), 2000, 1.5, 4.0)
        x = torch.from_numpy(tokens[:2000].astype(np.int32))
        b_rows, t_rows = self.ni.row_ids(x, n_rows)
        b_signs, t_signs = self.ni.sign_ids(x, 16)
        y = x[1:]
        rows = torch.cat([b_rows[1:1999], t_rows[2:1999]])
        signs = torch.cat([b_signs[1:1999], t_signs[2:1999]])
        targets = torch.cat([y[1:], y[2:]])
        want, count = reference_fill(n_rows, dim, rows, signs, targets, pool, self.ni.target_vectors(embed, y), 1.5, 4.0)
        torch.testing.assert_close(table.double(), want, rtol=1e-5, atol=1e-6)
        self.assertEqual(stats["tokens"], 2000)
        self.assertEqual(stats["rows_touched"], int((count > 0).sum()))
        # The reserved last row of each channel is never filled.
        self.assertTrue((table[n_rows // 2 - 1] == 0).all() and (table[n_rows - 1] == 0).all())
        rms, nonzero = self.ni.table_rms(table, block_rows=7)
        self.assertEqual(nonzero, stats["rows_touched"])
        self.assertAlmostEqual(rms, stats["row_rms"], places=5)

    def test_zero_shrink_leaves_untouched_rows_finite(self):
        n_rows, dim, rows, signs, targets, pool, vectors = random_case(seed=12)
        table = torch.zeros(n_rows, dim)
        counts = self.ni.fill_rows(table, rows, signs, targets, pool, vectors, 1.0, 0.0, block_rows=5)
        self.assertTrue(torch.isfinite(table).all())
        self.assertTrue((table[counts == 0] == 0).all())

    def test_table_rms_matches_direct(self):
        table = torch.randn(50, 8, generator=torch.Generator().manual_seed(13)).bfloat16()
        table[[3, 17, 40]] = 0
        for dtype in (torch.float32, torch.bfloat16):  # fp32: .float() would alias the table
            before = table.to(dtype)
            rms, nonzero = self.ni.table_rms(before, block_rows=7)
            self.assertTrue(torch.equal(before, table.to(dtype)), "table_rms changed the table")
        rms, nonzero = self.ni.table_rms(table, block_rows=7)
        filled = table[table.abs().amax(1) > 0].double()
        self.assertEqual(nonzero, 47)
        self.assertAlmostEqual(rms, float(filled.pow(2).mean().sqrt()), places=5)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
    def test_cuda_build_never_copies_the_table(self):
        # Regression (first 5090 smoke, 2026-12-04): the stats made an fp32 copy of every filled row,
        # 7.55 GiB on the 5090's table, and ran out of memory. The build's extra peak must stay well
        # under one fp32 copy of the table.
        n_rows, dim, vocab, n = 1 << 18, 768, 4096, 1 << 20  # table : vocab about as on the 5090
        tokens = np.random.default_rng(14).integers(0, vocab, n, dtype=np.uint16)
        dev = torch.device("cuda")
        table = torch.zeros(n_rows, dim, dtype=torch.bfloat16, device=dev)
        pool = torch.randn(64, dim, generator=torch.Generator().manual_seed(15)).sign().bfloat16().to(dev)
        embed = torch.randn(vocab, dim, generator=torch.Generator().manual_seed(16)).bfloat16().to(dev)
        with tempfile.TemporaryDirectory() as tmp:
            header = np.zeros(256, dtype=np.int32)
            header[:3] = (20240520, 1, n)
            with open(Path(tmp) / "fineweb_train_000001.bin", "wb") as f:
                f.write(header.tobytes() + tokens.tobytes())

            def plain_pread(fd, array, offset, nbytes):
                os.lseek(fd, offset, os.SEEK_SET)
                data = os.read(fd, nbytes)
                array.view(np.uint8)[:len(data)] = np.frombuffer(data, dtype=np.uint8)
                return len(data)

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            with patch("track_1_short.data.pread_parallel", plain_pread),                     patch.object(self.ni, "BLOCK_BYTES", 1 << 25), patch.object(self.ni, "CHUNK_ENTRIES", 8192):
                stats = self.ni.init_table(table, pool, embed, str(Path(tmp) / "fineweb_train_*.bin"), n, 1.0, 4.0)
            extra = torch.cuda.max_memory_allocated() - before
        fp32_copy = n_rows * dim * 4
        self.assertGreater(stats["rows_touched"], n_rows // 2)  # most rows filled, as on the 5090
        self.assertLess(extra, fp32_copy // 2, f"build peak +{extra / 2**20:.0f} MiB")
        self.assertLess(stats["alloc_after_gib"] - stats["alloc_before_gib"], 0.05)  # cuBLAS workspace only


class KnobTests(unittest.TestCase):
    def test_defaults_are_off(self):
        with fresh_track_modules():
            from track_1_short.portable import config
            self.assertEqual((config.NGRAM_INIT_SCALE, config.NGRAM_INIT_TOKENS, config.NGRAM_INIT_SHRINK),
                             (0.0, 50_000_000, 4.0))

    def test_knobs_parse(self):
        with fresh_track_modules(RTX_NGRAM_INIT_SCALE="2.5", RTX_NGRAM_INIT_TOKENS="1000", RTX_NGRAM_INIT_SHRINK="0"):
            from track_1_short.portable import config
            from track_1_short.portable.ngram_init import proof_line
            self.assertEqual((config.NGRAM_INIT_SCALE, config.NGRAM_INIT_TOKENS, config.NGRAM_INIT_SHRINK),
                             (2.5, 1000, 0.0))
            self.assertEqual(proof_line(2.5, 1000, 0.0), "NGRAM_INIT run scale=2.5 tokens=1000 shrink=0")

    def test_negative_scale_is_rejected(self):
        with self.assertRaises(AssertionError):
            with fresh_track_modules(RTX_NGRAM_INIT_SCALE="-1"):
                importlib.import_module("track_1_short.portable.config")


class GateTests(unittest.TestCase):
    def test_gate_keeps_the_knobs_through_its_wipe(self):
        sys.path.insert(0, str(ROOT / "tests"))
        try:
            gate = importlib.import_module("check_rtx5090")
        finally:
            sys.path.remove(str(ROOT / "tests"))
        env = {"RTX_NGRAM_INIT_SCALE": "1", "RTX_NGRAM_INIT_TOKENS": "1000", "RTX_STALE_FLAG": "x"}
        with patch.dict(os.environ, env):
            kept = gate.configure(MagicMock(seed=999, val_seq_len=65536))
            self.assertEqual(kept, {"RTX_NGRAM_INIT_SCALE": "1", "RTX_NGRAM_INIT_TOKENS": "1000"})
            self.assertEqual(os.environ["RTX_NGRAM_INIT_SCALE"], "1")
            self.assertNotIn("RTX_STALE_FLAG", os.environ)
            self.assertEqual(os.environ["RTX_MAX_STEPS"], "2")


class TrainerTests(unittest.TestCase):
    def test_trainer_only_adds_guarded_lines(self):
        diff = subprocess.run(["git", "diff", "-U0", BASELINE_COMMIT, "--", "train_gpt_rtx.py"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout
        removed = [l for l in diff.splitlines() if l.startswith("-") and not l.startswith("---")]
        self.assertEqual(removed, [])
        source = (ROOT / "train_gpt_rtx.py").read_text()
        self.assertEqual(source.count("if rtx.NGRAM_INIT_SCALE > 0:"), 2)
        self.assertEqual(source.count("ngram_init.init_table("), 1)
        # The build runs after the clock starts (t0) and before the first step.
        t0 = source.index("t0 = time.perf_counter()")
        self.assertLess(t0, source.index("ngram_init.init_table("))
        self.assertLess(source.index("ngram_init.init_table("), source.index("for step in range(total_steps + 1):"))


if __name__ == "__main__":
    unittest.main()
