"""CPU checks of tools/bench_stratified_ce.py (the GPU microbenchmark): it imports without a GPU, its host-side set
handling matches the stratified builder the trainer uses, and its table arithmetic. The timings need the 5090."""
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PORTABLE", "1")


def load_bench():
    spec = importlib.util.spec_from_file_location("bench_stratified_ce", ROOT / "tools/bench_stratified_ce.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)  # top level is stdlib only
    return bench


class BenchTests(unittest.TestCase):
    def test_table_sums_per_microbatch_and_per_step(self):
        bench = load_bench()
        row = dict(gather=0.1, upload=0.2, fwd_gemm=0.3, ce=0.4, dx_gemm=0.5, dw=0.6, host=0.7)
        lines = bench.format_table({"A": row}, [("A", "test")])
        self.assertEqual(len(lines), 2)
        cells = lines[1].split()
        self.assertAlmostEqual(float(cells[-3]), 0.1 + 0.3 + 0.4 + 0.5 + 0.6)   # GPU sum (no upload, no host)
        self.assertAlmostEqual(float(cells[-2]), 2.8)                           # + upload + host
        self.assertAlmostEqual(float(cells[-1]), 2.8 * 24, places=1)            # x24 microbatches per step
        self.assertEqual(bench.MEASURED_MS_PER_STEP / 24, 37.7 / 24)

    def test_the_host_sets_the_benchmark_builds(self):
        """As the benchmark builds them: one step of 24 microbatches through the 8 virtual ranks, each set 6144 exact
        (incl. <copy>) + 2048 weighted tail columns, the split D times on."""
        stub = types.ModuleType("track_1_short.perf.kernels.transpose")
        stub.transpose_copy = lambda src, dst: dst.copy_(src.T)
        with patch.dict(sys.modules, {"track_1_short.perf.kernels.transpose": stub}):
            for name in ("track_1_short.sampled_softmax", "track_1_short.portable.stratified_softmax"):
                sys.modules.pop(name, None)
            from track_1_short.portable.stratified_softmax import PortableStratified
            from track_1_short.config import COPY_TOKEN_ID
        bench = load_bench()
        rng = np.random.default_rng(0)
        tokens = np.minimum(rng.zipf(1.3, size=bench.PER_STEP * bench.ROWS + 1) - 1, 50256).astype(np.int64)
        step = [tokens[1 + m * bench.ROWS:1 + (m + 1) * bench.ROWS] for m in range(bench.PER_STEP)]
        mapped = PortableStratified([24576] * 2, [3 * bench.ROWS] * 2, bench.VOCAB, bench.ROWS)
        mapped.start_step(0, step, None, sampled=True)
        for m in range(bench.PER_STEP):
            cand, tpos, ppos, logw = mapped.next_set(0, step[m])
            self.assertEqual(cand.shape, (8192,))
            self.assertEqual((int((logw == 0).sum()), int((logw != 0).sum())), (6144, 2048))
            self.assertIn(COPY_TOKEN_ID, cand[logw == 0])
            self.assertIsNone(ppos)
        self.assertEqual(mapped.served, 24)


if __name__ == "__main__":
    unittest.main()
