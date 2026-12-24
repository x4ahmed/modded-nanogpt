"""CPU coverage of tile ownership and ANVIL activation."""
import os
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FLAGS = dict(PORTABLE="1", RTX_MOE_EXPERTS="16", RTX_MOE_HIDDEN="768", RTX_MOE_FUSED_ACCUM="1")


def config(**env):
    with patch.dict(os.environ, env, clear=True):
        return runpy.run_path(str(ROOT / "track_1_short/portable/config.py"))["MOE_ANVIL"]


class SquareOptimizerTests(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(config(**FLAGS), "off")
        self.assertEqual(config(PORTABLE="0", RTX_MOE_ANVIL="t64"), "off")
        for tile in ("t64", "t128", "t64k128"):
            self.assertEqual(config(**FLAGS, RTX_MOE_ANVIL=tile), tile)
        with self.assertRaises(ValueError):
            config(**FLAGS, RTX_MOE_ANVIL="unknown")
        with self.assertRaises(ValueError):
            config(PORTABLE="1", RTX_MOE_ANVIL="t64")

    def test_lower_triangle_complete_unique_and_copy_owned(self):
        for edge in (64, 128):
            n = 768 // edge
            visited, copied = [], []
            for pid in range(n * (n + 1) // 2):
                i, j = divmod(pid, n + 1)
                row, col = (i, j) if j <= i else (n - 1 - i, n - j)
                visited.append((row, col))
                if row != col:
                    visited.append((col, row))
                if col == 0:
                    copied.append(row)
            self.assertEqual(sorted(visited), [(i, j) for i in range(n) for j in range(n)])
            self.assertEqual(sorted(copied), list(range(n)))

    def test_smoke_and_proof(self):
        from types import SimpleNamespace
        check = runpy.run_path(str(ROOT / "tests/check_rtx5090.py"))["configure"]
        pair = runpy.run_path(str(ROOT / "tools/run_pair.py"))
        with patch.dict(os.environ, FLAGS, RTX_MOE_ANVIL="t128"):
            check(SimpleNamespace(seed=999, val_seq_len=65536))
            self.assertEqual(os.environ["RTX_MOE_ANVIL"], "t128")
            self.assertEqual(pair["proof_lines"](os.environ)[-1],
                             "RTX_MOE_ANVIL mode=t128 matrices=160 edge=768")
            self.assertNotIn("RTX_MOE_ANVIL", pair["run_env"](999))
