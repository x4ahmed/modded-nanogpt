import os
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

import torch

from track_1_short.portable.canon import reference, segment_ids

ROOT = Path(__file__).resolve().parents[1]


class CanonKernelTests(unittest.TestCase):
    def test_mode_proof_and_control_isolation(self):
        runner = runpy.run_path(str(ROOT / "tools/run_pair.py"))
        config = ROOT / "track_1_short/portable/config.py"
        for mode in ("off", "reuse", "fused", "both"):
            with patch.dict(os.environ, {"PORTABLE": "1", "RTX_CANON_B_FAST": mode,
                                         "USERPROFILE": str(Path.home()), "HOME": str(Path.home())}, clear=True):
                self.assertEqual(runpy.run_path(str(config))["CANON_B_FAST"], "off")
                os.environ["RTX_CANON_B"] = "1"
                self.assertEqual(runpy.run_path(str(config))["CANON_B_FAST"], mode)
                baseline = runner["run_env"](999)
                self.assertNotIn("RTX_CANON_B_FAST", baseline)
                self.assertNotIn("RTX_CANON_B", baseline)
                proofs = runner["proof_lines"](os.environ)
                self.assertEqual(len(proofs), 2 if mode == "off" else 3)
                if mode != "off":
                    self.assertEqual(proofs[-1], "RTX_CANON_B_FAST mode=" + mode)
        with patch.dict(os.environ, PORTABLE="1", RTX_CANON_B="1", RTX_CANON_B_FAST="typo"):
            with self.assertRaises(ValueError):
                runpy.run_path(str(config))

    def test_launcher(self):
        launch = (ROOT / "tools/run_phase4_pair.sh").read_text()
        self.assertIn("--alternate-order --seeds 999 1000", launch)
        self.assertIn("--candidate-env RTX_CANON_B_FAST=both", launch)
        self.assertLess(launch.index("bench_canon_b.py"), launch.index("run_pair.py"))
        self.assertIn("f369135afcb9e1f794864d23b57ec15376379075", launch)

    def test_rolling_and_tile_adjoint(self):
        # Check the two index mappings against differentiable unblocked math.
        rng = torch.Generator().manual_seed(999)
        for t in (1, 7, 8, 31, 32, 33, 99):
            ends = [i for i in [0, 1, 6, 8, 25, 30, 32, 34, 95] if i < t] + [t, t]
            ids = segment_ids(torch.tensor(ends), t)
            x, w, dy = [torch.randn(n, 9, dtype=torch.float64, generator=rng) for n in (t, 4, t)]
            gold = reference(x.requires_grad_(), w.requires_grad_(), ids)
            gx, gw = torch.autograd.grad(gold, (x, w), dy)
            with torch.no_grad():
                y = torch.empty_like(x)
                for base in range(0, t, 8):
                    window = list(range(base - 3, base))
                    for pos in range(base, min(base + 8, t)):
                        window.append(pos)
                        y[pos] = x[pos] + sum(w[k] * x[j] for k, j in enumerate(reversed(window))
                                              if j >= 0 and ids[j] == ids[pos])
                        window.pop(0)
                dx, dw = torch.empty_like(x), torch.zeros_like(w)
                for base in range(0, t, 32):
                    slab = dy[base:base+35]
                    for i in range(min(32, len(slab))):
                        dx[base+i] = slab[i]
                        for lag in range(4):
                            if i+lag < len(slab) and ids[base+i] == ids[base+i+lag]:
                                dx[base+i] += w[lag] * slab[i+lag]
                                dw[lag] += x[base+i] * slab[i+lag]
                torch.testing.assert_close((y, dx, dw), (gold, gx, gw))
