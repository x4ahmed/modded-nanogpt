"""CPU checks for Geo's asymmetric radial gains on the #466 port (RTX_GEO_RADIUS, docs/geo-radius-466.md)."""
import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import run_geo_radius_466 as runner  # noqa: E402
from track_1_short.portable.geo_reference import geo_reference  # noqa: E402

TRAINING = (ROOT / "track_1_short/training.py").read_text(encoding="utf-8")
VARIANTS = {"off": (0.25, 0.25), "balanced": (0.1875, 0.375), "reverse": (0.3125, 0.125)}


def geo_schedule(radial):
    tree = ast.parse(TRAINING)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "geo_schedule")
    namespace = dict(GEO_RADIAL=radial)
    exec(compile(ast.Module([fn], []), "training.py", "exec"), namespace)
    return namespace["geo_schedule"]


class TestGains(unittest.TestCase):
    def test_schedule_per_variant(self):
        for name, (up, down) in VARIANTS.items():
            f = geo_schedule((up, down))
            with self.subTest(name=name):
                self.assertEqual(f(0, 1463), ((up, 0.7, 1.0, 1.0), 1.15))  # plain writer for steps 0-63
                self.assertEqual(f(63, 1463), ((up, 0.7, 1.0, 1.0), 1.15))
                self.assertEqual(f(64, 1463), ((up, 0.7, down, 0.7), 1.15))
                self.assertEqual(f(892, 1463), ((up, 0.625, down, 0.625), 1.075))

    def test_same_response_to_uniform_scaling(self):
        # ReLU^2: the output scales with up^2 * down, so log scale moves by 2 g_up + g_down per unit log change.
        for up, down in VARIANTS.values():
            self.assertEqual(2 * up + down, 0.75)
        # Equal, independent log-scale noise on both projections: variance weight 4 g_up^2 + g_down^2.
        weight = {k: 4 * u * u + d * d for k, (u, d) in VARIANTS.items()}
        self.assertAlmostEqual(weight["balanced"] / weight["off"], 0.9)
        self.assertAlmostEqual(weight["reverse"] / weight["off"], 1.3)

    def test_output_scale_of_a_relu2_mlp(self):
        # A proposal that scales both projections by 1.2: every variant moves the MLP output by the same factor.
        g = torch.Generator().manual_seed(1)
        up_w, down_w = torch.randn(1, 64, 16, generator=g, dtype=torch.float64), torch.randn(1, 64, 16, generator=g,
                                                                                              dtype=torch.float64)
        x = torch.randn(16, 8, generator=g, dtype=torch.float64)
        out = lambda u, d: d[0].T @ torch.relu(u[0] @ x) ** 2
        base = out(up_w, down_w).norm()
        factors = []
        for up, down in VARIANTS.values():
            gains = (up, 1.0, down, 1.0)
            new_up = geo_reference(up_w, 1.2 * up_w, gains, 1)
            new_down = geo_reference(down_w, 1.2 * down_w, (gains[2], 1.0, 1.0, 1.0), 1)  # its own reader slot
            factors.append(float(out(new_up, new_down).norm() / base))
        self.assertAlmostEqual(min(factors), max(factors), places=9)
        self.assertAlmostEqual(factors[0], 1.2 ** 0.75, places=9)


class TestKnob(unittest.TestCase):
    def test_values(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("RTX_")}
        code = "import track_1_short.portable.config as c; print(c.GEO_RADIUS, c.GEO_RADIAL)"
        for value, passes, text in ((None, True, "off None"), ("balanced", True, "balanced (0.1875, 0.375)"),
                                    ("reverse", True, "reverse (0.3125, 0.125)"), ("up", False, "RTX_GEO_RADIUS must")):
            run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                                 env=env if value is None else dict(env, RTX_GEO_RADIUS=value))
            with self.subTest(value=value):
                self.assertIn(text, run.stdout + run.stderr)
                self.assertEqual(run.returncode == 0, passes)

    def test_wiring(self):
        trainer = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
        set_at = trainer.index("training_module.GEO_RADIAL = rtx.GEO_RADIAL")
        self.assertLess(set_at, trainer.index("training_manager = TrainingManager("))
        self.assertIn('print0(f"GEO_RADIUS run {rtx.GEO_RADIUS} up={up} down={down}', trainer)
        self.assertIn("up_radial, down_radial = GEO_RADIAL", TRAINING)


class TestPool(unittest.TestCase):
    @staticmethod
    def launch(command, cwd, env, check):
        out = Path(env["TRACK1_OUTPUT_DIR"])
        seed = int(env["RTX_SEEDS"])
        label = f"{env['RTX_LABEL']}_s{seed}"
        name = env.get("RTX_GEO_RADIUS")
        up, down = VARIANTS[name or "off"]
        result = dict(label=label, seed=seed, steps=1463, tokens=401342464, env=dict(gains=[0.25, 1]),
                      nll={None: 3.2800, "balanced": 3.2795, "reverse": 3.2806}[name], ms=830000)
        data = json.dumps(result)
        (out / f"{label}.json").write_text(data)
        log = ("MULTIRATE run (PR #464 cadence): ...\n"
               f"GEO run (#466) gains [reader r, reader a, writer r, writer a] step 0 [{up}, 0.7, 1.0, 1.0] "
               f"step 64 [{up}, 0.7, {down}, 0.7] step 892 [{up}, 0.625, {down}, 0.625]; anvil lr x1.15 -> x1.075 at "
               "step 892; steps 1463\n")
        if name:
            log += f"GEO_RADIUS run {name} up={up} down={down} (2 up + down = 0.75)\n"
        (out / "console.txt").write_text(log + f"step:1463/1463 val_loss:3.28\nSCREEN_RESULT {data}\n")

    @patch.dict(os.environ, RTX_GEO_RADIUS="reverse", RTX_MAX_STEPS="2", SCREEN_SETTINGS="stale", TRAIN_SEED="99")
    def test_fresh_rotating_triplets(self):
        with tempfile.TemporaryDirectory() as d, patch.object(runner.subprocess, "run", side_effect=self.launch) as call:
            for seed in (1400, 1401, 1402):
                runner.run_seed(Path(d), seed)
                deltas = json.loads((Path(d) / f"seed-{seed}.json").read_text())["deltas"]
                self.assertAlmostEqual(deltas["balanced"]["loss_delta"], -0.0005)
                self.assertAlmostEqual(deltas["reverse"]["loss_delta"], 0.0006)
            envs = [c.kwargs["env"] for c in call.call_args_list]
        self.assertEqual([e["RTX_LABEL"] for e in envs],
                         ["reverse", "rtx466", "balanced", "rtx466", "balanced", "reverse",
                          "balanced", "reverse", "rtx466"])
        for e in envs:
            self.assertEqual(e.get("RTX_GEO_RADIUS"), None if e["RTX_LABEL"] == "rtx466" else e["RTX_LABEL"])
            self.assertFalse({"TRAIN_SEED", "SCREEN_SETTINGS", "RTX_MAX_STEPS"}.intersection(e))

    def test_bad_runs_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self.launch([], ROOT, dict(TRACK1_OUTPUT_DIR=d, RTX_SEEDS="1400", RTX_LABEL="balanced",
                                       RTX_GEO_RADIUS="balanced"), True)
            runner.read_result(out, "balanced", 1400)
            with self.assertRaisesRegex(ValueError, "control|GEO run"):
                runner.read_result(out, "rtx466", 1400)
            log = out / "console.txt"
            original = log.read_text()
            for before, after in (("steps 1463\n", "steps 1495\n"), ("step:1463/1463", "step:2"),
                                  ("GEO_RADIUS run balanced", "GEO_RADIUS run reverse"),
                                  ("step 64 [0.1875", "step 64 [0.25"), ("401342464", "401342465")):
                log.write_text(original.replace(before, after))
                with self.subTest(change=after), self.assertRaises(ValueError):
                    runner.read_result(out, "balanced", 1400)


if __name__ == "__main__":
    unittest.main()
