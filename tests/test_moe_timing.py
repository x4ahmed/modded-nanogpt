"""Synthetic training windows with nonzero final increments and a single large stall."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("moe_timing", Path(__file__).parents[1] / "tools/moe_timing.py")
timing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timing)


class TimingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.logs = root / "logs"
        self.logs.mkdir()
        target = patch.object(timing, "ROOT", root)
        target.start()
        self.addCleanup(target.stop)
        self.report = dict(label="test", status="complete", seed=999, order=["baseline", "candidate"],
                           settings={"RTX_MICROBATCH_TOKENS": "16384"}, seconds_delta=0.502)
        for key, stall, tail in [("baseline", 0, 100), ("candidate", 500, 102)]:
            times = [*range(25, 1026, 25), 1048, 1049]
            text = "".join(f"step:{i}/1049 train_loss_per_token:3.3 train_time:{10*i+(stall if i>=300 else 0)}ms\n"
                           for i in times)
            end = 10490 + stall + tail
            text += f"final_val_loss=3.3 training_time_ms={end}\n"
            (self.logs / key).write_text(text)
            self.report[key] = dict(console_log=f"logs/{key}", seed=999, training_seconds=end/1000, final_val_loss=3.3)

    def test_isolated_stall(self):
        rows = timing.analyze(self.report, "test", 999)
        self.assertIn("total_s=+0.502", rows[0])
        self.assertIn("largest=276-300:+0.500s", rows[0])
        self.assertIn("excluding_largest_s=+0.002", rows[0])
        self.assertIn("delta_s=+0.500", rows[2])
        self.assertIn("median_us_mb=+0.0", rows[0])

    def test_stage_totals(self):
        times = {step: step for step in timing.STEPS}
        rows = list(timing.windows(times, times))
        self.assertEqual(len(rows), 42)
        self.assertEqual(sum(r[3] for r in rows), 17620)
        self.assertEqual(rows[11][3], 5 * 8 + 20 * 16)

    def test_reject_wrong_log(self):
        self.report["baseline"]["final_val_loss"] = 3.2
        with self.assertRaisesRegex(ValueError, "metrics disagree"):
            timing.analyze(self.report, "test", 999)

    def test_reject_missing_steps(self):
        (self.logs / "candidate").write_text("final_val_loss=3.3 training_time_ms=11092\n")
        with self.assertRaisesRegex(ValueError, "missing or repeated"):
            timing.analyze(self.report, "test", 999)
