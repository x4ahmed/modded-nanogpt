"""tools/stage_time.py: stage bounds match the trainer's schedule; synthetic logs give back the planted costs."""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import stage_time  # noqa: E402


def write_log(path, ms_at):
    total = len(ms_at) - 1
    lines = ["RTX_MOE pr=422 experts=8 hidden=1024 topk=1"]
    for step in range(1, total + 1):
        if step % 25 == 0 or step >= total - 1:
            lines.append(f"step:{step}/{total} train_loss_per_token:3.4000 train_time:{ms_at[step]:.0f}ms step_avg:1.00ms")
    lines.append(f"step:{total}/{total} val_loss:3.290000 train_time:{ms_at[total]:.0f}ms step_avg:1.00ms")
    path.write_text("\n".join(lines) + "\n")


def cumulative(bounds, mbs, per_mb, per_step):
    ms = [0.0]
    for i, (s, e) in enumerate(bounds):
        for _ in range(s, e):
            ms.append(ms[-1] + per_mb * mbs[i] + per_step)
    return ms


class StageTimeTest(unittest.TestCase):
    def test_bounds_match_schedule(self):
        import torch
        from track_1_short import config
        from track_1_short.schedule import TrainingSchedule
        hp = config.Hyperparameters()
        sched = TrainingSchedule(config.TRAINING_STAGES, hp.num_scheduled_iterations, hp.num_extension_iterations,
                                 device=torch.device("cpu"), cooldown_frac=config.LR_COOLDOWN_FRAC,
                                 split_embed_stage=config.SPLIT_EMBED_STAGE, ws_post_yarn_ext=config.WS_POST_YARN_EXT)
        self.assertEqual(stage_time.stage_bounds(), [tuple(b) for b in sched.boundaries])
        self.assertEqual(stage_time.stage_bounds()[-1][1], 1049)
        self.assertEqual(stage_time.microbatches_per_step(), [8, 16, 24, 20, 8])

    def test_planted_costs_come_back(self):
        bounds, mbs = stage_time.stage_bounds(), stage_time.microbatches_per_step()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = []
            for seed, extra_mb in ((999, 1.5), (1000, 1.7)):
                write_log(root / f"b{seed}.console.txt", cumulative(bounds, mbs, 40.0, 5.0))
                write_log(root / f"c{seed}.console.txt", cumulative(bounds, mbs, 40.0 + extra_mb, 5.0 + 3.0))
                p = root / f"seed-{seed}.json"
                p.write_text(json.dumps(dict(status="complete", seed=seed, order=["baseline", "candidate"],
                                             baseline=dict(console_log=f"b{seed}.console.txt"),
                                             candidate=dict(console_log=f"c{seed}.console.txt"))))
                pairs.append(str(p))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                stage_time.main([*pairs, "--root", tmp])
        text = out.getvalue()
        a, b = map(float, re.search(r"FIT extra_ms = ([+-][\d.]+) ms/microbatch \* microbatches ([+-][\d.]+)", text).groups())
        self.assertAlmostEqual(a, 1.6, delta=0.01)   # mean of the two seeds' planted per-microbatch cost
        self.assertAlmostEqual(b, 3.0, delta=0.1)
        rows = dict(re.findall(r"^\| (3 \(batch 24\)) \|.*\| ([+-][\d.]+) \| [+-][\d.]+ \|$", text, re.M))
        self.assertAlmostEqual(float(rows["3 (batch 24)"]), 1.6 + 3.0 / 24, delta=0.01)
        self.assertIn("pairs=2 seeds=999,1000", text)


if __name__ == "__main__":
    unittest.main()
