"""CPU checks of PAIRED_REACH on PR #414 (experiment/paired-window-h100): track_1_short/config.py (knob, window,
proof line), its use in model/gpt.py (FA3 windows of the paired layers, SSMax paired cap) and train_gpt.py (proof
line), and the record folder's pool kit.

No GPU, no triton, no FA3: gpt.py's window block and update_ssmax_window run from the file's own source; the FA3
window itself is checked on the node (records/.../gpu_check.py).

    python -m unittest discover -s tests -p 'test_paired_window_h100.py' -v
"""
import ast
import os
import re
import subprocess
import sys
import textwrap
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short import config  # noqa: E402
from track_1_short.config import BLOCK_SIZE, TRAINING_STAGES, short_bwd_window_tokens  # noqa: E402

KIT = ROOT / "records/track_1_short/2026-12-06_PairedWindow128On414"
GPT = ROOT / "track_1_short/model/gpt.py"
PAIRED, LONG = (0, 2, 5), (3, 10)
STAGE_WS = [s.window_sizes[0] * BLOCK_SIZE for s in TRAINING_STAGES]


def window_block():
    """gpt.py forward's window lines, from `bm_sizes = ...` through the PAIRED_REACH loop, as one code block."""
    lines = GPT.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("bm_sizes = ["))
    end = next(i for i, l in enumerate(lines) if l.strip() == "bm_sizes_bwd[i] = min(ws_short_bwd, ws_paired)")
    return textwrap.dedent("\n".join(lines[start:end + 1]))


def run_windows(ws_short, ws_long, ws_short_bwd, training, reach):
    env = dict(ws_short=ws_short, ws_long=ws_long, LONG_WINDOW_LAYERS=LONG, PAIRED_HEAD_LAYERS=PAIRED,
               schedule_cfg=types.SimpleNamespace(ws_short_bwd=ws_short_bwd),
               self=types.SimpleNamespace(num_layers=11, training=training),
               paired_window_tokens=lambda ws: config.paired_window_tokens(ws, reach))
    exec(window_block(), env)
    return env["bm_sizes"], env["bm_sizes_bwd"]


def record_windows(ws_short, ws_long, ws_short_bwd, training):
    """PR #414's lists (gpt.py at 5df6c16)."""
    bwd = ws_short_bwd if training else ws_short
    return ([ws_long if i in LONG else ws_short for i in range(11)],
            [ws_long if i in LONG else bwd for i in range(11)])


def update_ssmax_window(reach):
    """gpt.py's GPT.update_ssmax_window, compiled from its source, with paired_window_tokens at `reach`."""
    tree = ast.parse(GPT.read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "update_ssmax_window")
    env = dict(torch=torch, paired_window_tokens=lambda ws: config.paired_window_tokens(ws, reach))
    exec(compile(ast.Module([fn], []), str(GPT), "exec"), env)
    return env["update_ssmax_window"]


class PairedReachH100(unittest.TestCase):
    def test_default_and_window(self):
        self.assertEqual(config.PAIRED_REACH, 128)  # the branch's setting, no environment
        self.assertEqual([config.paired_window_tokens(w) for w in STAGE_WS], [128, 256, 256, 256, 256])
        self.assertEqual([config.paired_window_tokens(w, 0) for w in STAGE_WS], STAGE_WS)
        self.assertEqual([config.paired_window_tokens(w, 64) for w in STAGE_WS], [128] * 5)

    def test_proof_line(self):
        self.assertEqual(config.paired_reach_proof_line(),
                         "PAIRED_REACH=128 paired_reach stages=64,128,128,128,128 val=128 "
                         "record=64,192,320,320,384 layers=0,2,5 ssmax_cap=capped")
        self.assertIn("stages=64,192,320,320,384 val=384", config.paired_reach_proof_line(0))

    def test_env_values(self):
        code = "from track_1_short import config; print(config.PAIRED_REACH)"
        for value, ok in (("0", True), ("64", True), ("256", True), ("100", False), ("-64", False)):
            env = dict(os.environ, PAIRED_REACH=value)
            done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(done.returncode == 0, ok, (value, done.stderr[-300:]))
            if ok:
                self.assertEqual(done.stdout.strip(), value)

    def test_forward_windows_every_stage(self):
        for stage, ws in zip(TRAINING_STAGES, STAGE_WS):
            ws_long, bwd = stage.window_sizes[1] * BLOCK_SIZE, short_bwd_window_tokens(stage)
            for training in (True, False):
                record = record_windows(ws, ws_long, bwd, training)
                self.assertEqual(run_windows(ws, ws_long, bwd, training, 0), record)  # knob off = PR #414
                fwd, back = run_windows(ws, ws_long, bwd, training, 128)
                for i in range(11):
                    if i in PAIRED:
                        self.assertEqual(fwd[i], min(ws, 256))
                        self.assertEqual(back[i], fwd[i])  # exact backward: cap <= every truncation window
                    else:
                        self.assertEqual((fwd[i], back[i]), (record[0][i], record[1][i]))

    def test_validation_windows(self):
        last = TRAINING_STAGES[-1]
        ws, ws_long = last.window_sizes[0] * BLOCK_SIZE, config.WS_POST_YARN_EXT * BLOCK_SIZE
        fwd, back = run_windows(ws, ws_long, ws, False, 128)
        self.assertEqual([fwd[i] for i in PAIRED], [256] * 3)
        self.assertEqual(fwd, back)

    def test_ssmax_cap(self):
        for reach, paired in ((128, 256.0), (0, 768.0)):
            stub = types.SimpleNamespace(_ssmax_cap=torch.zeros(3))
            update_ssmax_window(reach)(stub, 768, 2560)
            self.assertEqual(stub._ssmax_cap.tolist(), [768.0, paired, 2560.0])
        stub = types.SimpleNamespace(_ssmax_cap=torch.zeros(3))
        update_ssmax_window(128)(stub, 128, 384)
        self.assertEqual(stub._ssmax_cap.tolist(), [128.0, 128.0, 384.0])

    def test_wiring(self):
        gpt = GPT.read_text()
        self.assertIn("from track_1_short.config import COPY_TOKEN_ID, paired_window_tokens", gpt)
        self.assertEqual(gpt.count("bm_size=bm_sizes[i],"), 1)
        self.assertEqual(gpt.count("bm_size_bwd=bm_sizes_bwd[i],"), 1)
        trainer = (ROOT / "train_gpt.py").read_text()
        self.assertEqual(trainer.count("print0(paired_reach_proof_line(), console=True)"), 1)
        self.assertIn("    paired_reach_proof_line,\n", trainer)

    def test_pool_statistics_regexes(self):
        sys.path.insert(0, str(KIT))
        try:
            import pool_statistics as stats
        finally:
            sys.path.remove(str(KIT))
        line = config.paired_reach_proof_line()
        self.assertTrue(stats.REACH_ON.search(f"log start\n{line}\nstep:0"))
        self.assertFalse(stats.REACH_ON.search(config.paired_reach_proof_line(64)))
        self.assertTrue(stats.REACH_ANY.search(config.paired_reach_proof_line(0)))
        # The logged source (f-strings, indented code) must not count as a proof line.
        source = (ROOT / "track_1_short/config.py").read_text() + (ROOT / "train_gpt.py").read_text()
        self.assertFalse(stats.REACH_ANY.search(source))

    def test_kit(self):
        pool = (KIT / "run_pool.sh").read_text()
        self.assertIn("record_commit=5df6c1688a602d153bfb8a8f84302d095c483c44", pool)
        self.assertIn('[[ -z "${PAIRED_REACH+x}" ]]', pool)
        self.assertIn("here=$root/records/track_1_short/2026-12-06_PairedWindow128On414", pool)
        node = (KIT / "node.sh").read_text()
        self.assertIn("here=records/track_1_short/2026-12-06_PairedWindow128On414", node)
        self.assertIn('python "$here/gpu_check.py"', node)
        for path in (p for p in KIT.glob("*") if p.is_file()):
            self.assertNotRegex(path.read_text(), re.compile("stratif", re.I), path.name)


if __name__ == "__main__":
    unittest.main()
