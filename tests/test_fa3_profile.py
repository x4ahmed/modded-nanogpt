"""CPU checks of records/.../fa3_profile.py: its windows equal model/gpt.py's (record and capped), the layer shapes,
the stage step counts, scenario parsing, and its batches equal the training loader's packing. The FA3 timing
itself runs on the node (node.sh profile).

    python -m unittest discover -s tests -p 'test_fa3_profile.py' -v
"""
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "records/track_1_short/2026-12-06_PairedWindow128On414"
sys.path[:0] = [str(ROOT), str(KIT), str(ROOT / "tests")]

import fa3_profile as prof  # noqa: E402
from test_paired_window_h100 import record_windows, run_windows  # noqa: E402
from track_1_short.config import BLOCK_SIZE, TRAINING_STAGES, VIRTUAL_SEQ_CAP, short_bwd_window_tokens  # noqa: E402

# data.py's triton-backed imports, stubbed (the batch packing itself is plain torch/numpy).
for name, attr in (("track_1_short.ngram_table", "ngram_row_ids"), ("track_1_short.perf.pinned_batches",
                                                                       "PinnedBatchStaging")):
    if name not in sys.modules:
        stub = types.ModuleType(name)
        setattr(stub, attr, None)
        sys.modules[name] = stub
from track_1_short import data  # noqa: E402


class Fa3Profile(unittest.TestCase):
    def test_windows_match_gpt(self):
        for stage in TRAINING_STAGES:
            ws, ws_long = stage.window_sizes[0] * BLOCK_SIZE, stage.window_sizes[1] * BLOCK_SIZE
            bwd = short_bwd_window_tokens(stage)
            for scenario, reach in ((prof.Scenario("record"), 0), (prof.Scenario("p", {"paired": 128}), 128),
                                    (prof.Scenario("p", {"paired": 64}), 64)):
                fwd_list, bwd_list = run_windows(ws, ws_long, bwd, True, reach)
                if reach == 0:
                    self.assertEqual((fwd_list, bwd_list), record_windows(ws, ws_long, bwd, True))
                for layer in prof.ATTN_LAYERS:
                    self.assertEqual(prof.windows(stage, layer, scenario), (fwd_list[layer], bwd_list[layer]),
                                     (stage.window_sizes, layer, reach))

    def test_short_and_long_caps(self):
        stage = TRAINING_STAGES[2]  # windows 640 / 1408, record backward 384 on the short layers
        cap = prof.Scenario("c", {"short": 256, "long": 1024})
        self.assertEqual(prof.windows(stage, 1, cap), (256, 256))
        self.assertEqual(prof.windows(stage, 8, cap), (256, 256))
        self.assertEqual(prof.windows(stage, 3, cap), (1024, 1024))
        self.assertEqual(prof.windows(stage, 0, cap), (640, 384))  # paired untouched without a paired cap
        self.assertEqual(prof.windows(TRAINING_STAGES[0], 1, cap), (128, 128))  # a cap never widens

    def test_shapes_and_steps(self):
        self.assertEqual([prof.layer_shape(l) for l in (0, 1, 3)], [(2, 3, 64, 128), (1, 6, 64, 64), (1, 6, 128, 128)])
        self.assertEqual(sum(prof.stage_steps()), 1049)
        self.assertEqual(len(prof.stage_steps()), len(TRAINING_STAGES))

    def test_parse_scenario(self):
        self.assertEqual(prof.parse_scenario("x:paired=128,short=256").caps, {"paired": 128, "short": 256})
        with self.assertRaises(AssertionError):
            prof.parse_scenario("x:short=100")

    def test_per_stage_scenario_and_sweep(self):
        sched = prof.parse_scenario("s:paired=64/64/64/128/128")
        self.assertEqual(sched.caps, {"paired": (64, 64, 64, 128, 128)})
        self.assertEqual([prof.windows(s, 0, sched)[0] for s in TRAINING_STAGES], [128, 128, 128, 256, 256])
        self.assertEqual(prof.windows(TRAINING_STAGES[2], 0, sched), (128, 128))  # stage 3 vs taper differ
        self.assertEqual(prof.windows(TRAINING_STAGES[3], 0, sched), (256, 256))
        off = prof.parse_scenario("o:short=0/256/256/0/0")
        self.assertEqual(prof.windows(TRAINING_STAGES[0], 1, off), prof.windows(TRAINING_STAGES[0], 1, prof.Scenario("r")))
        self.assertEqual(prof.windows(TRAINING_STAGES[1], 1, off), (256, 256))
        with self.assertRaises(AssertionError):
            prof.parse_scenario("x:paired=64/128")
        self.assertIn("sched64-128", [s.name for s in prof.DEFAULT_SCENARIOS])
        for stage in TRAINING_STAGES:
            for group, layer, step in prof.SWEEP_GROUPS:
                sweep = prof.sweep_windows(stage, group, step)
                record = prof.windows(stage, layer, prof.Scenario("record"))
                self.assertEqual(sweep[-1], record)  # ends at the record's window
                self.assertTrue(all(b <= f for f, b in sweep))
                self.assertEqual(sweep, sorted(sweep))

    def test_batches_like_loader(self):
        gen = torch.Generator().manual_seed(0)
        lengths = torch.randint(50, 5000, (3000,), generator=gen)
        tokens = torch.randint(0, 50000, (int(lengths.sum()),), generator=gen, dtype=torch.int64)
        starts = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1]])
        tokens[starts] = data.BOS_ID
        tokens = tokens.to(torch.uint16)  # the shard's dtype
        shard = data.Shard(data.ShardRead(tokens, tokens.numel()), 8)
        for stage in TRAINING_STAGES:
            for cu in prof.stage_batches(stage, 2, shard):
                per_rank = stage.batch_size // 8
                self.assertEqual(cu.dtype, torch.int32)
                self.assertEqual(len(cu), data.cu_seqlens_rows(per_rank))
                self.assertEqual(int(cu[0]), 0)
                self.assertEqual(int(cu[-1]), per_rank)
                seg = (cu[1:] - cu[:-1])
                self.assertTrue(bool((seg >= 0).all()))
                self.assertLessEqual(int(seg.max()), min(stage.train_max_seq_len, VIRTUAL_SEQ_CAP))


if __name__ == "__main__":
    unittest.main()
