"""CPU checks of track_1_short/attn_diag.py (the in-run attention recorder) and its hook in train_gpt.py.

FA3 is replaced by a reference attention (same document, causal, q - k <= window) in a stub of model/attention.py.

    python -m unittest discover -s tests -p 'test_attn_diag_414.py' -v
"""
import json
import math
import sys
import types
import unittest
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short import attn_diag as ad  # noqa: E402
from track_1_short.config import LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, WS_POST_YARN_EXT  # noqa: E402
from track_1_short.config import Hyperparameters  # noqa: E402


def reference_fa3(q, k, v, *, cu_seqlens_q, softmax_scale, window_size, **_):
    n = q.shape[0]
    starts = ad.segment_starts(cu_seqlens_q, n)
    pos = torch.arange(n)
    mask = (pos[:, None] >= pos[None, :]) & (pos[:, None] - pos[None, :] <= window_size[0]) & \
        (pos[None, :] >= starts[:, None])
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * softmax_scale
    p = scores.masked_fill(~mask, float("-inf")).softmax(-1)
    return torch.einsum("hqk,khd->qhd", p, v.float())


class FakeFA3:
    flash_attn_varlen_func = staticmethod(reference_fa3)
    other_attribute = "kept"


attention_stub = types.ModuleType("track_1_short.model.attention")
attention_stub.flash_attn_interface = FakeFA3()
sys.modules["track_1_short.model.attention"] = attention_stub
import track_1_short.model as model_package  # noqa: E402
model_package.attention = attention_stub


def batch(n=300, heads=2, dim=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(n, heads, dim, generator=gen) for _ in range(3))
    cu = torch.tensor([0, 70, 230, n, n, n], dtype=torch.int32)  # padded rows repeat the end
    return q, k, v, cu


class AttnDiag(unittest.TestCase):
    def test_plain_layer_matches_reference(self):
        q, k, v, cu = batch()
        out = reference_fa3(q, k, v, cu_seqlens_q=cu, softmax_scale=0.3, window_size=(40, 0))
        acc = ad.layer_stats(q, k, v, out, cu, 0.3, 40, paired=False, queries=10_000)
        count = acc["count"][0].item()
        self.assertEqual(count, 300)
        self.assertLess(math.sqrt(acc["err_num"] / acc["err_den"]), 1e-5)
        self.assertTrue(torch.allclose(acc["buckets"].sum(1) / count, torch.ones(2, dtype=torch.float64)))
        # mass at distance >= 32 equals the buckets from edge 32 on
        from_32 = acc["buckets"][:, ad.BUCKET_EDGES.index(32):].sum(1)
        self.assertTrue(torch.allclose(acc["beyond"][:, ad.CAPS.index(32)], from_32))
        self.assertTrue(torch.all(acc["beyond"][:, ad.CAPS.index(64)] == 0))  # window 40 < 64
        self.assertLessEqual((acc["visible"][0] / count).item(), 41)

    def test_window_zero_is_self_attention(self):
        q, k, v, cu = batch()
        out = reference_fa3(q, k, v, cu_seqlens_q=cu, softmax_scale=0.3, window_size=(0, 0))
        acc = ad.layer_stats(q, k, v, out, cu, 0.3, 0, paired=False, queries=64)
        count = acc["count"][0].item()
        self.assertAlmostEqual((acc["buckets"][0, 0] / count).item(), 1.0, places=6)
        self.assertAlmostEqual((acc["entropy"][0] / count).item(), 0.0, places=6)
        self.assertAlmostEqual((acc["top1"][1] / count).item(), 1.0, places=6)

    def test_paired_token_distance_and_cross(self):
        q, k, v, cu = batch(n=400)
        cu = torch.tensor([0, 160, 400, 400], dtype=torch.int32)  # doubled positions, even segment edges
        out = reference_fa3(q, k, v, cu_seqlens_q=cu, softmax_scale=0.3, window_size=(30, 0))
        acc = ad.layer_stats(q, k, v, out, cu, 0.3, 30, paired=True, queries=10_000)
        count = acc["count"][0].item()
        self.assertLess(math.sqrt(acc["err_num"] / acc["err_den"]), 1e-5)
        # window 30 positions = token distance <= 15: nothing at >= 16 tokens
        self.assertTrue(torch.all(acc["buckets"][:, ad.BUCKET_EDGES.index(16):] == 0))
        cross = acc["cross"] / count
        self.assertTrue(torch.all((cross > 0.2) & (cross < 0.8)))  # random q, k: about half on the other copy
        # token distance 0 holds the query's own position and, for the second copy, the first copy's
        self.assertTrue(torch.all(acc["buckets"][:, 0] > 0))
        self.assertTrue(torch.all(acc["mean_dist"] / count <= 15))
        self.assertLessEqual((acc["visible"][0] / count).item(), 15.5)  # visible keys counted in tokens

    def test_recording_and_report(self):
        class FakeAttn(nn.Module):
            def __init__(self, window):
                super().__init__()
                self.window = window

            def forward(self, q, k, v, cu):
                from track_1_short.model import attention
                return attention.flash_attn_interface.flash_attn_varlen_func(
                    q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=300, max_seqlen_k=300, causal=True,
                    softmax_scale=0.3, window_size=(self.window, 0))

        model = nn.Module()
        model.attn = nn.ModuleDict({"0": FakeAttn(60), "1": FakeAttn(20)})
        q, k, v, cu = batch()
        real = attention_stub.flash_attn_interface
        with ad.recording(model, queries=50) as recorder:
            self.assertEqual(recorder.other_attribute, "kept")
            for name in ("0", "1"):
                model.attn[name](q, k, v, cu)
        self.assertIs(attention_stub.flash_attn_interface, real)  # restored
        model.attn["0"](q, k, v, cu)  # no recorder now: no error, no stats
        summary = ad.summarize(recorder)
        self.assertEqual(list(summary), ["0", "1"])
        self.assertEqual(summary["0"]["window"], 60)
        self.assertTrue(summary["0"]["paired"])  # layer 0 is a paired layer (by number)
        self.assertEqual(summary["1"]["queries"], 50)
        self.assertIsNotNone(summary["1"]["write_rms"])
        lines = ad.report_lines(100, "end of stage 1", summary)
        payload = json.loads(lines[-1].removeprefix("ATTN_DIAG_JSON "))
        self.assertEqual(payload["layers"]["1"]["window"], 20)
        self.assertEqual(len(payload["layers"]["0"]["buckets"][0]), len(ad.BUCKET_EDGES))
        self.assertEqual(len(lines), 2 + len(summary) + 1)

    def test_summarize_all_reduce(self):
        q, k, v, cu = batch()
        recorder = ad.Recorder(FakeFA3(), queries=30)
        recorder.layer = 1
        recorder.flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, softmax_scale=0.3, window_size=(20, 0))
        doubled = ad.summarize(recorder, all_reduce=lambda t: t.mul_(2))  # two identical "ranks"
        self.assertEqual(doubled["1"]["queries"], 60)
        single = ad.summarize(recorder)
        self.assertAlmostEqual(doubled["1"]["entropy"][0], single["1"]["entropy"][0], places=9)

    def test_diag_steps(self):
        from track_1_short.schedule import TrainingSchedule
        args = Hyperparameters()
        schedule = TrainingSchedule(TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations,
                                    torch.device("cpu"), LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, WS_POST_YARN_EXT)
        steps = ad.diag_steps(schedule.boundaries)
        self.assertEqual(steps, [end - 1 for _, end in schedule.boundaries[:4]])
        for step, stage in zip(steps, TRAINING_STAGES):
            self.assertIs(schedule.lookup(step)[0], stage)  # still that stage's windows

    def test_train_gpt_wiring(self):
        text = (ROOT / "train_gpt.py").read_text()
        self.assertIn("from track_1_short import attn_diag\n", text)
        self.assertIn("or step in diag_steps:\n", text)
        self.assertIn("canon_upload_from = max(canon_upload_from, max(diag_steps))", text)
        diag_at, zero_at = text.index("attn_diag.recording(uncompiled_model)"), text.index("cplm_diag.zero_()")
        self.assertLess(text.index("            model.eval()\n"), diag_at)
        self.assertLess(diag_at, zero_at)  # the eager forward does not count in the CPLM diagnostics
        self.assertIn("except Exception as error:  # the diagnostic must not end the run", text)
        compile(text, "train_gpt.py", "exec")


if __name__ == "__main__":
    unittest.main()
