"""CPU tests of idea 2 on the #461 + #464 port (branch experiment/tst-464): Token Superposition Training in the first
steps (arXiv 2605.06546), track_1_short/portable/superpose.py, against the paper's Appendix A code and fp64 references.

Run: python -m unittest discover -s tests -p 'test_tst_464.py' -v
"""
import ast
import os
import subprocess
import sys
import types
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PORTABLE", "1")

from track_1_short.config import COPY_TOKEN_ID, VIRTUAL_SEQ_CAP  # noqa: E402
from track_1_short.portable import superpose as sp  # noqa: E402
from unittest.mock import patch  # noqa: E402

TRAINER = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
GPT = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")


def paper_labels(labels: torch.Tensor, seq: int) -> torch.Tensor:
    """Appendix A, Listing 3: labels [1, L] -> [1, seq, s] (pad by s - 1 with -100, drop the first s - 1)."""
    bag = labels.shape[1] // seq
    return F.pad(labels, (0, bag - 1), value=-100)[..., bag - 1:].view(1, seq, bag)


def paper_loss(pred: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Listing 3's loss for one sequence, per position: mean over the bag of CE (ignored labels skipped)."""
    seq, bag = labels.shape[1], labels.shape[2]
    total, count = torch.zeros(seq, dtype=pred.dtype), torch.zeros(seq, dtype=pred.dtype)
    for i in range(bag):
        t = labels[0, :, i]
        ce = F.cross_entropy(pred, t.clamp_min(0), reduction="none")
        total += torch.where(t >= 0, ce, torch.zeros_like(ce))
        count += (t >= 0).to(pred.dtype)
    return torch.where(count > 0, total / count.clamp_min(1), torch.zeros_like(total))


class BagMathTests(unittest.TestCase):
    def test_targets_match_the_papers_shift(self):
        g = torch.Generator().manual_seed(0)
        for bag in (4, 6):
            targets = torch.randint(0, 50257, (12 * bag,), generator=g)
            ours = sp.bag_targets(targets, bag)
            ref = paper_labels(targets[None], 12)[0]
            self.assertTrue(torch.equal(ours, torch.where(ref == -100, torch.full_like(ref, -1), ref)))
            # bag j predicts the tokens of bag j + 1: next-token targets at j*s + s - 1 ... j*s + 2s - 2
            self.assertEqual(ours[2].tolist(), targets[2 * bag + bag - 1:2 * bag + 2 * bag - 1].tolist())
            self.assertEqual((ours[-1] < 0).sum().item(), bag - 1)

    def test_bag_mean_sums_in_fp32_then_divides(self):
        x = torch.randn(24, 8, dtype=torch.bfloat16)
        ref = (x.float().view(6, 4, 8).sum(1) / 4).bfloat16()
        self.assertTrue(torch.equal(sp.bag_mean(x, 4), ref))
        y = torch.randn(1, 24, 8, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(sp.bag_mean(y, 6, dim=1), (y.float().view(1, 4, 6, 8).sum(2) / 6).bfloat16()))

    def test_bag_loss_matches_the_paper_on_the_records_softcap_without_copy(self):
        g = torch.Generator().manual_seed(1)
        N, D, V, bag = 32, 16, 50304, 4
        x = torch.randn(N, D, generator=g, dtype=torch.float64)
        w = torch.randn(D, V, generator=g, dtype=torch.float64) * 0.3
        targets = sp.bag_targets(torch.randint(0, 50257, (N * bag,), generator=g), bag)[:N]
        targets[3] = -1  # a position with no target
        ours = sp.bag_loss(x.float(), w.float(), targets, COPY_TOKEN_ID)
        logits = 23 * torch.sigmoid((x @ w + 5) / 7.5)
        logits[:, COPY_TOKEN_ID] = float("-inf")
        ref = paper_loss(logits, targets.view(1, N, bag).masked_fill(targets.view(1, N, bag) < 0, -100))
        self.assertEqual(ours.dtype, torch.float32)
        torch.testing.assert_close(ours.double(), ref, rtol=1e-5, atol=1e-5)
        self.assertEqual(ours[3].item(), 0.0)

    def test_bag_loss_gradient_matches_fp64_and_skips_copy(self):
        g = torch.Generator().manual_seed(2)
        N, D, V, bag = 8, 12, 50304, 4
        x = torch.randn(N, D, generator=g, dtype=torch.float64, requires_grad=True)
        w = (torch.randn(D, V, generator=g, dtype=torch.float64) * 0.3).requires_grad_()
        targets = torch.randint(0, 50257, (N, bag), generator=g)
        sp.bag_loss(x, w, targets, COPY_TOKEN_ID).sum().backward()
        self.assertEqual(float(w.grad[:, COPY_TOKEN_ID].abs().max()), 0.0)  # the copy gate is not trained
        x2, w2 = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
        logits = 23 * torch.sigmoid((x2 @ w2 + 5) / 7.5)
        logits = logits.masked_fill(torch.arange(V) == COPY_TOKEN_ID, float("-inf"))
        (logits.logsumexp(-1) - logits.gather(1, targets).mean(1)).sum().backward()
        torch.testing.assert_close(x.grad, x2.grad)
        torch.testing.assert_close(w.grad, w2.grad)

    def test_chunked_loss_equals_one_chunk_with_duplicates_and_upstream_grad(self):
        g = torch.Generator().manual_seed(4)
        N, D, V = 10, 8, 50304
        x = torch.randn(N, D, generator=g, dtype=torch.float64)
        w = torch.randn(D, V, generator=g, dtype=torch.float64) * 0.3
        targets = torch.randint(0, 50257, (N, 4), generator=g)
        targets[1] = torch.tensor([7, 7, 7, 9])   # repeats count as often as they occur (the paper sums CE over i)
        targets[2, 2:] = -1
        targets[5] = -1
        up = torch.randn(N, generator=g, dtype=torch.float64)
        res = []
        for chunk in (3, N):
            xi, wi = x.clone().requires_grad_(), w.clone().requires_grad_()
            loss = sp.bag_loss(xi, wi, targets, COPY_TOKEN_ID, chunk=chunk)
            (loss * up).sum().backward()
            res.append((loss.detach(), xi.grad, wi.grad))
        for a, b in zip(*res):
            torch.testing.assert_close(a, b)
        z = 23 * torch.sigmoid((x[1] @ w + 5) / 7.5)
        z[COPY_TOKEN_ID] = float("-inf")
        torch.testing.assert_close(res[0][0][1], z.logsumexp(0) - (3 * z[7] + z[9]) / 4)
        self.assertEqual(float(res[0][1][5].abs().max()), 0.0)  # no target: no gradient

    def test_bag_document_ends(self):
        # raw segment ends 10, 17, 24 of 24 tokens, s = 4: bags 0-1 doc A, bag 2 (tokens 8-11) starts doc B,
        # bag 4 (16-19) starts doc C; the last end is 24 // 4 = 6.
        ends = sp.bag_seqlens(torch.tensor([10, 17, 24]), 24, 4)
        self.assertEqual(ends.tolist(), [2, 4, 6])
        self.assertEqual(sp.bag_seqlens(torch.tensor([1, 2, 3, 24]), 24, 4).tolist(), [6])  # tiny docs merge


class CompileTests(unittest.TestCase):
    def test_bag_path_traces_in_one_graph(self):
        """torch.compile(fullgraph=True) over the bag inputs (NamedTuple), bag_mean and the custom bag loss."""
        import torch._dynamo
        torch._dynamo.reset()
        g = torch.Generator().manual_seed(5)
        T, D, V, bag = 64, 8, 50304, 4
        emb = torch.randn(V, D, generator=g, requires_grad=True)
        w = (torch.randn(D, V, generator=g) * 0.3).requires_grad_()
        tokens = torch.randint(0, 50257, (T,), generator=g)
        args = sp.SuperposeArgs(bag, torch.tensor([0, T // bag], dtype=torch.int32),
                                sp.bag_targets(torch.randint(0, 50257, (T,), generator=g), bag), True)

        def f(tokens, s):
            x = sp.bag_mean(emb[tokens], s.bag)
            return sp.bag_loss(x, w, s.targets, COPY_TOKEN_ID, chunk=5).sum() * s.targets.size(0)

        ref = f(tokens, args)
        ref.backward()
        ge, gw = emb.grad.clone(), w.grad.clone()
        emb.grad = w.grad = None
        out = torch.compile(f, fullgraph=True, backend="aot_eager")(tokens, args)
        out.backward()
        torch.testing.assert_close(out, ref)
        torch.testing.assert_close(emb.grad, ge)
        torch.testing.assert_close(w.grad, gw)


class SizeTests(unittest.TestCase):
    def test_microbatches_by_budget_and_bag(self):
        # data budget: the record's 16384-token stage-0 slice
        self.assertEqual(sp.phase_microbatch_count(16384, 4), 1)
        self.assertEqual(sp.raw_microbatch_tokens(16384, 1, 4), 16384)   # 4096 bags
        self.assertEqual(sp.raw_microbatch_tokens(16384, 1, 6), 16128)   # 2688 bags = 21 blocks, 256 tokens skipped
        # time budget: s x the tokens -> 16384 bags, one microbatch
        for bag in (4, 6):
            self.assertEqual(sp.phase_microbatch_count(16384 * bag, bag), 1)
            self.assertEqual(sp.raw_microbatch_tokens(16384 * bag, 1, bag) // bag, 16384)

    def test_read_size(self):
        self.assertEqual(sp.read_size(131072, 896, 4, "time"), (524288, 3584, 4 * VIRTUAL_SEQ_CAP))
        self.assertEqual(sp.read_size(131072, 896, 6, "data"), (131072, 896, VIRTUAL_SEQ_CAP))


class FakeStaging:
    def upload(self, *tensors):
        return tensors


class PhaseBatchTests(unittest.TestCase):
    def test_phase_microbatches_from_a_rank_slice(self):
        T, bag = 2 * 768, 6   # two microbatches of 768 raw tokens -> 128 bags each
        g = torch.Generator().manual_seed(3)
        inputs = torch.randint(0, 50257, (T,), generator=g)
        targets = torch.randint(0, 50257, (T,), generator=g)
        rs = types.SimpleNamespace(rank=0, inputs=inputs, targets=targets,
                                   cum_lengths=torch.tensor([100, 700, 1000, T]),
                                   ngram_ids=torch.arange(2 * T, dtype=torch.int32))
        stub = types.ModuleType("track_1_short.ngram_table")
        stub.ngram_row_ids = lambda x: x
        pinned = types.ModuleType("track_1_short.perf.pinned_batches")
        pinned.PinnedBatchStaging = object
        with patch.dict(sys.modules, {"track_1_short.ngram_table": stub, "track_1_short.perf.pinned_batches": pinned}):
            for name in ("track_1_short.data", "track_1_short.portable.data"):
                sys.modules.pop(name, None)
            out = sp.phase_microbatches(rs, 2, FakeStaging(), "cpu", bag=bag, extras=False)
            for name in ("track_1_short.data", "track_1_short.portable.data"):
                sys.modules.pop(name, None)
        self.assertEqual(len(out), 2)
        batch, args = out[1]
        self.assertEqual(batch.inputs.tolist(), inputs[768:1536].tolist())
        self.assertEqual(batch.ngram_ids.tolist(), list(range(768, 1536)) + list(range(T + 768, T + 1536)))
        self.assertEqual(args.targets.size(0), 128)
        self.assertFalse(args.extras)
        self.assertTrue(torch.equal(args.targets, sp.bag_targets(targets[768:1536], bag)))
        # raw ends in the second microbatch: 1000 - 768 = 232 -> bag 38; then 768 -> 128
        self.assertEqual(args.seqlens[:3].tolist(), [0, 38, 128])
        self.assertTrue(bool((args.seqlens[2:] == 128).all()))


class TableTests(unittest.TestCase):
    def test_an_event_that_read_no_rows_only_advances(self):
        calls = []
        ns = {"torch": torch, "Tensor": torch.Tensor, "nn": torch.nn, "dataclass": __import__("dataclasses").dataclass,
              "GRAD_ACCUM_DTYPE": torch.float16, "NGRAM_ADAM_BETA2": 0.95, "NGRAM_DIM": 8, "NGRAM_VOCAB_SIZE": 64,
              "ngram_step_schedule": lambda step, s, t: (1.0, 1.0, 0.95, 0.0, 0.0), "AnvilAndAdam": object,
              "merge_adam_rows_": lambda *a, **k: calls.append(a), "GRAD_DTYPE": torch.float16, "VIRTUAL_WORLD": 8}
        tree = ast.parse((ROOT / "track_1_short/portable/tables.py").read_text(encoding="utf-8"))
        tree.body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
        exec(compile(tree, "tables.py", "exec"), ns)
        t = ns["LocalNgramTable"].__new__(ns["LocalNgramTable"])
        t.scheduled_iters, t.total_steps = 10, 12
        t.grad = torch.zeros(64, 8, dtype=torch.float16)
        t.read = torch.zeros(64, dtype=torch.bool)
        t.beta2_history = torch.zeros(13)
        t.adam_events, t.pending_grads = 0, 0
        t.skip_grad()
        t.adam_update(1, 0.1, 0.0, 1e-8)
        self.assertEqual((t.adam_events, t.pending_grads, calls), (1, 0, []))
        self.assertAlmostEqual(float(t.beta2_history[1]), 0.95, places=6)


class SwitchTests(unittest.TestCase):
    def knobs(self, **env):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("RTX_TST")}
        clean.update(env)
        code = "from track_1_short.portable import superpose as s; print(s.ENABLED, s.BAG, s.END, s.BUDGET, s.EXTRAS)"
        return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=clean, capture_output=True, text=True,
                              check=True).stdout.strip()

    def test_default_off(self):
        self.assertEqual(self.knobs(), "False 4 416 time mean")
        self.assertFalse(sp.in_phase(0, enabled=False))

    def test_knobs_reach_the_module(self):
        self.assertEqual(self.knobs(RTX_TST="1", RTX_TST_S="6", RTX_TST_END="208", RTX_TST_BUDGET="data",
                                    RTX_TST_EXTRAS="off"), "True 6 208 data off")
        self.assertTrue(sp.in_phase(207, enabled=True, end=208))
        self.assertFalse(sp.in_phase(208, enabled=True, end=208))

    def test_proof_line(self):
        self.assertEqual(sp.describe(4, 416, "time", "mean"),
                         "TST run bag=4 phase_steps=0-415 budget=time extras=mean loss=bag-mce "
                         "(mtp/prefix/copy off in the phase)")


class WiringTests(unittest.TestCase):
    def test_forward_bags_the_lookups_then_runs_on_bags(self):
        fwd = GPT[GPT.index("    def forward(self, input_seq"):GPT.index("    def _loss(self")]
        order = ["seqlens = sp.seqlens", "compute_ssmax_log_n(seqlens, n_pos,", "x = bag_mean(x, sp.bag)",
                 "x0_bigram = bag_mean(x0_bigram, sp.bag, dim=1)", "ve_planes = [bag_mean(plane, sp.bag)",
                 "smear_gate_out = ", "loss_per_token = bag_loss("]
        positions = [fwd.index(s) for s in order]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("window_masks: list | None = None, superpose=None):", fwd)
        self.assertEqual(fwd.count("self._loss("), 1)  # the record's loss outside the phase

    def test_trainer_reads_bags_in_the_phase_only(self):
        self.assertEqual(TRAINER.count("superpose.step_read_size(step, stage.batch_size"), 2)  # warmup and training
        self.assertIn("phase = superpose.in_phase(step)", TRAINER)
        self.assertIn("self.sampled.observe_only(step, rank_slice.rank, rank_slice.targets.numpy())", TRAINER)
        self.assertIn("window_masks=masks, superpose=sp).sum()", TRAINER)
        self.assertIn("self.ngram.skip_grad()", TRAINER)
        self.assertIn("| ({superpose.END + o for o in (-2, -1, 0, 1)} if superpose.ENABLED else set()))", TRAINER)
        self.assertIn("print0(superpose.describe(), console=True)", TRAINER)
        # the pinned upload buffers cover a phase microbatch's raw tokens (up to 131072 at s = 8, time budget)
        i = TRAINER.index("staged_tokens = mb_tokens + [superpose.raw_microbatch_tokens(")
        self.assertLess(i, TRAINER.index("staging = PinnedBatchStaging(max(max(staged_tokens)"))


if __name__ == "__main__":
    unittest.main()
