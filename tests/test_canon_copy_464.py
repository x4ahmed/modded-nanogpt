"""CPU tests of the canonical copy mass (branch experiment/canon-copy-464, portable/canon_copy.py, RTX_CANON_COPY=1).

The kernels need Triton (GPU: tests/check_canon_copy.py); here the renormalized target probability is checked against
the explicitly masked and renormalized full distribution, the references against brute force, and the wiring from the
source. Run: python -m unittest discover -s tests -p 'test_canon_copy_464.py' -v
"""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short.portable import canon_copy  # noqa: E402

CPLM = (ROOT / "track_1_short/perf/kernels/cplm.py").read_text(encoding="utf-8")
GPT = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
TRAINER = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")


def row_case(g, V=40, n_src=12, n_cont=5, n_drop=9, target_dropped=False):
    """One validation row, everything explicit: LM logits over V + 1 columns (the last is <copy>), the pointer's sources
    and attention (plus the sink), the continuation's tied tokens, the weight w, the dropped set and the target."""
    copy = V
    logits = torch.randn(V + 1, generator=g, dtype=torch.float64) * 2
    dropped = torch.zeros(V, dtype=torch.bool)
    dropped[torch.randperm(V, generator=g)[:n_drop]] = True
    allowed = (~dropped).nonzero().view(-1)
    banned = dropped.nonzero().view(-1)
    y = int(banned[0]) if target_dropped else int(allowed[torch.randint(len(allowed), (1,), generator=g)])
    src = torch.randint(V, (n_src,), generator=g)
    src[:3] = y                                       # the pointer and the continuation can hit the target
    fill = banned if len(banned) else allowed
    src[3:6] = fill[:3]                               # and dropped tokens
    att = torch.rand(n_src + 1, generator=g, dtype=torch.float64).softmax(0)   # [0] = sink
    cont = torch.cat([torch.tensor([y, y]), fill[:2], torch.randint(V, (n_cont - 4,), generator=g)])
    w = float(torch.rand((), generator=g)) * 0.5
    return dict(V=V, copy=copy, logits=logits, dropped=dropped, y=y, src=src, att=att, cont=cont, w=w)


def explicit(c):
    """The mixture as a full distribution over the real vocabulary, masked and renormalized."""
    V, logits = c["V"], c["logits"].clone()
    logits[:V][c["dropped"]] = -60.0                  # the record's fill (cplm_loss)
    p_lm = logits.softmax(0)
    alpha = p_lm[c["copy"]]
    p_t = p_lm[:V] / (1 - alpha)
    a_sink = c["att"][0]
    ptr = torch.zeros(V, dtype=torch.float64).index_add(0, c["src"], c["att"][1:])
    cont = torch.bincount(c["cont"], minlength=V).double() / len(c["cont"])
    w = c["w"]
    p = (1 - w) * (p_t * (1 - alpha * (1 - a_sink)) + alpha * ptr) + w * cont
    base = float(p[c["y"]])                           # the trainer without the knob: the mass stays on dropped tokens
    p_masked = torch.where(c["dropped"], 0.0, p)
    return base, float(p_masked[c["y"]] / p_masked.sum()), float(p.sum()), dict(
        p_t=p_t, alpha=alpha, a_sink=a_sink, ptr=ptr, cont=cont)


def formula(c, parts):
    y, dropped = c["y"], c["dropped"]
    args = [torch.tensor([float(v)], dtype=torch.float64) for v in (
        parts["p_t"][y], parts["alpha"], parts["a_sink"], parts["ptr"][y], parts["cont"][y], c["w"],
        parts["p_t"][dropped].sum(), parts["ptr"][dropped].sum(), parts["cont"][dropped].sum())]
    return canon_copy.renormalized(*args, torch.tensor([bool(dropped[y])]))


class RenormalizationTests(unittest.TestCase):
    def test_matches_the_explicitly_masked_distribution(self):
        g = torch.Generator().manual_seed(0)
        for _ in range(200):
            c = row_case(g)
            base, renorm, total, parts = explicit(c)
            self.assertAlmostEqual(total, 1.0, places=12)
            p_new, *_ = formula(c, parts)
            self.assertAlmostEqual(float(p_new), renorm, delta=1e-12 * max(1.0, renorm))
            self.assertGreaterEqual(float(p_new), base * (1 - 1e-12), "a canonical target can only gain")

    def test_a_dropped_target_gets_nothing(self):
        g = torch.Generator().manual_seed(1)
        c = row_case(g, target_dropped=True)
        _, renorm, _, parts = explicit(c)
        p_new, *_ = formula(c, parts)
        self.assertEqual(renorm, 0.0)
        self.assertEqual(float(p_new), 0.0)

    def test_no_dropped_mass_changes_nothing(self):
        g = torch.Generator().manual_seed(2)
        c = row_case(g, n_drop=0)
        c["src"][3:6] = c["y"]
        c["cont"][2:4] = c["y"]
        base, renorm, _, parts = explicit(c)
        p_new, lost_lm, lost_ptr, lost_cont = formula(c, parts)
        self.assertAlmostEqual(float(p_new), base, places=14)
        self.assertEqual(float(lost_lm + lost_ptr + lost_cont), 0.0)

    def test_lost_parts_add_to_the_dropped_mass(self):
        g = torch.Generator().manual_seed(3)
        c = row_case(g)
        _, _, _, parts = explicit(c)
        _, lost_lm, lost_ptr, lost_cont = formula(c, parts)
        w, alpha, a_sink, d = c["w"], parts["alpha"], parts["a_sink"], c["dropped"]
        p = (1 - w) * (parts["p_t"] * (1 - alpha * (1 - a_sink)) + alpha * parts["ptr"]) + w * parts["cont"]
        self.assertAlmostEqual(float(lost_lm + lost_ptr + lost_cont), float(p[d].sum()), places=13)
        self.assertGreater(float(lost_ptr), 0.0)
        self.assertGreater(float(lost_cont), 0.0)
        self.assertLess(float(lost_lm), 1e-20, "the record's -60 fill leaves the LM almost nothing on dropped tokens")


    def test_rows_without_lost_mass_keep_the_trainers_exact_value(self):
        g = torch.Generator().manual_seed(6)
        n = 4096
        p_t, alpha, asink, pc, freq = (torch.rand(n, generator=g) for _ in range(5))
        alpha, w = alpha * 0.3, 0.5 * torch.rand(n, generator=g) ** 4
        copy_mass = (1.0 - w) * alpha * pc + w * freq                    # cplm_loss, verbatim
        p = (1.0 - w) * p_t * (1.0 - alpha * (1.0 - asink)) + copy_mass
        zero = torch.zeros(n)
        p_new, *_ = canon_copy.renormalized(p_t, alpha, asink, pc, freq, w, zero, zero, zero, torch.zeros(n, dtype=torch.bool))
        self.assertTrue(torch.equal(p_new, p), "bit for bit: the gain of such a row is exactly 0")


class ReferenceTests(unittest.TestCase):
    def test_only_the_pointer_can_lose_mass_under_a_correct_mask(self):
        """A correct mask drops only pairs the text never contains. The continuation proposes x[j] after a match with
        x[j - 1] == x[i], a pair the document contains, so it loses nothing; the pointer copies any earlier token."""
        g = torch.Generator().manual_seed(7)
        V, N = 30, 400
        x = torch.randint(V, (N + 1,), generator=g)
        for _ in range(20):                                   # repeated spans, so the continuation has matches
            s = int(torch.randint(0, N - 40, (1,), generator=g))
            d = int(torch.randint(s + 10, N - 10, (1,), generator=g))
            x[d:d + 8] = x[s:s + 8]
        occurs = torch.zeros(V, V, dtype=torch.bool)
        occurs[x[:-1], x[1:]] = True
        dropped = ~occurs                                     # the largest correct mask for this text
        inp, tgt = x[:-1], x[1:]
        dstart = torch.zeros(N, dtype=torch.long)
        freq, weight, d_cont = canon_copy.continuation_reference(inp, tgt, dstart, dropped)
        self.assertGreater(int((weight > 0).sum()), 50)
        self.assertEqual(float(d_cont.abs().max()), 0.0)
        q, k = torch.randn(N, 8, generator=g), torch.randn(N, 8, generator=g)
        _, d_ptr = canon_copy.pointer_reference(q, k, torch.zeros(N), inp, tgt, dstart, 128, dropped)
        self.assertGreater(float(d_ptr.mean()), 0.05)
        self.assertFalse(bool(dropped[inp, tgt].any()), "a correct mask never drops a target")

    def test_mask_bits_read_like_the_trainer(self):
        V = 64
        bits = torch.zeros(V, V, dtype=torch.bool)
        bits[3, 0] = bits[3, 7] = bits[3, 8] = bits[5, 63] = True
        packed = torch.zeros(V, V // 8, dtype=torch.uint8)
        for a, b in bits.nonzero().tolist():
            packed[a, b >> 3] |= 1 << (b & 7)
        self.assertTrue(torch.equal(canon_copy.mask_bits(packed), bits))

    def test_pointer_reference_matches_a_loop(self):
        g = torch.Generator().manual_seed(4)
        N, d, L, V = 96, 16, 32, 20
        q, k = torch.randn(N, d, generator=g), torch.randn(N, d, generator=g)
        s0 = torch.randn(N, generator=g)
        x = torch.randint(V, (N,), generator=g)
        y = torch.randint(V, (N,), generator=g)
        starts = torch.tensor([0, 17, 50, 51, 80])
        dstart = starts[torch.searchsorted(starts, torch.arange(N), right=True) - 1]
        dropped = torch.rand(V, V, generator=g) < 0.3
        pc, dp = canon_copy.pointer_reference(q, k, s0, x, y, dstart, L, dropped, chunk=40)
        for i in range(N):
            js = [j for j in range(int(dstart[i]), i) if j >= (i // L) * L - L]
            scores = torch.tensor([float(s0[i])] + [float(q[i] @ k[j]) * d ** -0.5 for j in js]).softmax(0)
            want_p = sum(float(a) for a, j in zip(scores[1:], js) if x[j] == y[i])
            want_d = sum(float(a) for a, j in zip(scores[1:], js) if dropped[x[i], x[j]])
            self.assertAlmostEqual(float(pc[i]), want_p, places=5)
            self.assertAlmostEqual(float(dp[i]), want_d, places=5)

    def test_continuation_reference_on_a_known_sequence(self):
        #          0  1  2  3  4  5  6  7  8  9
        x = torch.tensor([5, 1, 2, 3, 9, 1, 2, 3, 7, 1])
        y = torch.cat([x[1:], torch.tensor([2])])
        dstart = torch.zeros(10, dtype=torch.long)
        dropped = torch.zeros(10, 10, dtype=torch.bool)
        dropped[3, 9] = True                           # 9 cannot follow 3
        freq, weight, drop = canon_copy.continuation_reference(x, y, dstart, dropped)
        # i = 7 ("1 2 3"): the suffix 1 2 3 ends at j - 1 = 3 (length 3), continuation x[4] = 9 (dropped after 3)
        self.assertAlmostEqual(float(weight[7]), 0.5 * (3 / 16) ** 2.5, places=7)
        self.assertEqual(float(freq[7]), 0.0)          # y[7] = 7, not 9
        self.assertEqual(float(drop[7]), 1.0)
        # i = 9 ("1"): suffix 1 ends at 1 and at 5 (length 1): continuations 2, 2; y[9] = 2
        self.assertEqual(float(freq[9]), 1.0)
        self.assertEqual(float(drop[9]), 0.0)
        # a document boundary at 4 hides everything before it
        dstart2 = torch.tensor([0, 0, 0, 0, 4, 4, 4, 4, 4, 4])
        freq2, weight2, _ = canon_copy.continuation_reference(x, y, dstart2, dropped)
        self.assertEqual(float(weight2[7]), 0.0)


class WiringTests(unittest.TestCase):
    def test_validation_uses_the_drop_kernels_only_with_the_knob(self):
        self.assertIn("if canon_copy.ENABLED:\n        # PORTABLE canonical copy mass", CPLM)
        self.assertIn("torch.ops.nanogpt.cplm_continuation_drop(input_seq, target_seq, dstart, m.canon_mask)", CPLM)
        self.assertIn("copy_drop_mass(q, k, m.copy_k_sink, input_seq, target_seq, seqlens, block, m.canon_mask)", CPLM)
        # knob off: the original continuation launch and the original NLL
        self.assertIn("        _continuation[(xf.size(0),)](input_seq.contiguous(), target_seq.contiguous(), dstart, freq, weight)", CPLM)
        self.assertIn("parts.append(nll_new if canon_copy.ENABLED else nll)", CPLM)
        # the new NLL is built from the trainer's own row quantities
        self.assertIn("p_t, alpha, asink, pc, freq[lo:hi], w, d_lm, d_ptr[lo:hi], d_cont[lo:hi], t_drop)", CPLM)
        self.assertIn("t_drop = dropped.gather(1, target_seq[lo:hi, None])[:, 0]", CPLM)

    def test_drop_kernels_repeat_the_originals(self):
        # the continuation's matching loop and the pointer's validity mask are the originals' lines
        orig = CPLM.split("def _continuation(X, Y, START, FREQ, WEIGHT):")[1].split("tl.store(FREQ")[0]
        new = CPLM.split("def _continuation_drop(")[1].split("tl.store(FREQ")[0]
        for line in ("prev = tl.load(X + j - d - 1, match & (j > start + d), other=-1)",
                     "match = match & (prev == tl.load(X + i - d, i >= start + d, other=-2))",
                     "keep = (length == depth) & (depth > 0)",
                     "hits = tl.where(depth > best, 0, hits) + tl.sum((token == tl.load(Y + i)).to(tl.int32), 0)"):
            self.assertIn(line, orig)
            self.assertIn(line, new)
        ptr = CPLM.split("def _copy_drop_kernel(")[1].split("@torch.library.custom_op")[0]
        self.assertIn("valid = (offs_n[None, :] < offs_m[:, None]) & (doc_k[None, :] == doc_q[:, None]) & (offs_n[None, :] >= band_lo)", ptr)
        self.assertIn("BM, BN, nw, ns = _copy_tiles(D, L, is_dk=False)", CPLM.split("def cplm_copy_drop(")[1])

    def test_model_and_trainer(self):
        self.assertIn("if portable_canon_copy.ENABLED:\n            # PORTABLE canonical copy mass", GPT)
        self.assertIn('self.register_buffer("canon_copy_diag"', GPT)
        self.assertIn("print0(canon_copy.describe(), console=True)", TRAINER)
        self.assertIn("uncompiled.canon_copy_diag.zero_()", TRAINER)
        self.assertIn("CANON_COPY_DIAG tokens=", TRAINER)
        self.assertEqual(len(canon_copy.DIAG_FIELDS), 11)
        self.assertEqual(canon_copy.DIAG_FIELDS[-1], "ptr_check")
        self.assertIn("((lost_ptr + lost_cont) > 0).double().sum()", CPLM)


if __name__ == "__main__":
    unittest.main()
