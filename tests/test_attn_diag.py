"""CPU tests for track_1_short/portable/attn_diag.py (tools/attn_diagnostic.py's statistics)."""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from track_1_short.portable import attn_diag as ad  # noqa: E402
from track_1_short.portable.attention import _build_document_block_mask, document_ids_from_seqlens  # noqa: E402

BOS = 99


def make_batch(T=256, seed=0, vocab=12):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, vocab, (T,), generator=g)
    starts = torch.tensor([0, 37, 41, 130, 200])
    tokens[starts] = BOS
    cum = torch.full((8,), T, dtype=torch.int32)
    cum[0] = 0
    cum[1:len(starts)] = starts[1:].to(torch.int32)
    doc = document_ids_from_seqlens(cum, T)
    return tokens, doc, g


def reference(q, k, v, scale, doc_tok, tokens, qpos, window, paired):
    """Dense masked attention over all L positions, metrics by plain loops."""
    r = 2 if paired else 1
    L, Hl, _ = q.shape
    doc_layer = doc_tok.repeat_interleave(r)
    i = torch.arange(L)
    mask = (i[:, None] >= i[None, :]) & (i[:, None] - i[None, :] <= window) & (doc_layer[:, None] == doc_layer[None, :])
    s = torch.einsum("ihd,jhd->hij", q.double(), k.double()) * scale
    p = torch.softmax(s.masked_fill(~mask, float("-inf")), -1)  # [Hl, L, L]
    y = torch.einsum("hij,jhd->ihd", p, v.double())
    starts = ad.token_doc_starts(doc_tok) | (tokens == BOS)
    H = r * Hl
    out = {name: [0.0] * H for name in ad.SUM_KEYS}
    for qp in qpos.tolist():
        qt = qp // r
        keys = [j for j in range(L) if mask[qp, j]]
        for hl in range(Hl):
            h = (qp % 2) * Hl + hl if paired else hl
            pr = p[hl, qp]
            ent = -sum(pr[j].item() * math.log(pr[j].item()) for j in keys if pr[j] > 0)
            out["queries"][h] += 1
            out["entropy"][h] += ent
            out["entropy_norm"][h] += ent / math.log(max(len(keys), 2))
            out["top1"][h] += max(pr[j].item() for j in keys)
            for j in keys:
                kt = j // r
                d = qt - kt
                w = pr[j].item()
                out["dist"][h] += w * d
                b = max(bi for bi, e in enumerate(ad.DIST_EDGES) if d >= e)
                out[ad.BUCKET_NAMES[b]][h] += w
                if starts[kt]:
                    out["sink"][h] += w
                if d > 0 and tokens[kt] == tokens[qt]:
                    out["dup"][h] += w
                    out["dup_chance"][h] += 1 / len(keys)
                if d > 0 and kt >= 1 and not starts[kt] and tokens[kt - 1] == tokens[qt]:
                    out["induction"][h] += w
                    out["induction_chance"][h] += 1 / len(keys)
                if paired and (j % 2) != (qp % 2):
                    out["cross"][h] += w
    return out, y[qpos]


class AttnDiagTest(unittest.TestCase):
    def check(self, paired, window, chunk):
        tokens, doc, g = make_batch()
        T, Hl, dqk, dv = tokens.numel(), 3, 16, 8
        L = 2 * T if paired else T
        q, k, v = (torch.randn(L, Hl, d, generator=g) for d in (dqk, dqk, dv))
        qtok = ad.sample_queries(doc, 40, g)
        qpos = ad.layer_positions(qtok, paired)
        sums, y = ad.head_stats(q, k, v, 0.7, doc, tokens, qpos, window, paired, bos_id=BOS, chunk=chunk)
        ref, y_ref = reference(q, k, v, 0.7, doc, tokens, qpos, window, paired)
        for name in ad.SUM_KEYS:
            torch.testing.assert_close(sums[name], torch.tensor(ref[name], dtype=torch.float64), rtol=1e-4, atol=1e-5,
                                       msg=name)
        torch.testing.assert_close(y.double(), y_ref, rtol=1e-4, atol=1e-5)

    def test_normal(self):
        self.check(paired=False, window=20, chunk=7)

    def test_paired(self):
        self.check(paired=True, window=20, chunk=5)

    def test_window_wider_than_docs(self):
        self.check(paired=False, window=300, chunk=64)

    def test_mask_matches_block_mask(self):
        tokens, doc, g = make_batch()
        for paired in (False, True):
            doc_layer = doc.repeat_interleave(2) if paired else doc
            bm = _build_document_block_mask(doc_layer, 9)
            qpos = ad.layer_positions(ad.sample_queries(doc, 50, g), paired)
            idx, valid = ad.window_keys(qpos, doc_layer, 9)
            raw = qpos[:, None] - torch.arange(10)[None, :]
            ref = bm.mask_mod(0, 0, qpos[:, None].expand_as(idx), idx) & (raw >= 0)
            self.assertTrue(torch.equal(ref, valid))

    def test_queries_skip_doc_starts(self):
        tokens, doc, g = make_batch()
        qtok = ad.sample_queries(doc, 10_000, g)
        self.assertFalse(ad.token_doc_starts(doc)[qtok].any())
        self.assertEqual(qtok.numel(), int((~ad.token_doc_starts(doc)).sum()))

    def test_head_writes_match_module_tail(self):
        g = torch.Generator().manual_seed(3)
        Q, H, dv, D = 5, 4, 8, 12
        y, v = torch.randn(Q, H, dv, generator=g), torch.randn(Q, H, dv, generator=g)
        alpha, gate = torch.randn(Q, H, generator=g), torch.rand(Q, H, generator=g)
        o_w = torch.randn(D, H * dv, generator=g)
        w = ad.head_writes(y, o_w, v=v, xsa_alpha=alpha, gate=gate)
        # CausalSelfAttention's tail, line for line (B = 1, T = Q)
        yy = y[None]
        dot = (yy * v[None]).sum(-1, keepdim=True)
        denom = v[None].square().sum(-1, keepdim=True).clamp_min(1e-8)
        yy = yy - torch.tanh(alpha).view(1, Q, H, 1) * (dot / denom) * v[None]
        yy = yy * gate.view(1, Q, H, 1)
        out = torch.nn.functional.linear(yy.reshape(1, Q, H * dv), o_w)[0]
        torch.testing.assert_close(w.sum(1), out, rtol=1e-5, atol=1e-5)

    def test_module_heads_paired_order(self):
        # layer position 2t + s, layer head p -> module head s * Hl + p (the record's V reshape)
        T, H, dv = 4, 6, 2
        v_mod = torch.randn(T, H, dv)
        v_layer = v_mod.reshape(2 * T, H // 2, dv)
        self.assertTrue(torch.equal(ad.module_heads(v_layer, True), v_mod))


if __name__ == "__main__":
    unittest.main()
