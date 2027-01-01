"""CPU tests of the adaptive continuation weight (branch experiment/adapt-cont-464, portable/adapt_cont.py,
RTX_ADAPT_CONT=1): the vectorized per-document Bayesian mixture against a loop, causality, the document restart, the
Bayes bound, the record's formula as the c = 1 expert, the knob checks and the wiring.

Run: python -m unittest discover -s tests -p 'test_adapt_cont_464.py' -v
"""
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short.portable import adapt_cont  # noqa: E402

CPLM = (ROOT / "track_1_short/perf/kernels/cplm.py").read_text(encoding="utf-8")
GPT = (ROOT / "track_1_short/model/gpt.py").read_text(encoding="utf-8")
TRAINER = (ROOT / "train_gpt_rtx.py").read_text(encoding="utf-8")
SCALES = (0.0, 0.5, 1.0, 1.5, 2.0)


def case(g, N=300, starts=(0, 37, 38, 120, 250)):
    q = torch.rand(N, generator=g) * 0.6 + 1e-4
    freq = (torch.rand(N, generator=g) < 0.5).float() * torch.rand(N, generator=g)
    best = torch.randint(0, 17, (N,), generator=g) * (torch.rand(N, generator=g) < 0.4)
    w = 0.5 * (best / 16.0) ** 2.5
    s = torch.tensor(starts)
    dstart = s[torch.searchsorted(s, torch.arange(N), right=True) - 1]
    return q, freq, w, dstart


def loop_mixture(q, freq, w, dstart, scales, prior_base):
    """Token by token: each expert's probability, the posterior from the earlier targets of the same document."""
    rest = (1 - prior_base) / (len(scales) - 1)
    prior = [prior_base if c == 1.0 else rest for c in scales]
    nll, log_w = [], None
    for i in range(q.numel()):
        if i == 0 or int(dstart[i]) != int(dstart[i - 1]) or int(dstart[i]) == i:
            log_w = [math.log(p) for p in prior]
        wk = [min(c * float(w[i]), adapt_cont.W_MAX) for c in scales]
        p = [(1 - a) * float(q[i]) + a * float(freq[i]) for a in wk]
        z = max(log_w)
        post = [math.exp(v - z) for v in log_w]
        nll.append(-math.log(sum(a * b for a, b in zip(post, p)) / sum(post)))
        log_w = [v + math.log(max(b, 1e-30)) for v, b in zip(log_w, p)]
    return torch.tensor(nll, dtype=torch.float64)


class MixtureTests(unittest.TestCase):
    def test_matches_the_loop(self):
        g = torch.Generator().manual_seed(0)
        q, freq, w, dstart = case(g)
        logp = adapt_cont.expert_log_probs(q, freq, w, SCALES)
        nll, post = adapt_cont.mixture(logp, dstart, adapt_cont.log_prior(SCALES, 0.5))
        torch.testing.assert_close(nll, loop_mixture(q, freq, w, dstart, SCALES, 0.5), rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(post.sum(1), torch.ones(q.numel(), dtype=torch.float64))

    def test_the_first_token_of_a_document_uses_the_prior(self):
        g = torch.Generator().manual_seed(1)
        q, freq, w, dstart = case(g)
        logp = adapt_cont.expert_log_probs(q, freq, w, SCALES)
        prior = adapt_cont.log_prior(SCALES, 0.5)
        _, post = adapt_cont.mixture(logp, dstart, prior)
        for s in (0, 37, 38, 120, 250):
            torch.testing.assert_close(post[s], prior.exp())

    def test_causal(self):
        g = torch.Generator().manual_seed(2)
        q, freq, w, dstart = case(g)
        prior = adapt_cont.log_prior(SCALES, 0.5)
        nll, _ = adapt_cont.mixture(adapt_cont.expert_log_probs(q, freq, w, SCALES), dstart, prior)
        for j in (10, 37, 130, 260):
            q2, f2, w2 = q.clone(), freq.clone(), w.clone()
            q2[j + 1:] = torch.rand(q.numel() - j - 1, generator=g)
            f2[j + 1:] = torch.rand(q.numel() - j - 1, generator=g)
            w2[j + 1:] = 0.5 * torch.rand(q.numel() - j - 1, generator=g)
            nll2, _ = adapt_cont.mixture(adapt_cont.expert_log_probs(q2, f2, w2, SCALES), dstart, prior)
            torch.testing.assert_close(nll2[:j + 1], nll[:j + 1], rtol=0, atol=0)

    def test_bayes_bound_per_document(self):
        """Sum over a document of the mixture NLL <= the best expert's sum - log its prior."""
        g = torch.Generator().manual_seed(3)
        q, freq, w, dstart = case(g, N=2000, starts=(0, 700, 1500))
        logp = adapt_cont.expert_log_probs(q, freq, w, SCALES)
        prior = adapt_cont.log_prior(SCALES, 0.5)
        nll, _ = adapt_cont.mixture(logp, dstart, prior)
        for lo, hi in ((0, 700), (700, 1500), (1500, 2000)):
            bound = (-logp[lo:hi].sum(0) - prior).min()
            self.assertLessEqual(float(nll[lo:hi].sum()), float(bound) + 1e-9)

    def test_experts_agree_without_a_match(self):
        g = torch.Generator().manual_seed(4)
        q, freq, _, dstart = case(g)
        w = torch.zeros_like(q)
        logp = adapt_cont.expert_log_probs(q, freq, w, SCALES)
        nll, _ = adapt_cont.mixture(logp, dstart, adapt_cont.log_prior(SCALES, 0.5))
        torch.testing.assert_close(nll, -q.double().log(), rtol=1e-12, atol=1e-12)

    def test_expert_one_is_the_record_formula(self):
        g = torch.Generator().manual_seed(5)
        q, freq, w, _ = case(g)
        p = (1 - w) * q + w * freq
        logp = adapt_cont.expert_log_probs(q, freq, w, SCALES)
        torch.testing.assert_close(logp[:, SCALES.index(1.0)], p.double().clamp_min(1e-30).log(), rtol=1e-6, atol=1e-6)
        self.assertLessEqual(float(logp.exp().max()), 1.0 + 1e-12)
        self.assertLessEqual(float((w[:, None] * torch.tensor(SCALES)).clamp(max=adapt_cont.W_MAX).max()), adapt_cont.W_MAX)

    def test_prior(self):
        p = adapt_cont.log_prior(SCALES, 0.5).exp()
        torch.testing.assert_close(p, torch.tensor([0.125, 0.125, 0.5, 0.125, 0.125], dtype=torch.float64))

    def test_knob_checks(self):
        for scales, prior in (((0.0, 0.5), 0.5), ((1.0,), 0.5), ((1.0, 1.0, 2.0), 0.5), ((1.0, 2.0), 1.0), ((-1.0, 1.0), 0.5)):
            with self.assertRaises(AssertionError):
                adapt_cont.validate(scales, prior)
        env = {**os.environ, "RTX_ADAPT_CONT": "1", "RTX_ADAPT_SCALES": "0,2"}
        r = subprocess.run([sys.executable, "-c", "import track_1_short.portable.adapt_cont"], cwd=ROOT, env=env,
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        env["RTX_ADAPT_SCALES"] = "0,0.5,1,1.5,2"
        r = subprocess.run([sys.executable, "-c", "import track_1_short.portable.adapt_cont as a; print(a.describe())"],
                           cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ADAPT_CONT run: validation continuation weight = Bayesian mixture per document of 5 experts", r.stdout)


class WiringTests(unittest.TestCase):
    def test_validation(self):
        self.assertIn("q_parts.append(p_t * (1.0 - alpha * (1.0 - asink)) + alpha * pc)", CPLM)
        self.assertIn("logp = adapt_cont.expert_log_probs(torch.cat(q_parts), freq, weight)", CPLM)
        self.assertIn("nll_mix, post = adapt_cont.mixture(logp, dstart, adapt_cont.log_prior(device=xf.device))", CPLM)
        self.assertIn("return nll_mix.to(nll_base.dtype)", CPLM)
        # knob off: the original return, and the base NLL line untouched
        self.assertIn("    return torch.cat(parts) if len(parts) > 1 else parts[0]", CPLM)
        self.assertIn("p = (1.0 - w) * p_t * (1.0 - alpha * (1.0 - asink)) + copy_mass", CPLM)
        # the continuation kernel is the record's
        self.assertIn("tl.store(WEIGHT + i, 0.5 * k * k * tl.sqrt(k))", CPLM)

    def test_model_and_trainer(self):
        self.assertIn('self.register_buffer("adapt_cont_diag"', GPT)
        self.assertIn("if portable_adapt_cont.ENABLED:", GPT)
        self.assertIn("print0(adapt_cont.describe(), console=True)", TRAINER)
        self.assertIn("uncompiled.adapt_cont_diag.zero_()", TRAINER)
        self.assertIn("ADAPT_CONT_DIAG tokens=", TRAINER)
        self.assertEqual(adapt_cont.diag_size(5), 16)


if __name__ == "__main__":
    unittest.main()
