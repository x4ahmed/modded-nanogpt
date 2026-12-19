"""Numerical gate for the actual fused BF16 CoRM path on the RTX node."""
import torch
import torch.nn.functional as F

from track_1_short.portable.contrastive import contrastive_logits


def check_scores():
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(42)
        # Include the partial block and the first-step all-zero reference.
        x = torch.randn(513, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = (torch.randn(576, 768, device="cuda") * 0.01).requires_grad_()
        temp = torch.tensor(1.3, device="cuda", requires_grad=True)
        for mean in (torch.zeros_like(w[0]), torch.randn_like(w[0])):
            actual, _ = contrastive_logits(x, w.bfloat16(), mean, temp)
            rows = F.layer_norm(x, (768,))
            packed = F.linear(rows, w.bfloat16()).float().view(-1, 9, 64)
            key, q = F.normalize(packed, dim=-1).split((1, 8), dim=1)
            ref = F.linear(mean.bfloat16(), w[64:].bfloat16()).float().view(8, 64)
            expected = ((q * key).sum(-1) - (F.normalize(ref, dim=-1) * key).sum(-1)) * (temp / 8.)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-7)
            g = torch.randn_like(actual)
            got = torch.autograd.grad(actual, (x, w, temp), g)
            want = torch.autograd.grad(expected, (x, w, temp), g)
            for a, b in zip(got, want):
                error = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1.e-9)
                if not error.item() < 0.005:
                    raise RuntimeError(f"CoRM relative gradient error {error.item()}")
    print("CHECK CoRM forward and gradients vs independent torch operations passed")
