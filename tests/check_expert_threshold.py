"""Candidate-only smoke checks for the many-to-many FP8 interface and untimed BF16 evaluation."""
import torch

from track_1_short.perf.kernels import moe_mlp as mm
from track_1_short.perf.kernels.expert_threshold import combine
from track_1_short.portable import expert_threshold as et


@torch.no_grad()
def check_routes():
    torch.manual_seed(422)
    n, d = 2048, 768
    logits = torch.randn(n, 8, device="cuda")
    cutoff = torch.linspace(-1, 3, 8, device="cuda")
    src, dest, gate, *_ = et.training_routes(logits, cutoff, torch.tensor(False, device="cuda"))
    y = torch.randn(src.numel(), d, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn_like(y[:n])
    valid = src < n
    token = src[valid].long()
    for weights in (None, gate):
        ref = torch.zeros(n, d, device="cuda")
        values = y[valid].float()
        if weights is not None:
            values *= weights[valid, None]
        ref.index_add_(0, token, values)
        # Index-add can visit the experts in any order. Allow final BF16 rounding.
        torch.testing.assert_close(combine(y, dest, weights).float(), ref, atol=1e-5, rtol=.004)
    scale = torch.full((1,), 2.**-6, device="cuda")
    g, gt, dg = mm._grad_gather_quant_impl(grad, y, src, gate, scale, by_slot=True)
    ref = torch.zeros_like(y, dtype=torch.float32)
    ref[valid] = grad[token].float()
    torch.testing.assert_close(dg, (ref * y.float()).sum(1), atol=3e-5, rtol=1e-5)
    expected = (ref * gate[:, None] / scale).to(torch.float8_e5m2).float()
    torch.testing.assert_close(g.float(), expected, rtol=0, atol=0)
    torch.testing.assert_close(gt.float(), expected.T, rtol=0, atol=0)

    # Reference validation evaluates all experts, even for tokens with zero or eight assignments.
    logits[0].fill_(-10)
    logits[1].fill_(10)
    up = torch.randn(8, 1024, d, device="cuda", dtype=torch.bfloat16) * .025
    down = torch.randn_like(up) * .025
    ref = torch.zeros(n, d, device="cuda")
    for e in range(8):
        out = (grad @ up[e].T).relu().square() @ down[e]
        ref += out.float() * (logits[:, e].sigmoid() * (logits[:, e] > cutoff[e]))[:, None]
    actual = et.evaluate(grad, logits, cutoff, up, down).float()
    assert actual[0].count_nonzero() == 0 and actual[1].count_nonzero() > 0
    assert (actual - ref).norm() < .015 * ref.norm(), "ET validation mismatch"
    print("CHECK ET dispatch, sum, gradient, transpose and uncapped validation passed")
