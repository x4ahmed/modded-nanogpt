"""Numerical GPU gate for the actual long-window packed projections, including a partial tile."""
import torch


def check_kernel():
    from track_1_short.perf.kernels.qkv_rope import PackedFP8QKV, qk_norm_rope_forward

    t, h, d = 48, 6, 128
    gen = torch.Generator(device="cuda").manual_seed(42)
    fp8 = torch.float8_e4m3fn
    # Identity input makes the packed projection known exactly, including FP8 rounding.
    x = torch.eye(t, d, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(3*h*d, d, generator=gen, device="cuda").to(fp8)
    wqk, wv = w.bfloat16().split((2*h*d, h*d))
    qk = wqk[:, :t].T.contiguous().view(t, 2*h, d)
    one = torch.ones((), device="cuda")
    theta = torch.randn(t, d//2, generator=gen, device="cuda").repeat_interleave(2, dim=-1)
    theta[:, 64:] = 0
    f1, f2 = theta.cos().bfloat16(), theta.sin().bfloat16()
    f2[:, 1::2].neg_()
    log_n = torch.linspace(-5.5, 2.0, t, device="cuda")
    slope = torch.linspace(-0.1, 0.1, h, device="cuda", requires_grad=True)
    offset = torch.linspace(-1.5, 1.5, t*h, device="cuda").view(h, t).requires_grad_()
    args = (qk, f1, f2, h, 64, False, True, log_n, slope)
    base = qk_norm_rope_forward(*args)
    zero = qk_norm_rope_forward(*args, demand_offset=torch.zeros_like(offset))
    torch.testing.assert_close(base, zero, rtol=0, atol=0)
    q, k, v = PackedFP8QKV(x, wqk, wv, w, w.T.contiguous(), one, one, one, one,
                           f1, f2, h, False, True, 64, x.to(fp8), x.T.contiguous().to(fp8),
                           log_n, slope, offset)
    torch.testing.assert_close(k, base[1], rtol=0, atol=0)
    torch.testing.assert_close(v, wv[:, :t].T.reshape_as(v), rtol=0, atol=0)
    normalized = torch.nn.functional.rms_norm(qk[:, :h].float(), (d,), eps=2**-23)
    flip = normalized.view(t, h, -1, 2).flip(-1).reshape_as(normalized)
    rotary = normalized * f1[:, None] + flip * f2[:, None]
    raw = 1 + log_n[:, None] * slope + offset.T
    ref = rotary * raw.clamp_min(0.25)[..., None]
    torch.testing.assert_close(q.float(), ref, atol=1e-5, rtol=0.005)
    upstream = torch.randn(q.shape, generator=gen, device="cuda").bfloat16()
    # Unchanged layers still use this autograd function with no token offsets.
    plain, _, _ = PackedFP8QKV(x, wqk, wv, w, w.T.contiguous(), one, one, one, one,
                               f1, f2, h, False, True, 64, x.to(fp8), x.T.contiguous().to(fp8),
                               log_n, slope, None)
    torch.testing.assert_close(plain, base[0], rtol=0, atol=0)
    ref_base = rotary * (1 + log_n[:, None] * slope).clamp_min(.25)[..., None]
    torch.testing.assert_close(torch.autograd.grad(plain, slope, upstream),
                               torch.autograd.grad(ref_base, slope, upstream.float()), atol=2e-4, rtol=2e-5)
    expected = torch.autograd.grad(ref, (offset, slope), upstream.float())
    actual = torch.autograd.grad(q, (offset, slope), upstream)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-5)
    assert (raw < 0.25).any() and not actual[0][raw.T < 0.25].count_nonzero()
    print("DEMAND_KERNEL_CHECK init=exact qkv=pass clamp=pass gradients=pass")
