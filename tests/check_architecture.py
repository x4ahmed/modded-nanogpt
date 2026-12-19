"""Short numerical preflight before running the trainer on the candidate."""
import torch


def check_filter(widths):
    from track_1_short.portable.canon import Canon, reference, segment_ids

    # Nonzero filters exercise all four offsets, including singleton documents,
    # boundaries inside a tile and the partial tile at the end.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(42)
        for width in widths:
            x = torch.randn(99, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            cu = torch.tensor([0, 2, 3, 33, 90, 99, 99], device="cuda", dtype=torch.int32)
            ids = segment_ids(cu, len(x))
            w = (torch.randn(4, width, device="cuda") * 0.07).requires_grad_()
            dy = torch.randn_like(x)
            y = Canon.apply(x, w, ids)
            ref = reference(x.float(), w, ids)
            actual = torch.autograd.grad(y, (x, w), dy)
            expected = torch.autograd.grad(ref, (x, w), dy.float())
            for a, b in zip((y, *actual), (ref.bfloat16(), *expected)):
                torch.testing.assert_close(a, b, rtol=0.009, atol=3e-5)
            print(f"CHECK Canon forward and backward width={width} passed")


def check_packed():
    """Zero taps must recover the original packed projection and its gradients."""
    from track_1_short.perf.kernels.qkv_rope import PackedFP8QKV
    from track_1_short.portable.canon import segment_ids

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(42)
        t, width, h = 64, 768, 6
        ids = segment_ids(torch.tensor([0, 5, 21, t, t], device="cuda", dtype=torch.int32), t)
        for d in (64, 128):
            w = (rand(3*d*h, width) / 32).requires_grad_()
            x = rand(1, t, width).requires_grad_()
            f1 = torch.ones(t, d, device="cuda", dtype=x.dtype)
            f2 = torch.zeros_like(f1)
            one = torch.tensor(1., device="cuda")
            scale = one.clone().requires_grad_()
            ss = torch.zeros(h, device="cuda", requires_grad=True)
            ln = rand(t).float()
            wf = w.detach().to(torch.float8_e4m3fn)
            xf = x.detach()[0].to(torch.float8_e4m3fn)
            args = (x, w[:2*d*h], w[2*d*h:], wf, wf.T.contiguous(), one, scale, one, one,
                    f1, f2, h, False, d == 128, 64, xf, xf.T.contiguous(), ln, ss)
            dy = tuple(rand(t, h, d) for _ in range(3))
            params = (x, w, scale, ss)
            control = PackedFP8QKV(*args, None, None)
            expected = torch.autograd.grad(control, params, dy)
            taps = torch.zeros(4, 3*d*h, device="cuda", requires_grad=True)
            y = PackedFP8QKV(*args, taps, ids)
            got = torch.autograd.grad(y, (*params, taps), dy)
            torch.testing.assert_close(y, control, rtol=0., atol=0.)
            torch.testing.assert_close(got[:-1], expected, rtol=0.005, atol=0.001)
            assert got[-1].isfinite().all() and got[-1].abs().max() > 0
            print(f"CHECK Canon-B packed FP8 identity and gradients head_dim={d} passed")
