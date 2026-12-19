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
