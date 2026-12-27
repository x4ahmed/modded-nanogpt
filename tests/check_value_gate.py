"""GPU check of the projection value gate (run by check_rtx5090.py when RTX_VALUE_GATE=1).

Compiled bf16 forward and backward against an fp64 reference at the port's head widths."""
import torch

from track_1_short.portable import value_gate as vg


def check_gate(device="cuda"):
    gen = torch.Generator(device="cpu").manual_seed(2609)
    step = torch.compile(vg.apply, dynamic=False)
    worst = 0.0
    for d, tokens in ((64, 4096), (128, 4096)):
        v = torch.randn(tokens, 6, d, generator=gen).to(device, torch.bfloat16).requires_grad_()
        w = (0.1 * torch.randn(6, 128, generator=gen)).to(device).requires_grad_()
        b = torch.randn(6, generator=gen).to(device).requires_grad_()
        out = step(v, w, b)
        dy = torch.randn(out.shape, generator=gen).to(device, torch.bfloat16)
        grads = torch.autograd.grad(out, (v, w, b), dy)
        vd, wd, bd = [t.detach().double().requires_grad_() for t in (v, w, b)]
        g = torch.sigmoid((vd * wd[:, :d]).sum(-1) + bd)
        ref = g[..., None] * vd
        want = torch.autograd.grad(ref, (vd, wd, bd), dy.double())
        for name, got, target in zip(("out", "dv", "dw", "db"), (out, *grads), (ref, *want)):
            err = ((got.double() - target).norm() / target.norm().clamp_min(1e-30)).item()
            worst = max(worst, err)
            if not err < 2e-2:
                raise RuntimeError(f"value gate d={d} {name} relative error {err:.3g}")
    print(f"[value-gate-check] compiled bf16 vs fp64, widths 64/128: max relative L2 error {worst:.3g}", flush=True)
