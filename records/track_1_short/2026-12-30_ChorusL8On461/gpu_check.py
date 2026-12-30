"""GPU check of the Chorus lean read on every GPU of the node, before the pool (seconds).

    python records/track_1_short/2026-12-30_ChorusL8On461/gpu_check.py     (from the repository root)

Per GPU (as the current device: glue_fp8_t is a Triton kernel), at one rank's largest shapes (24 x 2048 tokens;
P [256, 512], 4 heads x 64), on layer 8's aux_v (chorus.value_add):
1. on the GPU (torch._scaled_mm, the static e4m3 gradient, glue_fp8_t) against the same quantization in fp32 on the
   CPU: forward and every gradient within 2% relative L2;
2. against the exact read in fp32 (same weights): forward within 6%, gradients within 10%;
3. a zero P gives exactly the parent's aux_v (step 0 = #461).
Exits non-zero on any failure.
"""
import os
import sys

sys.path[0] = os.getcwd()  # the repository root, not this folder
import torch
import torch.nn.functional as F

from track_1_short import chorus

TOKENS, DIM, H, HD, V = 24 * 2048, 512, 4, 128, 64
PARTS = ("out", "dz", "d ve_gate", "d ve", "dP", "d gate")


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def exact_read(ve_gate, ve_view, z, head, gate, w):
    g = 2 * torch.sigmoid(F.linear(torch.cat([head, z[..., :6]], -1), gate)).view(*z.shape[:2], H, 1)
    return ve_gate * ve_view[..., :V] + g * F.linear(z, w).view(*z.shape[:2], H, V)


def check(device, tokens=TOKENS):
    if device.type == "cuda":
        import track_1_short.perf.kernels.mlp  # noqa: F401  registers nanogpt::glue_fp8_t (gpt.py does in a run)
    gen = torch.Generator().manual_seed(0)
    z = torch.randn(1, tokens, DIM, generator=gen).bfloat16()
    head = torch.randn(1, tokens, 6, generator=gen).bfloat16()
    ve_gate = (2 * torch.sigmoid(torch.randn(1, tokens, H, 1, generator=gen))).bfloat16()
    ve_view = torch.randn(1, tokens, H, HD, generator=gen).bfloat16()
    gate = (0.5 * torch.randn(H, 12, generator=gen)).bfloat16()
    w = (0.05 * torch.randn(H * V, DIM, generator=gen)).bfloat16()
    seed = 0.01 * torch.randn(1, tokens, H, V, generator=gen)
    outs = {}
    for name, dev in (("gpu", device), ("cpu", torch.device("cpu")), ("exact", device)):
        dtype = torch.float32 if name == "exact" else torch.bfloat16
        zd, gd, vd, wd, gw = [t.to(dev, dtype).detach().requires_grad_() for t in (z, ve_gate, ve_view, w, gate)]
        hd = head.to(dev, dtype)
        if name == "exact":
            out = exact_read(gd, vd, zd, hd, gw, wd)
        else:
            out = chorus.value_add(None, gd, vd, zd, hd, gw, ("fp8", wd), HD, chorus.prepare(None, zd))
        (out.float() * seed.to(dev)).sum().backward()
        outs[name] = [t.detach().float().cpu() for t in (out, zd.grad, gd.grad, vd.grad, wd.grad, gw.grad)]
    problems = []
    for part, gpu, emu, ex in zip(PARTS, outs["gpu"], outs["cpu"], outs["exact"]):
        if not rel(gpu, emu) < 0.02:
            problems.append(f"{part}: GPU vs emulation {rel(gpu, emu):.4f}")
        if not rel(gpu, ex) < (0.06 if part == "out" else 0.10):
            problems.append(f"{part}: lean vs exact {rel(gpu, ex):.4f}")
    zdev = z.to(device)
    zero = chorus.value_add(None, ve_gate.to(device), ve_view.to(device), zdev, head.to(device), gate.to(device),
                            ("fp8", torch.zeros_like(w, device=device)), HD, chorus.prepare(None, zdev))
    if not torch.equal(zero, (ve_gate.to(device) * ve_view.to(device))[..., :V]):
        problems.append("zero P does not give the parent's aux_v")
    return problems


def main():
    count = torch.cuda.device_count()
    assert count >= 1, "no GPU"
    failed = False
    for i in range(count):
        with torch.cuda.device(i):
            problems = check(torch.device("cuda", i))
        print(f"chorus gpu_check cuda:{i} {torch.cuda.get_device_name(i)}: {'ok' if not problems else 'FAIL ' + '; '.join(problems)}")
        failed |= bool(problems)
    if failed:
        sys.exit(1)
    print(f"chorus gpu_check ok on {count} GPUs")


if __name__ == "__main__":
    main()
