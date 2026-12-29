"""GPU check of the Chorus fp8 read on every GPU of the node, before any timed run.

    python records/track_1_short/2026-12-28_ChorusOn422/gpu_check.py     (from the repository root)

Per GPU, at one rank's shapes (16 x 1024 tokens of the 768-wide n-gram vector z; P_2 [768, 768], P_8 [384, 768]):
1. torch._scaled_mm (track_1_short/chorus.py F8Linear) against the same quantization multiplied in fp32 (the CPU
   emulation): forward, dz and dP within 2% relative L2;
2. the fp8 read against the bf16 proj read with the same weights: forward within 6%, gradients within 10%
   (fp8 rounding, the bounds of the CPU tests);
3. a zero P gives an exactly zero read (step 0 = #422).
Exits non-zero on any failure: do not start a run then.
"""
import os
import sys

sys.path[0] = os.getcwd()  # the repository root, not this folder (its files must not shadow the stdlib)
import torch

from track_1_short import chorus

TOKENS, DIM, H, HD = 16 * 1024, 768, 6, 128


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def check(device, tokens=TOKENS) -> list[str]:
    gen = torch.Generator(device="cpu").manual_seed(0)
    z = torch.randn(1, tokens, DIM, generator=gen).bfloat16()
    head = torch.randn(1, tokens, 6, generator=gen).bfloat16()
    gate = (0.5 * torch.randn(H, 12, generator=gen)).bfloat16()
    seed = torch.randn(1, tokens, H, HD, generator=gen)
    problems = []
    for v_dim in (128, 64):
        w = (0.05 * torch.randn(H * v_dim, DIM, generator=gen)).bfloat16()
        outs = {}
        for name, dev, fp8 in (("gpu fp8", device, True), ("cpu fp8", "cpu", True), ("gpu proj", device, False)):
            zd, wd = z.to(dev).detach().requires_grad_(), w.to(dev).detach().requires_grad_()  # fresh leaves per path
            model = type("M", (), {"chorus_mode": "fp8" if fp8 else "proj"})()
            prep = chorus.prepare(model, zd)
            out = chorus.read(zd, head.to(dev), gate.to(dev), ("fp8", wd) if fp8 else wd, HD, prep)
            (out.float() * seed.to(dev)).sum().backward()
            outs[name] = [t.detach().float().cpu() for t in (out, zd.grad, wd.grad)]
        for part, gpu, emu, bf in zip(("out", "dz", "dP"), outs["gpu fp8"], outs["cpu fp8"], outs["gpu proj"]):
            if not rel(gpu, emu) < 0.02:
                problems.append(f"v_dim {v_dim} {part}: _scaled_mm vs emulation {rel(gpu, emu):.4f}")
            if not rel(gpu, bf) < (0.06 if part == "out" else 0.10):
                problems.append(f"v_dim {v_dim} {part}: fp8 vs bf16 proj {rel(gpu, bf):.4f}")
        zero = torch.zeros_like(w, device=device)
        model = type("M", (), {"chorus_mode": "fp8"})()
        out = chorus.read(z.to(device), head.to(device), gate.to(device), ("fp8", zero), HD, chorus.prepare(model, z.to(device)))
        if out.abs().max().item() != 0.0:
            problems.append(f"v_dim {v_dim}: zero P gives a nonzero read")
    return problems


def main():
    count = torch.cuda.device_count()
    assert count >= 1, "no GPU"
    failed = False
    for i in range(count):
        problems = check(torch.device("cuda", i))
        name = torch.cuda.get_device_name(i)
        print(f"chorus gpu_check cuda:{i} {name}: {'ok' if not problems else 'FAIL ' + '; '.join(problems)}")
        failed |= bool(problems)
    if failed:
        sys.exit(1)
    print(f"chorus gpu_check ok on {count} GPUs")


if __name__ == "__main__":
    main()
