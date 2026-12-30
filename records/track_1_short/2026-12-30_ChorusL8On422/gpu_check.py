"""GPU check of the Chorus lean read on every GPU of the node, before any timed run.

    python records/track_1_short/2026-12-30_ChorusL8On422/gpu_check.py     (from the repository root)

Per GPU, at one rank's shapes (16 x 1024 tokens; layer 8: P [384, 768], values 6 heads x 64), on layer 8's aux_v
(g_ve * ve + g * P z, 64 wide per head, track_1_short/chorus.py value_add):
1. lean on the GPU (torch._scaled_mm, the e4m3 gradient at the fixed scale, #422's glue_fp8_t transposes) against the
   same quantization multiplied in fp32 on the CPU: forward and every gradient within 2% relative L2;
2. lean against the exact read (CHORUS=proj math in fp32, same weights): forward within 6%, gradients within 10%
   (fp8 rounding; on the RTX 5090 the static gradient was closer to exact than fp8's e5m2, 3.8% vs 5.7%);
3. a zero P gives exactly #422's aux_v (step 0 = #422).
Exits non-zero on any failure: do not start a run then.
"""
import os
import sys

sys.path[0] = os.getcwd()  # the repository root, not this folder (its files must not shadow the stdlib)
import torch

from track_1_short import chorus

TOKENS, DIM, H, HD, V = 16 * 1024, 768, 6, 128, 64


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def check(device, tokens=TOKENS) -> list[str]:
    if device.type == "cuda":
        import track_1_short.perf.kernels.mlp  # noqa: F401  registers nanogpt::glue_fp8_t (gpt.py does in a run)
    gen = torch.Generator(device="cpu").manual_seed(0)
    z = torch.randn(1, tokens, DIM, generator=gen).bfloat16()
    head = torch.randn(1, tokens, 6, generator=gen).bfloat16()
    ve_gate = (2 * torch.sigmoid(torch.randn(1, tokens, H, 1, generator=gen))).bfloat16()
    ve_view = torch.randn(1, tokens, H, HD, generator=gen).bfloat16()
    gate = (0.5 * torch.randn(H, 12, generator=gen)).bfloat16()
    w = (0.05 * torch.randn(H * V, DIM, generator=gen)).bfloat16()
    seed = 0.05 * torch.randn(1, tokens, H, V, generator=gen)
    outs = {}
    for name, dev, mode in (("gpu lean", device, "lean"), ("cpu lean", "cpu", "lean"), ("exact", device, "proj")):
        dtype = torch.float32 if mode == "proj" else torch.bfloat16
        leaves = [t.to(dev, dtype).detach().requires_grad_() for t in (z, ve_gate, ve_view, w, gate)]  # fresh per path
        zd, gd, vd, wd, gw = leaves
        model = type("M", (), {"chorus_mode": mode})()
        weight = ("fp8", wd) if mode == "lean" else wd
        if mode == "lean":
            out = chorus.value_add(model, gd, vd, zd, head.to(dev, dtype), gw, weight, HD, chorus.prepare(model, zd))
        else:  # the exact read, sliced to the 64 channels attention reads
            out = gd * vd[..., :V] + chorus.read(zd, head.to(dev, dtype), gw, wd, HD)[..., :V]
        (out.float() * seed.to(dev)).sum().backward()
        outs[name] = [t.detach().float().cpu() for t in [out] + [x.grad for x in leaves]]
    problems = []
    parts = ("out", "dz", "d ve_gate", "d ve", "dP", "d gate")
    for part, gpu, emu, exact in zip(parts, outs["gpu lean"], outs["cpu lean"], outs["exact"]):
        if not rel(gpu, emu) < 0.02:
            problems.append(f"{part}: GPU vs emulation {rel(gpu, emu):.4f}")
        if not rel(gpu, exact) < (0.06 if part == "out" else 0.10):
            problems.append(f"{part}: lean vs exact {rel(gpu, exact):.4f}")
    model = type("M", (), {"chorus_mode": "lean"})()
    zdev = z.to(device)
    out = chorus.value_add(model, ve_gate.to(device), ve_view.to(device), zdev, head.to(device), gate.to(device),
                           ("fp8", torch.zeros_like(w, device=device)), HD, chorus.prepare(model, zdev))
    if not torch.equal(out, (ve_gate.to(device) * ve_view.to(device))[..., :V]):
        problems.append("zero P does not give #422's aux_v")
    return problems


def main():
    count = torch.cuda.device_count()
    assert count >= 1, "no GPU"
    failed = False
    for i in range(count):
        with torch.cuda.device(i):  # Triton (glue_fp8_t) launches on the current device; a run sets it per rank
            problems = check(torch.device("cuda", i))
        name = torch.cuda.get_device_name(i)
        print(f"chorus gpu_check cuda:{i} {name}: {'ok' if not problems else 'FAIL ' + '; '.join(problems)}")
        failed |= bool(problems)
    if failed:
        sys.exit(1)
    print(f"chorus gpu_check ok on {count} GPUs (lean)")


if __name__ == "__main__":
    main()
