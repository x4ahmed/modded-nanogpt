"""GPU check of #466's Geo kernels on this card (run on the RTX 5090: python tests/check_geo.py).

Runs track_1_short/optim/geo.finish on random banks in the port's one-process shapes (MoE [80, 1024, 512] with
8 experts, dense [8, 2048, 512]) and compares the written fp32 master with the fp64 reference
(portable/geo_reference.py), for reader and writer gains that differ, for the plain proposal (gains 1) and for a
plain writer. Prints GEO_CHECK status=pass|fail with the worst error relative to the size of the update.
"""
from pathlib import Path
import sys
import types

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short.optim import geo  # noqa: E402
from track_1_short.portable.geo_reference import geo_reference  # noqa: E402

TOLERANCE = 2e-3  # ||kernel - reference|| / ||P - W|| per matrix


def split(w):
    bits = w.cpu().numpy().view(np.uint32)
    hi = torch.from_numpy((bits >> 16).astype(np.uint16)).cuda()
    lo = torch.from_numpy((bits & 0xFFFF).astype(np.uint16)).cuda()
    return hi, lo


def join(hi, lo):
    bits = (hi.cpu().numpy().astype(np.uint32) << 16) | lo.cpu().numpy().astype(np.uint32)
    return torch.from_numpy(bits.view(np.float32))


def case(label, shape, gains, seed):
    count, rows, dim = shape
    experts = 8 if label == "moe_bank" else 1
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(shape, generator=g) * 0.02
    scale = torch.rand(count, 1, 1, generator=g) * 0.05 + 0.005
    d = torch.randn(shape, generator=g) * 0.02 * scale + (torch.rand(count, 1, 1, generator=g) - 0.5) * 0.1 * w
    p = (w + d).float()
    hi, lo = split(w)
    bank = types.SimpleNamespace(label=label, p_slice=hi.view(torch.bfloat16), mantissa=lo, rank=0,
                                 scratch=torch.empty(4 * count * rows * dim // geo.BLOCK, device="cuda"),
                                 geo=torch.tensor(gains, dtype=torch.float32, device="cuda"))
    geo.finish(bank, p.cuda().contiguous())
    torch.cuda.synchronize()
    got = join(hi, lo).double()
    ref = geo_reference(w, p, gains, experts)
    step = (p.double() - w.double()).flatten(1).norm(dim=1)
    err = (got - ref).flatten(1).norm(dim=1) / step
    return float(err.max())


def main():
    cases = [("moe_bank", (80, 1024, 512), (0.25, 0.7, 0.5, 0.55)),
             ("mlp_bank", (8, 2048, 512), (0.1875, 0.7, 0.375, 0.7)),
             ("mlp_bank", (8, 2048, 512), (0.25, 0.625, 1.0, 1.0)),
             ("moe_bank", (80, 1024, 512), (1.0, 1.0, 1.0, 1.0))]
    worst = 0.0
    for i, (label, shape, gains) in enumerate(cases):
        err = case(label, shape, gains, 100 + i)
        worst = max(worst, err)
        print(f"GEO_CHECK case {label} {list(shape)} gains {list(gains)} max_update_err {err:.2e}", flush=True)
    ok = worst < TOLERANCE
    print(f"GEO_CHECK status={'pass' if ok else 'fail'} max_update_err={worst:.2e} tolerance={TOLERANCE:g}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
