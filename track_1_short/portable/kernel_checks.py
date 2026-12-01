"""Start-up checks of PR #414 kernels that upstream verified offline on H100 only (GPU, eager, untimed).

check_cplm_lut_matches_plain: the CPLM CE kernels the trainer runs (the 256-entry-table LUT variant, cplm.py) must
reproduce the plain CPLM kernel byte for byte on this card -- losses, e5m2 gradient bytes, d p_copy, d a_sink -- at
every width the run uses. #414 asserts the same for the plain CE kernels at start-up (check_ce_lut_matches_plain), but
not for their CPLM patches, which carry the training loss and its gradient.
"""
import torch


def check_cplm_lut_matches_plain(widths, n_rows: int = 64, seed: int = 4242) -> str | None:
    """None if the LUT and plain CPLM kernels agree at every width, else which width and what differs."""
    from track_1_short.perf.kernels import cplm
    from track_1_short.perf.kernels.cross_entropy import (
        CE_KERNEL_BLOCK_SIZE, CE_LUT_ROWS, CE_LUT_SMEM, SOFTCAP_A, SOFTCAP_B, SOFTCAP_C,
    )
    dev = torch.device("cuda")
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    assert n_rows % CE_LUT_ROWS == 0
    for vocab in widths:
        for mode in ("realistic", "uniform"):
            if mode == "realistic":
                logits = (torch.randn(n_rows, vocab, device=dev, generator=g) * 4.0).clamp(-448, 448)
                logits = logits.to(torch.float8_e4m3fn)
            else:
                codes = torch.randint(0, 256, (n_rows, vocab), device=dev, generator=g, dtype=torch.uint8)
                logits = torch.where((codes & 0x7F) == 0x7F, codes & 0x80, codes).view(torch.float8_e4m3fn)
            copy = vocab // 3
            targets = torch.randint(0, vocab, (n_rows,), device=dev, generator=g, dtype=torch.int64)
            prefix = torch.randint(-1, vocab, (n_rows,), device=dev, generator=g, dtype=torch.int64)
            mtp = torch.tensor([1.0, 0.5, 0.25], device=dev)
            pw = torch.full((1,), 0.3, device=dev)
            p_copy = torch.rand(n_rows, device=dev, generator=g) * 0.5
            a_sink = torch.rand(n_rows, device=dev, generator=g)
            copy_col = torch.full((1,), copy, dtype=torch.int32, device=dev)
            outs = []
            for kernel, grid, smem in ((cplm.CPLM_CE_KERNELS[vocab], n_rows, vocab * 2),
                                       (cplm.CPLM_LUT_KERNELS[vocab], n_rows // CE_LUT_ROWS, CE_LUT_SMEM)):
                losses = torch.zeros(n_rows, device=dev)
                d_pc, d_as = torch.zeros_like(losses), torch.zeros_like(losses)
                grad = torch.zeros((n_rows, vocab), dtype=torch.float8_e5m2, device=dev)
                kernel((grid, 1, 1), (CE_KERNEL_BLOCK_SIZE, 1, 1),
                       (logits.view(torch.uint8), targets, mtp, prefix, pw, losses, grad, n_rows, 3,
                        SOFTCAP_A, SOFTCAP_B, SOFTCAP_C, 1.0, p_copy, a_sink, d_pc, d_as, copy_col), shared_mem=smem)
                torch.cuda.synchronize(dev)
                outs.append((losses, grad.view(torch.uint8), d_pc, d_as))
            names = ("losses", "gradient bytes", "d_p_copy", "d_a_sink")
            bad = [name for name, a, b in zip(names, *outs) if not torch.equal(a, b)]
            finite = all(bool(torch.isfinite(t).all()) for t in (outs[0][0], outs[0][2], outs[0][3]))
            if bad or not finite:
                return f"width {vocab} ({mode} logits): LUT != plain on {bad or 'nothing'}, plain finite={finite}"
    return None
