"""Start-up checks of PR #414 kernels that upstream verified offline on H100 only (GPU, eager, untimed).

check_moe_kernels: every kernel of the routed fp8 MoE (dispatch, gathers, the grouped GEMMs, the weight gradient, the dx
combine) against torch on the same fp8 inputs. The 48b9c66 smoke found the MoE's dx non-finite on the RTX 5090 (forward
and bank gradient finite); a grouped GEMM that fails is moved to a cuBLAS per-expert fallback and checked again.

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


# ---------------------------------------------------------------------------------------------------------------------
# The MoE's grouped fp8 kernels (perf/kernels/moe_mlp.py), one by one, against torch on the same fp8 inputs.

def _rel(got, want) -> float:
    got, want = got.float(), want.float()
    if not bool(torch.isfinite(got).all()):
        return float("nan")
    return float((got - want).norm() / want.norm().clamp_min(1e-30))


def moe_kernel_report(experts: int | None = None, hidden: int | None = None, dim: int = 768, tokens: int = 4096, seed: int = 7,
                      device: str = "cuda"):
    """{kernel: (ok, detail)} for every kernel of one routed MoE forward + backward on random data. References are fp32
    torch on the kernels' own fp8 inputs, so only accumulation order and the output rounding separate them."""
    from track_1_short.perf.kernels import moe_mlp as mm
    if hidden is None:
        from track_1_short.model.moe import MOE_HIDDEN
        hidden = MOE_HIDDEN
    if experts is None:   # the run's own count (RTX_MOE_EXPERTS), so the fused router is checked at its lanes
        from track_1_short.model.moe import MOE_EXPERTS
        experts = MOE_EXPERTS
    dev = torch.device(device)
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    E, H, D, T, R = experts, hidden, dim, tokens, mm.BLOCK_M
    e4, e5 = torch.float8_e4m3fn, torch.float8_e5m2
    report = {}

    def check(name, got, want, tol, exact_t=None):
        rel = _rel(got, want)
        transposed = True if exact_t is None else torch.equal(exact_t[0].view(torch.uint8), exact_t[1].view(torch.uint8).T)
        ok = rel == rel and rel <= tol and transposed
        report[name] = (ok, f"rel={rel:.3g} tol={tol:g}" + ("" if exact_t is None else f" transposed_equal={transposed}"))

    # routing: skewed, expert E-1 empty
    expert = torch.randint(0, E - 1, (T,), device=dev, generator=g)
    expert[: T // 3] = 0
    dest, src, offs, tile_expert, counts = mm.moe_dispatch(expert, E)
    M = src.numel()
    row_expert = tile_expert.long().repeat_interleave(R)
    want_counts = torch.bincount(expert, minlength=E)
    ok = (torch.equal(counts.long(), want_counts) and torch.equal(src[dest.long()].long(), torch.arange(T, device=dev))
          and bool((row_expert[dest.long()] == expert).all()))
    report["dispatch"] = (ok, f"counts={counts.tolist()} offs={offs.tolist()}")

    def quant(t, fmt, scale):
        limit = 448.0 if fmt == e4 else 57344.0
        return (t.float() / scale).clamp(-limit, limit).to(fmt)

    def per_expert(a, w_rows, n):
        """fp32 a[row] @ w_rows[e(row)].T for every padded row, w_rows [E * n, K]."""
        out = torch.zeros(M, n, device=dev)
        for e in range(E):
            rows = (row_expert == e).nonzero(as_tuple=True)[0]
            if rows.numel():
                out[rows] = a.float()[rows] @ w_rows[e * n:(e + 1) * n].float().T  # fp32 first: no fp8 indexing
        return out

    x = torch.randn(T, D, device=dev, generator=g).bfloat16()
    x_scale = torch.full((1,), 2.0 ** -4, device=dev)
    x_f8, x_t = mm.gather_quant_dual(x, src, x_scale)
    x_rows = torch.cat([x, x.new_zeros(1, D)])[src.long()]
    check("gather_x", x_f8.float(), quant(x_rows, e4, x_scale).float(), 1e-6, (x_f8, x_t))

    w1 = torch.randn(E * H, D, device=dev, generator=g) * 0.03
    w2 = torch.randn(E * H, D, device=dev, generator=g) * 0.03            # down_row: W2[e] as [h, D]
    w1s = (w1.view(E, -1).abs().amax(1) / 448).float()
    w2s = (w2.view(E, -1).abs().amax(1) / 448).float()
    w1_f8 = (w1.view(E, H, D) / w1s[:, None, None]).to(e4).view(E * H, D)
    w2_f8 = (w2.view(E, H, D) / w2s[:, None, None]).to(e4).view(E * H, D)
    w1_cols = w1_f8.view(E, H, D).transpose(1, 2).contiguous().view(E * D, H)   # W1[e].T [D, h], stacked
    w2_cols = w2_f8.view(E, H, D).transpose(1, 2).contiguous().view(E * D, H)
    dq_w1 = w1s[row_expert][:, None]
    dq_w2 = w2s[row_expert][:, None]

    post_scale = torch.full((1,), 0.25, device=dev)
    amax = torch.zeros(1, device=dev)
    post_f8, post_t = mm.grouped_linear_relu_square(x_f8, w1_f8, tile_expert, w1s, x_scale, H, forward=True,
                                                    post_scale=post_scale, amax=amax)
    pre = (per_expert(x_f8, w1_f8, H) * dq_w1 * x_scale).bfloat16()
    post_ref = torch.relu(pre).square()
    check(f"lrs_forward{'(torch)' if True in mm.LRS_TORCH_FALLBACK else ''}", post_f8.float(),
          quant(post_ref, e4, post_scale).float(), 5e-2, (post_f8, post_t))

    y = mm.grouped_mm(post_f8, w2_cols, tile_expert, w2s, post_scale, D)
    check(f"mm_forward_e4m3{'(cublas)' if e4 in mm.MM_TORCH_FALLBACK else ''}", y,
          per_expert(post_f8, w2_cols, D) * dq_w2 * post_scale, 2e-2)

    grad = torch.randn(T, D, device=dev, generator=g).bfloat16()
    gate = torch.rand(T, device=dev, generator=g)
    g_scale = torch.full((1,), 2.0 ** -6, device=dev)
    g_f8, g_t, ds = mm.grad_gather_quant(grad, y, src, gate, g_scale)
    valid = (src < T)
    g_rows = torch.cat([grad.float() * gate[:, None], grad.new_zeros(1, D).float()])[src.long()]
    check("gather_g", g_f8.float(), quant(g_rows, e5, g_scale).float(), 1e-6, (g_f8, g_t))
    ds_ref = (torch.cat([grad.float(), grad.new_zeros(1, D).float()])[src.long()] * y.float()).sum(1) * valid
    check("gate_grad", ds * valid, ds_ref, 1e-3)

    dpre_scale = torch.full((1,), 2.0 ** -6, device=dev)
    damax = torch.zeros(1, device=dev)
    dpre_f8, dpre_t = mm.grouped_linear_relu_square(g_f8, w2_f8, tile_expert, w2s, g_scale, H, forward=False,
                                                    aux=post_f8, post_scale=post_scale, amax=damax,
                                                    dpre_scale=dpre_scale)
    acc = per_expert(g_f8, w2_f8, H) * dq_w2 * g_scale
    dpre_ref = (2.0 * acc * torch.sqrt(post_f8.float() * post_scale)).bfloat16()
    check(f"lrs_backward{'(torch)' if False in mm.LRS_TORCH_FALLBACK else ''}", dpre_f8.float(),
          quant(dpre_ref, e5, dpre_scale).float(), 5e-2, (dpre_f8, dpre_t))

    dx_pad = mm.grouped_mm(dpre_f8, w1_cols, tile_expert, w1s, dpre_scale, D)
    check(f"mm_backward_e5m2{'(cublas)' if e5 in mm.MM_TORCH_FALLBACK else ''}", dx_pad,
          per_expert(dpre_f8, w1_cols, D) * dq_w1 * dpre_scale, 2e-2)

    dw = torch.zeros(E * H, D, device=dev, dtype=torch.bfloat16)
    mm._grouped_weight_grad_impl(dpre_t, x_t, offs, dpre_scale, x_scale, E, out=dw,
                                 acc_flag=torch.zeros(1, device=dev, dtype=torch.int32))
    dw_ref = torch.zeros(E * H, D, device=dev)
    ends = offs.tolist()
    for e in range(E):
        lo, hi = (ends[e - 1] if e else 0), ends[e]
        if hi > lo:
            dw_ref[e * H:(e + 1) * H] = dpre_t[:, lo:hi].float() @ x_t[:, lo:hi].float().T
    check("dw", dw, dw_ref * dpre_scale * x_scale, 2e-2)
    from track_1_short.portable.config import MOE_FUSED_ACCUM
    if MOE_FUSED_ACCUM and dev.type == "cuda":
        # A nonzero starting value catches overwrite, including for the empty expert.
        direct = torch.full_like(dw, 0.12345, dtype=torch.float32)
        expected = direct.clone()
        flag = torch.zeros(1, device=dev, dtype=torch.int32)
        for _ in range(2):
            mm._grouped_weight_grad_impl(dpre_t, x_t, offs, dpre_scale, x_scale, E, out=direct, acc_flag=flag)
            expected.add_(dw)
        report["dw_direct"] = (torch.equal(direct, expected), "two additions vs BF16 dW + FP32 sum")

    dlogits = torch.randn(T, E, device=dev, generator=g)
    router = (torch.randn(E, D, device=dev, generator=g) * 0.01).bfloat16()
    dx = mm.dx_combine(dx_pad, dest, dlogits, router)
    check("dx_combine", dx, dx_pad.float()[dest.long()] + dlogits @ router.float(), 1e-2)
    if dev.type == "cuda":
        # At initialization W2 is zero. Exercise all three fused ops with nonzero
        # gradients here, before warmup, in addition to #422's first-use checks.
        probs, top, idx, *_ = mm._routefront(x, router, x_scale, -1)
        p_ref = (x @ router.T).float().softmax(-1)
        check("routefront", probs, p_ref, 1e-6)
        post = torch.tensor(0.75, device=dev)
        dp = torch.randn(T, E, device=dev, generator=g)
        # Reuse the skewed dispatch to cover padding and an empty expert.
        _, _, dl, dpost = mm._gate_vjp(grad, y, src, top * post, g_scale, dest, probs, idx, dp, post, top)
        ds_token = ds_ref[dest.long()]
        dgate = dp.scatter_add(1, idx[:, None], (ds_token * post)[:, None])
        dl_ref = p_ref * (dgate - (p_ref * dgate).sum(-1, keepdim=True))
        check("fused_gate", dl, dl_ref, 5e-3)
        check("fused_post", dpost, (ds_token * top).sum(), 5e-3)
        routed = mm._routed_op(dpre_f8, w1_cols, tile_expert, w1s, dpre_scale, src, dest, dl, router)
        check("routed_dx", routed, dx_pad.float()[dest.long()] + dl.float() @ router.float(), 1e-2)
    return report


def check_moe_kernels(print0=lambda message, console=False: print(message, flush=True)) -> str | None:
    """Every MoE kernel against torch on this card. A failing grouped GEMM (mm_*, lrs_*) is moved to its torch / cuBLAS
    fallback (moe_mlp.MM_TORCH_FALLBACK, LRS_TORCH_FALLBACK) and checked again; anything else that fails is returned
    (None = all good). The [moe-check] lines say which path each kernel runs: '(cublas)' / '(torch)' = the fallback."""
    from track_1_short.perf.kernels import moe_mlp as mm
    report = moe_kernel_report()
    for name, (ok, detail) in report.items():
        print0(f"[moe-check] {name} {'ok' if ok else 'FAIL'} {detail}", console=True)
    # kernel -> (the fallback set it joins, its key there)
    options = {"mm_forward_e4m3": (mm.MM_TORCH_FALLBACK, torch.float8_e4m3fn),
               "mm_backward_e5m2": (mm.MM_TORCH_FALLBACK, torch.float8_e5m2),
               "lrs_forward": (mm.LRS_TORCH_FALLBACK, True), "lrs_backward": (mm.LRS_TORCH_FALLBACK, False)}
    fallback = [name for name, (ok, _) in report.items() if not ok and name in options]
    if fallback:
        for name in fallback:
            options[name][0].add(options[name][1])
        print0(f"[moe-check] {', '.join(fallback)} -> torch / cuBLAS per expert segment; checking again", console=True)
        report = moe_kernel_report()
        for name, (ok, detail) in report.items():
            print0(f"[moe-check] {name} {'ok' if ok else 'FAIL'} {detail}", console=True)
    bad = [f"{name} ({detail})" for name, (ok, detail) in report.items() if not ok]
    return "; ".join(bad) or None
