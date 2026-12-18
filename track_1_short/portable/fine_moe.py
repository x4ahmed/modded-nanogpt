"""Phase 4 idea 6: fine-grained experts, a bf16 loss test (RTX_MOE_EXPERTS=64 RTX_MOE_HIDDEN=128 RTX_MOE_TOPK=8).

#422's fused FP8 MoE kernels route top-1 only, tile the expert width by 256 and score at most 16 experts, so this path
runs the routed experts in plain bf16 torch instead, for training and validation alike:

  probs  = softmax(x @ router^T)                [T, E] fp32
  gate, expert = top-k(probs)                   [T, K], not renormalized (8 of 64 sum to ~1/8 at init: the control's
                                                 top-1 of 8 starts at ~1/8 too)
  rows   = the T*K (token, slot) pairs sorted by expert (stable), one grouped GEMM per projection
  out[t] = sum_k gate[t, k] * relu(x_t W_fc[e]^T)^2 W_proj[e]     (one bmm: fp32 accumulation over the K slots)

Active width per token K * 128 = 1024, the control's. Autograd differentiates it: moe_bank gets a normal .grad
(the trainer drops moe_bank from the in-place gradient buffers), the router gets the gate's and the aux loss's.
The time is not comparable with the control (bf16, not fp8, and no fused router): only the loss is judged.

check_fine_moe runs the op on this card against a per-expert fp32 loop, forward and every gradient, before training.
"""
import torch
import torch.nn.functional as F

from track_1_short.portable.config import MOE_EXPERTS, MOE_HIDDEN, MOE_TOPK

FINE = MOE_TOPK > 1   # the bf16 path replaces the fused FP8 op


def grouped_mm(a, b, offs):
    """a [M, k] rows sorted by group, b [G, k, n], offs [G] int32 cumulative row ends: a[group rows] @ b[group].
    torch._grouped_mm on CUDA; a loop on CPU (the unit tests), the same definition."""
    if a.is_cuda:
        return torch._grouped_mm(a, b, offs=offs)
    out, start = [], 0
    for g, end in enumerate(offs.tolist()):
        out.append(a[start:end] @ b[g])
        start = end
    return torch.cat(out)


def routed_bf16(x, router_w, w_fc, w_proj, topk: int):
    """x [T, d] bf16, router_w [E, d], w_fc / w_proj [E, h, d]: (out [T, d], probs [T, E] fp32, counts [E] int32)."""
    T, d = x.shape
    E = router_w.size(0)
    probs = torch.softmax(F.linear(x, router_w).float(), dim=-1)
    gate, expert = probs.topk(topk, dim=-1)                                   # [T, K]
    flat = expert.reshape(-1)                                                 # (token, slot) pairs, token-major
    counts = torch.zeros(E, dtype=torch.int32, device=x.device).scatter_add_(
        0, flat, torch.ones_like(flat, dtype=torch.int32))
    offs = counts.cumsum(0, dtype=torch.int32)
    perm = torch.argsort(flat.to(torch.int32), stable=True)                   # pair index of each sorted row
    xs = x.index_select(0, perm // topk)
    hidden = torch.relu(grouped_mm(xs, w_fc.transpose(1, 2), offs)).square()
    ys = grouped_mm(hidden, w_proj, offs)
    y = torch.empty_like(ys).index_copy(0, perm, ys).view(T, topk, d)        # back to (token, slot) order
    out = torch.bmm(gate.to(y.dtype).unsqueeze(1), y).squeeze(1)
    return out, probs, counts


def switch_aux(probs, counts, topk: int):
    """Switch load-balancing loss over the T*K assignments: E * sum_e f_e * P_e, 1 when balanced (as top-1's)."""
    E = probs.size(-1)
    return E * (counts.float() / counts.sum() * probs.mean(0)).sum()


def reference(x, router_w, w_fc, w_proj, topk: int):
    """fp32 experts, token by token over the chosen ones: the definition routed_bf16 must match. The router logits are
    the same bf16 linear, so both pick the same experts (a near-tie would otherwise flip on rounding alone)."""
    probs = torch.softmax(F.linear(x, router_w).float(), dim=-1)
    x, w_fc, w_proj = (t.float() for t in (x, w_fc, w_proj))
    gate, expert = probs.topk(topk, dim=-1)
    out = torch.zeros_like(x)
    for e in range(w_fc.size(0)):
        tok, slot = (expert == e).nonzero(as_tuple=True)
        if tok.numel():
            y = torch.relu(x[tok] @ w_fc[e].T).square() @ w_proj[e]
            out = out.index_add(0, tok, gate[tok, slot, None] * y)
    return out


def _rel(got, want) -> float:
    got, want = got.float(), want.float()
    if not bool(torch.isfinite(got).all()):
        return float("nan")
    return float((got - want).norm() / want.norm().clamp_min(1e-30))


def check_fine_moe(device="cuda", tokens: int = 2048, dim: int = 768, seed: int = 11, tol: float = 3e-2):
    """None if routed_bf16 matches the fp32 reference on this device (output and the gradients of x, router, w_fc and
    w_proj), else what differs. Router logits are scaled up so the top-k is decided well above bf16 noise."""
    g = torch.Generator(device=device).manual_seed(seed)
    E, h, K = MOE_EXPERTS, MOE_HIDDEN, MOE_TOPK
    x = torch.randn(tokens, dim, device=device, generator=g).bfloat16()
    r = (torch.randn(E, dim, device=device, generator=g) * 0.2).bfloat16()
    fc = (torch.randn(E, h, dim, device=device, generator=g) / dim ** 0.5).bfloat16()
    proj = (torch.randn(E, h, dim, device=device, generator=g) / h ** 0.5).bfloat16()
    dy = torch.randn(tokens, dim, device=device, generator=g)
    grads = {}
    for name, fn in (("bf16", routed_bf16), ("ref", reference)):
        leaves = [t.clone().requires_grad_() for t in (x, r, fc, proj)]
        out = fn(*leaves, K)
        out = out[0] if isinstance(out, tuple) else out
        (out.float() * dy).sum().backward()
        grads[name] = [out.detach()] + [t.grad for t in leaves]
    names = ("out", "dx", "drouter", "dw_fc", "dw_proj")
    report = {n: _rel(a, b) for n, a, b in zip(names, grads["bf16"], grads["ref"])}
    bad = {n: v for n, v in report.items() if not v <= tol}
    detail = " ".join(f"{n}={v:.3g}" for n, v in report.items())
    return (f"routed_bf16 != reference (tol {tol:g}): {detail}" if bad else None), detail


def proof_line() -> str:
    return f"RTX_MOE_FINE path=bf16 experts={MOE_EXPERTS} hidden={MOE_HIDDEN} topk={MOE_TOPK} active={MOE_TOPK * MOE_HIDDEN}"
