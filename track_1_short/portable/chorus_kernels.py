"""Triton kernels of Chorus's fused gated add (RTX_CHORUS_FUSED=1; portable/chorus.py, option 2).

Forward, per token t and head h, over the read's v_dim channels (attention reads only those):
    aux[t, h, :] = g_ve[t, h] * ve[t, h, :v_dim] + g[t, h] * r[t, h, :]
Backward, from grad = d aux:
    d ve[t, h, :v_dim] = g_ve * grad (zero beyond v_dim), d r = g * grad,
    d g_ve[t, h] = sum(grad * ve[:v_dim]), d g[t, h] = sum(grad * r)
One pass over each tensor, fp32 math, bf16 stores. The unfused path writes the padded read, the product g * r, the gated
value embedding and their sum, and the backward its gradients and two separate row reductions. GPU only: chorus.py's
custom ops run the fp32 reference on the CPU, and check_fused_kernel compares the two at start-up.
"""
import torch
import triton
import triton.language as tl

BLOCK_T = 64


@triton.jit
def _forward_kernel(veg_ptr, ve_ptr, g_ptr, r_ptr, out_ptr, T, H: tl.constexpr, D: tl.constexpr, V: tl.constexpr,
                    BLOCK: tl.constexpr):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    d = tl.arange(0, V)
    m = t < T
    veg = tl.load(veg_ptr + t * H + h, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + t * H + h, mask=m, other=0.0).to(tl.float32)
    ve = tl.load(ve_ptr + t[:, None] * (H * D) + h * D + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    r = tl.load(r_ptr + t[:, None] * (H * V) + h * V + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    out = veg[:, None] * ve + g[:, None] * r
    tl.store(out_ptr + t[:, None] * (H * V) + h * V + d[None, :], out.to(tl.bfloat16), mask=m[:, None])


@triton.jit
def _backward_kernel(grad_ptr, veg_ptr, ve_ptr, g_ptr, r_ptr, d_veg_ptr, d_ve_ptr, d_g_ptr, d_r_ptr, T,
                     H: tl.constexpr, D: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    d = tl.arange(0, V)
    m = t < T
    grad = tl.load(grad_ptr + t[:, None] * (H * V) + h * V + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    veg = tl.load(veg_ptr + t * H + h, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + t * H + h, mask=m, other=0.0).to(tl.float32)
    ve = tl.load(ve_ptr + t[:, None] * (H * D) + h * D + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    r = tl.load(r_ptr + t[:, None] * (H * V) + h * V + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    tl.store(d_ve_ptr + t[:, None] * (H * D) + h * D + d[None, :], (veg[:, None] * grad).to(tl.bfloat16), mask=m[:, None])
    if V < D:  # the channels attention does not read get a zero gradient, as in the unfused path
        dz = tl.arange(0, D - V)
        tl.store(d_ve_ptr + t[:, None] * (H * D) + h * D + V + dz[None, :],
                 tl.zeros((BLOCK, D - V), dtype=tl.bfloat16), mask=m[:, None])
    tl.store(d_r_ptr + t[:, None] * (H * V) + h * V + d[None, :], (g[:, None] * grad).to(tl.bfloat16), mask=m[:, None])
    tl.store(d_veg_ptr + t * H + h, tl.sum(grad * ve, axis=1).to(tl.bfloat16), mask=m)
    tl.store(d_g_ptr + t * H + h, tl.sum(grad * r, axis=1).to(tl.bfloat16), mask=m)


def _shapes(ve_gate, ve, r, v_dim):
    T, H = ve_gate.shape
    D = ve.size(1) // H
    assert ve.shape == (T, H * D) and r.shape == (T, H * v_dim) and v_dim <= D and D & (D - 1) == 0
    assert v_dim & (v_dim - 1) == 0, "v_dim must be a power of two"
    return T, H, D


def gated_add_forward(ve_gate, ve, g, r, v_dim):
    T, H, D = _shapes(ve_gate, ve, r, v_dim)
    out = torch.empty((T, H * v_dim), dtype=torch.bfloat16, device=ve.device)
    _forward_kernel[(triton.cdiv(T, BLOCK_T), H)](ve_gate, ve, g, r, out, T, H=H, D=D, V=v_dim, BLOCK=BLOCK_T)
    return out


def gated_add_backward(grad, ve_gate, ve, g, r, v_dim):
    T, H, D = _shapes(ve_gate, ve, r, v_dim)
    assert grad.shape == r.shape
    d_veg = torch.empty((T, H), dtype=torch.bfloat16, device=ve.device)
    d_ve = torch.empty((T, H * D), dtype=torch.bfloat16, device=ve.device)
    d_g = torch.empty((T, H), dtype=torch.bfloat16, device=ve.device)
    d_r = torch.empty((T, H * v_dim), dtype=torch.bfloat16, device=ve.device)
    _backward_kernel[(triton.cdiv(T, BLOCK_T), H)](grad, ve_gate, ve, g, r, d_veg, d_ve, d_g, d_r, T,
                                                   H=H, D=D, V=v_dim, BLOCK=BLOCK_T)
    return d_veg.to(ve_gate.dtype), d_ve.to(ve.dtype), d_g.to(g.dtype), d_r.to(r.dtype)
