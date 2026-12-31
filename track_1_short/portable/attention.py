"""FlexAttention in place of the record's Hopper-only FA3 build and flat_vjp kernels: exact document-causal window masks.

The record (PR #461) calls, per attention layer, FA3 varlen or its flat_vjp Triton kernels with
    causal=True, window_size=(window, 0) over cu_seqlens, and a backward window window_bwd <= window,
i.e. query t attends to keys s of the same document (segment) with t - window <= s <= t; a narrower backward rebuilds P
from the forward's LSE and drops the far keys without renormalizing (PR #371's estimator). model/gpt.py layer_windows
gives every layer's (window, window_bwd) in tokens: the short layers 384 -> 256 or less on the truncated stages, the long
layers 896 -> 640 and >= 1024 -> 1024 from step one of a long window, the paired layers their own reach in doubled
positions (forward = backward). The same masks as FlexAttention BlockMasks: same segment, causal, q - kv <= window.
Paired-head layers double the token positions (and the segment boundaries), as the record's paired call does.

The masks MUST be built outside the compiled model and passed in (build_layer_masks): building a BlockMask inside
torch.compile traced its argsort into a Triton sort that overflowed SM120's shared memory (rtx-local-v1).

Narrower backward: FlexAttention's backward recomputes P from the saved LSE (and D from the saved output) under the
mask_mod it re-applies. So a mask with window_bwd < window reads its window from a device scalar (LiveWindow), which the
trainer narrows between the forward and loss.backward() (enter_backward); a block counts as full only if it lies wholly
inside the narrower window, so mask_mod runs wherever the two windows differ. Unequal query/key and value head widths
are native to FlexAttention.

Carried over from the #414/#422 port (pr422-moe-baseline), generalized from one truncated short window to any layer.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask

BLOCK_SIZE = 128


def _dense_to_ordered(dense_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Selected columns first in ascending order, unselected after. Eager only (see the module doc)."""
    num_blocks = dense_mask.sum(dim=-1, dtype=torch.int32)
    indices = dense_mask.argsort(dim=-1, descending=True, stable=True).to(torch.int32)
    return num_blocks[None, None].contiguous(), indices[None, None].contiguous()


class LiveWindow:
    """A mask's window as a device scalar its mask_mod reads: `forward_tokens` for the forward, then enter_backward()
    narrows it to `backward_tokens` for loss.backward() (see the module docstring)."""

    def __init__(self, forward_tokens: int, backward_tokens: int, device: torch.device):
        assert 0 <= backward_tokens < forward_tokens
        self.forward_tokens, self.backward_tokens = forward_tokens, backward_tokens
        self.tokens = torch.tensor(forward_tokens, dtype=torch.int32, device=device)

    @torch.no_grad()
    def enter_backward(self):
        """Between the forward and its backward. Through .data: autograd saved this tensor for the backward, and
        changing it between the two passes is the point, so its version counter must not move."""
        self.tokens.data.fill_(self.backward_tokens)


def _build_document_block_mask(document_ids: Tensor, window_tokens: int,
                               live_window: LiveWindow | None = None) -> BlockMask:
    """Same document, causal, q - kv <= window. With `live_window` (window_tokens = its forward window) the mask_mod
    reads the window from its device scalar, and full blocks are those inside its backward window."""
    assert document_ids.ndim == 1
    assert document_ids.numel() % BLOCK_SIZE == 0
    assert window_tokens >= 0

    num_tokens = document_ids.numel()
    num_blocks = num_tokens // BLOCK_SIZE
    block = torch.arange(num_blocks, dtype=torch.int32, device=document_ids.device)
    q0 = (block * BLOCK_SIZE)[:, None]
    q1 = q0 + BLOCK_SIZE - 1
    k0 = (block * BLOCK_SIZE)[None, :]
    k1 = k0 + BLOCK_SIZE - 1

    docs_low = document_ids.view(-1, BLOCK_SIZE)[:, 0].contiguous()
    docs_high = document_ids.view(-1, BLOCK_SIZE)[:, -1].contiguous()
    document_any = (docs_low[:, None] <= docs_high) & (docs_high[:, None] >= docs_low)
    document_all = (docs_low[:, None] == docs_high) & (docs_high[:, None] == docs_low)

    causal_any = q1 >= k0
    causal_all = q0 > k1
    window_any = q0 - k1 <= window_tokens
    window_all = q1 - k0 <= (window_tokens if live_window is None else live_window.backward_tokens)
    block_any = causal_any & window_any & document_any
    block_all = causal_all & window_all & document_all

    partial_num, partial_indices = _dense_to_ordered(block_any & ~block_all)
    full_num, full_indices = _dense_to_ordered(block_all)

    if live_window is None:
        def document_causal_window(_batch, _head, q_idx, kv_idx):
            return (
                (q_idx >= kv_idx)
                & (q_idx - kv_idx <= window_tokens)
                & (document_ids[q_idx] == document_ids[kv_idx])
            )
    else:
        assert live_window.forward_tokens == window_tokens
        live = live_window.tokens

        def document_causal_window(_batch, _head, q_idx, kv_idx):
            return (
                (q_idx >= kv_idx)
                & (q_idx - kv_idx <= live)
                & (document_ids[q_idx] == document_ids[kv_idx])
            )

    return BlockMask.from_kv_blocks(
        partial_num,
        partial_indices,
        full_num,
        full_indices,
        BLOCK_SIZE=BLOCK_SIZE,
        mask_mod=document_causal_window,
        seq_lengths=(num_tokens, num_tokens),
    )


def document_ids_from_seqlens(seqlens: Tensor, num_tokens: int) -> Tensor:
    """[num_tokens] segment id of every token, from the packed cumulative boundaries the loader makes
    (cu_seqlens: starts with 0, padded with num_tokens). Padding boundaries fall in a discarded slot."""
    document_starts = torch.zeros(num_tokens + 1, dtype=torch.int32, device=seqlens.device)
    boundaries = seqlens[1:].to(torch.int64).clamp(max=num_tokens)
    document_starts.scatter_add_(0, boundaries, torch.ones_like(boundaries, dtype=document_starts.dtype))
    return document_starts.cumsum(0)[:num_tokens].to(torch.int32)


@torch.no_grad()
def build_layer_masks(seqlens: Tensor, num_tokens: int, windows: list[int], windows_bwd: list[int],
                      attention_layers, paired_layers) -> tuple[list, list[LiveWindow]]:
    """One BlockMask per layer (None where the layer has no attention), from model/gpt.py layer_windows: windows[i] /
    windows_bwd[i] in tokens, in doubled positions on paired layers. Layers with the same (paired, window, backward
    window) share one mask. Returns the masks and the live windows to narrow before the backward. Eager, outside compile."""
    document_ids = document_ids_from_seqlens(seqlens, num_tokens)
    paired_ids = None
    built: dict[tuple[bool, int, int], BlockMask] = {}
    live: list[LiveWindow] = []
    masks = [None] * len(windows)
    for i in attention_layers:
        paired = i in paired_layers
        fw, bw = windows[i], windows_bwd[i]
        assert bw <= fw, f"layer {i}: backward window {bw} wider than its forward window {fw}"
        key = (paired, fw, bw)
        if key not in built:
            if paired and paired_ids is None:
                paired_ids = document_ids.repeat_interleave(2)
            ids = paired_ids if paired else document_ids
            window = LiveWindow(fw, bw, seqlens.device) if bw < fw else None
            built[key] = _build_document_block_mask(ids, fw, window)
            if window is not None:
                live.append(window)
        masks[i] = built[key]
    return masks, live


def truncated_reference(q: Tensor, k: Tensor, v: Tensor, doc: Tensor, window: int, window_bwd: int, scale: float,
                        grad_out: Tensor):
    """(out, dq, dk, dv) of one head-batched [.., T, D] attention with FA3's document-causal window `window`, and the
    truncated backward of PR #371 / record #404: P rebuilt from the forward's LSE, kept only where q - kv <= window_bwd,
    no renormalization; D from the forward's output. window_bwd = window gives the exact gradient."""
    T = q.shape[-2]
    i = torch.arange(T, device=q.device)[:, None]
    j = torch.arange(T, device=q.device)[None, :]
    same = doc[:, None] == doc[None, :]
    s = (q @ k.transpose(-1, -2)) * scale
    s = s.masked_fill(~((i >= j) & (i - j <= window) & same), float("-inf"))
    lse = torch.logsumexp(s, dim=-1, keepdim=True)
    out = torch.exp(s - lse) @ v
    p = torch.exp(s - lse) * ((i >= j) & (i - j <= window_bwd) & same)
    dv = p.transpose(-1, -2) @ grad_out
    ds = p * (grad_out @ v.transpose(-1, -2) - (grad_out * out).sum(-1, keepdim=True))
    return out, ds @ k * scale, ds.transpose(-1, -2) @ q * scale, dv


def check_truncated_backward(device: torch.device, compile: bool = True, tokens: int = 1024, heads: int = 2,
                             dim: int = 64, window: int = 384, window_bwd: int = 256) -> str | None:
    """Start-up check (untimed): FlexAttention, compiled as the model compiles it, must take the gradient of the
    narrowed window (the truncated estimator) and not the forward's (exact). None if so, else what failed. fp32."""
    from torch.nn.attention.flex_attention import flex_attention
    g = torch.Generator(device=device).manual_seed(0)
    q, k, v, grad_out = (torch.randn(1, heads, tokens, dim, device=device, generator=g) for _ in range(4))
    seqlens = torch.tensor([0, 300, 700] + [tokens] * 5, dtype=torch.int32, device=device)
    (short,), (window_scalar,) = build_layer_masks(seqlens, tokens, [window], [window_bwd], (0,), ())
    attend = torch.compile(flex_attention, dynamic=False, fullgraph=True) if compile else flex_attention
    q, k, v = (t.clone().requires_grad_(True) for t in (q, k, v))
    out = attend(q, k, v, block_mask=short, scale=dim ** -0.5, kernel_options=KERNEL_OPTIONS if compile else None)
    window_scalar.enter_backward()
    out.backward(grad_out)
    doc = document_ids_from_seqlens(seqlens, tokens)
    with torch.no_grad():
        trunc = truncated_reference(q, k, v, doc, window, window_bwd, dim ** -0.5, grad_out)
        exact = truncated_reference(q, k, v, doc, window, window, dim ** -0.5, grad_out)
    rel = lambda a, b: float((a.detach() - b.detach()).norm() / b.detach().norm())
    errors = [rel(got, want) for got, want in zip((out, q.grad, k.grad, v.grad), trunc)]
    # Truncated and exact dq differ by ~10% here; fp32 kernels (TF32 or not) agree with the reference far closer.
    if max(errors) > 1e-2:
        return f"FlexAttention differs from the truncated reference (out, dq, dk, dv rel {[f'{e:.2e}' for e in errors]})"
    if rel(q.grad, exact[1]) < 0.5 * rel(trunc[1], exact[1]):
        return "FlexAttention's backward did not narrow its window (its dq is the exact one)"
    return None


# Inductor's default FlexAttention tiles at head dim 128 ask for 180,248 B of shared memory per block;
# SM120 (RTX 5090) has 101,376 B. These tiles fit (measured on an RTX 5090 in rtx-local-v1); the math is
# unchanged. Every value divides the masks' BLOCK_SIZE of 128, as the template requires. The backward
# carries dq/dk/dv accumulators, so its tiles are smaller.
KERNEL_OPTIONS = {
    "BLOCK_M": 64,
    "BLOCK_N": 64,
    "num_stages": 1,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
}
