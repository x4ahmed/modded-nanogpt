"""FlexAttention in place of the record's Hopper-only FA3 build: exact document-causal window masks.

The record calls a patched FA3 (sm_90a only) as
    flash_attn_varlen_func(q, k, v, cu_seqlens, causal=True, window_size=(window, 0))
i.e. query t attends to keys s of the same document (segment) with t - window <= s <= t. The same
mask as a FlexAttention BlockMask: same segment, causal, q - kv <= window. Paired-head layers double
the token positions (and the segment boundaries) but keep the window, as the record does.

The masks MUST be built outside the compiled model and passed in (build_window_masks): building a
BlockMask inside torch.compile traced its argsort into a Triton sort that overflowed SM120's shared
memory, and the scatter replacement hit an inductor codegen bug (both seen in rtx-local-v1).

Unequal query/key and value head widths (the record's 64/128 mixed widths) are native to FlexAttention.

Truncated attention backward (record #404, PR #371's estimator): on stages 1-2 the record's short layers run FA3's
forward at their window and its backward at a narrower one, rebuilding P from the forward's LSE and dropping the far
keys without renormalizing. FlexAttention's backward does exactly that when the mask it re-applies is narrower than the
forward's: it recomputes P from the saved LSE (and D from the saved output) under mask_mod. So the training short masks
read their window from a device scalar (ShortWindow), which the trainer narrows between the forward and
loss.backward(); a block counts as full only if it lies wholly inside the narrower window, so mask_mod runs wherever
the two windows differ. Validation and the stages without truncation keep the plain masks.

RTX_PAIRED_REACH (experiment/pr-paired-window, portable/config.py) narrows the paired-head layers' masks (paired_window),
forward and backward: their truncated backward keeps its own window only where it is narrower than the capped one. The
rotary tables, attn_scale, bm_size and the window schedule still follow the record's ws_short.
RTX_PAIRED_REACH_STAGES sets that reach per training stage (stage_paired_reach); validation uses the last stage's.

Carried over from rtx-local-v1 (portable_attention.py), where it ran on an RTX 5090.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask

from track_1_short.config import BLOCK_SIZE as WINDOW_BLOCK, TRAINING_STAGES
from track_1_short.portable import config as portable_config

BLOCK_SIZE = 128


def _dense_to_ordered(dense_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Selected columns first in ascending order, unselected after. Eager only (see the module doc)."""
    num_blocks = dense_mask.sum(dim=-1, dtype=torch.int32)
    indices = dense_mask.argsort(dim=-1, descending=True, stable=True).to(torch.int32)
    return num_blocks[None, None].contiguous(), indices[None, None].contiguous()


class ShortWindow:
    """The short layers' training window as a device scalar their masks' mask_mod reads: `forward_tokens` for the
    forward, then enter_backward() narrows it to `backward_tokens` for loss.backward() (see the module docstring)."""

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
                               short_window: ShortWindow | None = None) -> BlockMask:
    """Same document, causal, q - kv <= window. With `short_window` (window_tokens = its forward window) the mask_mod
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
    window_all = q1 - k0 <= (window_tokens if short_window is None else short_window.backward_tokens)
    block_any = causal_any & window_any & document_any
    block_all = causal_all & window_all & document_all

    partial_num, partial_indices = _dense_to_ordered(block_any & ~block_all)
    full_num, full_indices = _dense_to_ordered(block_all)

    if short_window is None:
        def document_causal_window(_batch, _head, q_idx, kv_idx):
            return (
                (q_idx >= kv_idx)
                & (q_idx - kv_idx <= window_tokens)
                & (document_ids[q_idx] == document_ids[kv_idx])
            )
    else:
        assert short_window.forward_tokens == window_tokens
        live_window = short_window.tokens

        def document_causal_window(_batch, _head, q_idx, kv_idx):
            return (
                (q_idx >= kv_idx)
                & (q_idx - kv_idx <= live_window)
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


def paired_window(ws_short: int, reach: int) -> int:
    """RTX_PAIRED_REACH: the paired-head layers' mask window, in the doubled positions they attend over (their
    reach is window // 2 tokens). reach 0 = the record: ws_short. reach R > 0: min(ws_short, 2R)."""
    if reach < 0:
        raise ValueError(f"RTX_PAIRED_REACH={reach}: must be >= 0")
    return ws_short if reach == 0 else min(ws_short, 2 * reach)


def paired_stage_reaches() -> tuple[int, ...]:
    """The paired layers' reach in every training stage: RTX_PAIRED_REACH_STAGES, else RTX_PAIRED_REACH in all."""
    c = portable_config
    reaches = c.PAIRED_REACH_STAGES or (c.PAIRED_REACH,) * len(TRAINING_STAGES)
    assert len(reaches) == len(TRAINING_STAGES), f"RTX_PAIRED_REACH_STAGES needs {len(TRAINING_STAGES)} values"
    return reaches


def paired_val_reach() -> int:
    """The paired layers' reach at the final validation: the last training stage's."""
    return paired_stage_reaches()[-1]


def stage_index(stage) -> int:
    """Position of a TrainingStage (as schedule.lookup returns it: the TRAINING_STAGES object itself)."""
    return next(i for i, s in enumerate(TRAINING_STAGES) if s is stage)


def stage_paired_reach(stage) -> int:
    """The paired layers' reach in this training stage (training.py tracks it; masks and SSMax cap follow)."""
    return paired_stage_reaches()[stage_index(stage)]


def reach_active() -> bool:
    return any(paired_stage_reaches())


def paired_reach_proof_line(reach: int | None = None) -> str:
    """The startup line of a capped run: the paired layers' reach in tokens (window // 2) in every training
    stage, in stage order, and at the final validation (the short window there is the last stage's).
    reach None = the environment's (RTX_PAIRED_REACH or RTX_PAIRED_REACH_STAGES)."""
    reaches = paired_stage_reaches() if reach is None else (reach,) * len(TRAINING_STAGES)
    j = lambda xs: ",".join(map(str, xs))  # noqa: E731
    label = (f"RTX_PAIRED_REACH_STAGES={j(reaches)}" if reach is None and portable_config.PAIRED_REACH_STAGES
             else f"RTX_PAIRED_REACH={reaches[0]}")
    ws = [stage.window_sizes[0] * WINDOW_BLOCK for stage in TRAINING_STAGES]
    stages = [paired_window(w, r) // 2 for w, r in zip(ws, reaches)]
    val = paired_window(ws[-1], reaches[-1]) // 2
    return (f"{label} paired_reach stages={j(stages)} val={val} record={j(w // 2 for w in ws)} "
            f"layers=paired yarn=record ssmax_cap=capped")


class ShortWindows:
    """Several ShortWindows narrowed together (the normal and the paired short masks when both truncate)."""

    def __init__(self, *windows: ShortWindow):
        self.windows = windows

    def enter_backward(self):
        for window in self.windows:
            window.enter_backward()


@torch.no_grad()
def build_window_masks(seqlens: Tensor, num_tokens: int, ws_short: int, ws_long: int,
                       paired_reach: int | None = None) -> tuple[BlockMask, ...]:
    """(normal short, normal long, paired short): every mask one forward needs. Eager, outside compile.
    Windows are in tokens. paired_reach: RTX_PAIRED_REACH (None = the environment's; see paired_window)."""
    reach = portable_config.PAIRED_REACH if paired_reach is None else paired_reach
    document_ids = document_ids_from_seqlens(seqlens, num_tokens)
    normal_short = _build_document_block_mask(document_ids, ws_short)
    normal_long = _build_document_block_mask(document_ids, ws_long)
    paired_short = _build_document_block_mask(document_ids.repeat_interleave(2), paired_window(ws_short, reach))
    return normal_short, normal_long, paired_short


@torch.no_grad()
def build_training_window_masks(seqlens: Tensor, num_tokens: int, ws_short: int, ws_long: int,
                                 ws_short_bwd: int, paired_reach: int | None = None
                                 ) -> tuple[tuple[BlockMask, ...], ShortWindow | ShortWindows | None]:
    """build_window_masks for a training microbatch: with ws_short_bwd < ws_short (the record's truncated backward,
    config.TrainingStage.bwd_window_short) the short masks carry a ShortWindow, returned for enter_backward();
    otherwise the plain masks and None. With RTX_PAIRED_REACH the paired mask's forward window is
    paired_window(ws_short, reach); it truncates its backward only if ws_short_bwd is narrower than that."""
    reach = portable_config.PAIRED_REACH if paired_reach is None else paired_reach
    if ws_short_bwd >= ws_short:
        return build_window_masks(seqlens, num_tokens, ws_short, ws_long, reach), None
    window = ShortWindow(ws_short, ws_short_bwd, seqlens.device)
    document_ids = document_ids_from_seqlens(seqlens, num_tokens)
    normal_short = _build_document_block_mask(document_ids, ws_short, window)
    normal_long = _build_document_block_mask(document_ids, ws_long)
    paired = paired_window(ws_short, reach)
    if ws_short_bwd >= paired:  # the cap is at least as narrow as the truncated backward: exact paired backward
        paired_short = _build_document_block_mask(document_ids.repeat_interleave(2), paired)
        return (normal_short, normal_long, paired_short), window
    paired_scalar = window if paired == ws_short else ShortWindow(paired, ws_short_bwd, seqlens.device)
    paired_short = _build_document_block_mask(document_ids.repeat_interleave(2), paired, paired_scalar)
    return (normal_short, normal_long, paired_short), (window if paired_scalar is window
                                                       else ShortWindows(window, paired_scalar))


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
    (short, _, _), window_scalar = build_training_window_masks(seqlens, tokens, window, 2 * window, window_bwd)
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
