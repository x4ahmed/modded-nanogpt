"""The GPU half of the stratified sampled softmax (portable/stratified_softmax.py): PR #414's sampled CPLM
cross-entropy over a column-weighted candidate set.

Kernel: #414's plain CPLM CE kernel (perf/kernels/cplm.py cplm_source) on top of PR #403's column-weighted CE source
(weighted_kernel_source): every exp() of the normalizer, the dense gradient and the sparse target correction adds the
column's log weight. The CPLM row scalars read the k = 0 target and <copy> columns, both exact (log weight 0), so the
mixture's closed forms hold over the estimated normalizer. #414's LUT kernels cannot carry a per-column weight (their
tables are per e4m3 byte), so these steps run the plain kernel at width 8192 (16 KB of shared memory).

Backward: SampledCPLMCrossEntropy's, unchanged: the sampled lm_head dW when the step samples it (decided in the
forward, sampled_head.sample_dw), the dense GEMMs otherwise, then the densify into the [D, V] lm_head gradient.
"""
import math

import torch
from torch import Tensor

from track_1_short.perf.kernels import sampled_head
from track_1_short.perf.kernels.cross_entropy import (
    CE_KERNEL_BLOCK_SIZE,
    CE_KERNEL_SOURCE,
    CUDA_INCLUDE_DIRS,
    SOFTCAP_A,
    SOFTCAP_B,
    SOFTCAP_C,
    _ce_backward_gemms,
    _ce_logit_gemm,
)
from track_1_short.perf.kernels.sampled_cross_entropy import sampled_densify
from track_1_short.portable.stratified_softmax import TAIL_IDS, WIDTH, weighted_kernel_source

KERNEL = None  # compiled by init() before torch.compile (nvrtc, untimed)


def init():
    global KERNEL
    from track_1_short.perf.kernels.cplm import cplm_source  # here: cplm.py imports this module
    if KERNEL is None:
        decls = f"\nconstexpr int VOCAB_SIZE = {WIDTH};\nconstexpr int BLOCK_SIZE = {CE_KERNEL_BLOCK_SIZE};\n"
        KERNEL = torch.cuda._compile_kernel(decls + cplm_source(weighted_kernel_source(CE_KERNEL_SOURCE)),
                                            "cplm_ce_fwd_bwd_kernel", compute_capability="90",
                                            cuda_include_dirs=CUDA_INCLUDE_DIRS,
                                            nvcc_options=["-lineinfo", "--use_fast_math"])
        KERNEL.set_shared_memory_config(WIDTH * 2)


def check_weighted_kernel(n_rows: int = 64, seed: int = 4242) -> str | None:
    """Start-up check on this GPU (eager, untimed): with every column weight 0 the weighted kernel must equal #414's
    plain CPLM kernel at this width byte for byte (losses, gradient bytes, d p_copy, d a_sink); with a weighted tail its
    losses must match an fp64 torch reference of the weighted mixture NLL. None if both hold, else what failed."""
    from track_1_short.perf.kernels import cplm
    dev = torch.device("cuda")
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    V, n_predict = WIDTH, 2
    logits = (torch.randn(n_rows, V, device=dev, generator=g) * 4.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    copy = 7
    copy_col = torch.full((1,), copy, dtype=torch.int32, device=dev)
    targets = torch.randint(copy + 1, V - TAIL_IDS, (n_rows,), device=dev, generator=g)  # exact columns, not <copy>
    prefix = torch.full((n_rows,), -1, dtype=torch.int64, device=dev)
    mtp = torch.tensor([1.0, 0.5], device=dev)
    pw = torch.zeros(1, device=dev)
    p_copy = torch.rand(n_rows, device=dev, generator=g) * 0.5
    a_sink = torch.rand(n_rows, device=dev, generator=g)

    def run(kernel, col_logw):
        losses = torch.zeros(n_rows, device=dev)
        d_pc, d_as = torch.zeros_like(losses), torch.zeros_like(losses)
        grad = torch.zeros((n_rows, V), dtype=torch.float8_e5m2, device=dev)
        weights = () if col_logw is None else (col_logw,)
        kernel((n_rows, 1, 1), (CE_KERNEL_BLOCK_SIZE, 1, 1),
               (logits.view(torch.uint8), targets, mtp, prefix, pw, *weights, losses, grad, n_rows, n_predict,
                SOFTCAP_A, SOFTCAP_B, SOFTCAP_C, 1.0, p_copy, a_sink, d_pc, d_as, copy_col), shared_mem=V * 2)
        torch.cuda.synchronize(dev)
        return losses, grad.view(torch.uint8), d_pc, d_as

    if not all(torch.equal(a, b) for a, b in zip(run(cplm._compile(V), None), run(KERNEL, torch.zeros(V, device=dev)))):
        return "with zero column weights the weighted kernel differs from #414's plain CPLM kernel"
    logw = torch.zeros(V, device=dev)
    logw[V - TAIL_IDS:] = math.log(5.0)  # a tail of weight 5
    losses = run(KERNEL, logw)[0].double()
    z = SOFTCAP_A * torch.sigmoid((logits.float() + SOFTCAP_B) / SOFTCAP_C).half().double()
    lse = torch.logsumexp(z + logw.double(), dim=1)
    rows = torch.arange(n_rows, device=dev)
    pl = torch.exp(z[rows, targets] - lse)
    al = torch.exp(z[:, copy] - lse)
    r = 1.0 / (1.0 - al).clamp_min(1e-6)
    pmix = pl * (1.0 + al * a_sink.double() * r) + al * p_copy.double()
    ref = -torch.log(pmix + 1e-9) * mtp[0].item()
    nxt = targets.roll(-1)
    ref[:-1] += mtp[1].item() * (lse - z[rows, nxt])[:-1]
    if not torch.allclose(losses, ref, rtol=2e-3, atol=2e-3):
        return f"weighted losses differ from the reference (max abs {float((losses - ref).abs().max()):.3g})"
    return None


@torch.library.custom_op("nanogpt::stratified_cplm_ce_fwd_bwd", mutates_args={"losses", "grad_input", "d_pc", "d_as"})
def stratified_cplm_ce_fwd_bwd(
    logits: Tensor, targets: Tensor, mtp_weights: Tensor, prefix_targets: Tensor, prefix_weight: Tensor,
    col_logw: Tensor, p_copy: Tensor, a_sink: Tensor, copy_col: Tensor, losses: Tensor, grad_input: Tensor,
    d_pc: Tensor, d_as: Tensor, n_rows: int, n_predict: int, A: float, B: float, C: float, grad_s: float,
) -> None:
    """cplm.cplm_ce_fwd_bwd's plain kernel with column log weights (col_logw, fp32 [WIDTH])."""
    assert logits.shape[1] == WIDTH and col_logw.numel() == WIDTH
    KERNEL((n_rows, 1, 1), (CE_KERNEL_BLOCK_SIZE, 1, 1),
           (logits, targets, mtp_weights, prefix_targets, prefix_weight, col_logw, losses, grad_input,
            n_rows, n_predict, A, B, C, grad_s, p_copy, a_sink, d_pc, d_as, copy_col),
           shared_mem=WIDTH * 2)


def _run(logits, targets, mtp_weights, prefix_targets, prefix_weight, col_logw, p_copy, a_sink, copy_col, grad_s):
    """cplm._run with the weighted kernel."""
    n_rows, n_cols = logits.shape
    losses = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
    d_pc, d_as = torch.empty_like(losses), torch.empty_like(losses)
    grad_input = torch.empty((n_rows, n_cols), dtype=torch.float8_e5m2, device=logits.device)
    stratified_cplm_ce_fwd_bwd(logits.contiguous(), targets.contiguous(), mtp_weights.contiguous(),
                               prefix_targets.contiguous(), prefix_weight.reshape(1).to(torch.float32).contiguous(),
                               col_logw.contiguous(), p_copy.float().contiguous(), a_sink.float().contiguous(),
                               copy_col.to(torch.int32).contiguous(), losses, grad_input, d_pc, d_as, n_rows,
                               mtp_weights.shape[0], SOFTCAP_A, SOFTCAP_B, SOFTCAP_C, grad_s)
    return losses, grad_input, d_pc, d_as


class StratifiedCPLMCrossEntropy(torch.autograd.Function):
    """cplm.SampledCPLMCrossEntropy with column log weights (col_logw) in the CE kernel."""
    @staticmethod
    def forward(ctx, x, mtp_weights, target_pos, prefix_pos, prefix_weight, lm_head_weight, rows, rows_t, vocab_pos,
                col_logw, x_s, w_s, grad_s, p_copy, a_sink, copy_col):
        n_rows = x.shape[0]
        assert target_pos.shape[0] == n_rows and prefix_pos.shape[0] == n_rows
        x_f8 = x.div(x_s).to(torch.float8_e4m3fn)
        logits = _ce_logit_gemm(x_f8, rows.T, x_s, w_s)   # rows.T is column-major
        losses, grad_input, d_pc, d_as = _run(logits, target_pos, mtp_weights, prefix_pos, prefix_weight, col_logw,
                                              p_copy, a_sink, copy_col, grad_s)
        ctx.save_for_backward(x_f8, rows_t, grad_input, vocab_pos, d_pc, d_as, copy_col, target_pos, prefix_pos)
        ctx.scales = (x_s, w_s, grad_s)
        ctx.n_predict = mtp_weights.shape[0]
        ctx.sample_dw = sampled_head.sample_dw(n_rows)
        return losses

    @staticmethod
    def backward(ctx, grad_output):
        x_f8, rows_t, grad_input, vocab_pos, d_pc, d_as, copy_col, target_pos, prefix_pos = ctx.saved_tensors
        if ctx.sample_dw:
            # sampled dW (positive part 1 row in GROUP, negative part and <copy> exact); dX exact
            grad_x, grad_w_c = sampled_head.ce_backward(grad_input, rows_t, x_f8, *ctx.scales, ctx.n_predict, copy_col,
                                                        target_pos, prefix_pos)
        else:
            grad_x, grad_w_c = _ce_backward_gemms(grad_input, rows_t, x_f8, *ctx.scales)
        # Freshly allocated (AccumulateGrad may adopt it as .grad) and never zeroed: densify writes every element.
        grad_w = torch.empty((x_f8.shape[1], vocab_pos.numel()), dtype=grad_w_c.dtype, device=grad_w_c.device)
        sampled_densify(grad_w_c.contiguous(), vocab_pos, grad_w)
        # One slot per forward input; grad_w lands on lm_head_weight.
        return (grad_x, None, None, None, None, grad_w, None, None, None, None, None, None, None,
                d_pc * grad_output, d_as * grad_output, None)
