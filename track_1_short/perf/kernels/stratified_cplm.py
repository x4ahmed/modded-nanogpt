"""The GPU half of the stratified sampled softmax (stratified_softmax.py): PR #414's sampled CPLM cross-entropy, one
column-weighted candidate set per 16384-row chunk of the rank's microbatch.

Kernel: #414's plain CPLM CE kernel (perf/kernels/cplm.py cplm_source) on top of PR #403's column-weighted CE source
(stratified_softmax.weighted_kernel_source): every exp() of the normalizer, the dense gradient and the sparse target
correction adds the column's log weight. The CPLM row scalars read the k = 0 target and <copy> columns, both exact (log
weight 0), so the mixture's closed forms hold over the estimated normalizer. #414's LUT kernels cannot carry a per-column
weight (their 256-entry tables are per e4m3 byte), so these steps run the plain kernel at WIDTH (13184: not a multiple of
the kernel's 2048-column pass, so the last pass is partial; the kernel guards it per 8-column load, as at 50304).

StratifiedCPLMCrossEntropy: the hidden state is quantized once; each chunk runs its own logit GEMM over its own set's
rows, the weighted kernel, and in the backward its own gradient GEMMs and densify into the [D, V] lm_head gradient (the
chunks' gradients are summed, as in PR #403 on #92). The lm_head dW is #414's sampled one (sampled_head.ce_backward)
whenever the RANK's rows reach sampled_head.MIN_ROWS -- the step's decision, as #414 makes it for its own 49152-row
sampled steps -- not the 16384-row chunk's, which would switch it off. A chunk's last row sees no MTP target beyond the
chunk (n_rows is the chunk's); stage 2, the only stratified stage, predicts one token, so nothing is dropped.

Provenance: PR #403 (StratifiedSoftcappedCrossEntropy on #92), PR #414 (SampledCPLMCrossEntropy, sampled_head).
"""
import math

import torch
from torch import Tensor

from track_1_short.config import COPY_TOKEN_ID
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
from track_1_short.stratified_softmax import TAIL_IDS, WIDTH, weighted_kernel_source

KERNEL = None  # the weighted CPLM CE kernel at WIDTH, compiled by init() before torch.compile (nvrtc, untimed)


def kernel_source() -> str:
    """#414's CPLM patches on top of the column-weighted CE kernel source."""
    from track_1_short.perf.kernels.cplm import cplm_source  # here: cplm.py imports this module
    return cplm_source(weighted_kernel_source(CE_KERNEL_SOURCE))


def init():
    """Compile the weighted kernel (main(), only with STRATIFIED_SOFTMAX=1, before torch.compile)."""
    global KERNEL
    if KERNEL is None:
        decls = f"\nconstexpr int VOCAB_SIZE = {WIDTH};\nconstexpr int BLOCK_SIZE = {CE_KERNEL_BLOCK_SIZE};\n"
        KERNEL = torch.cuda._compile_kernel(decls + kernel_source(), "cplm_ce_fwd_bwd_kernel", compute_capability="90",
                                            cuda_include_dirs=CUDA_INCLUDE_DIRS,
                                            nvcc_options=["-lineinfo", "--use_fast_math"])
        KERNEL.set_shared_memory_config(WIDTH * 2)


def _e5m2_values(grad: Tensor) -> Tensor:
    """fp64 values of e5m2 bytes (NaN / inf bytes decode to NaN)."""
    table = []
    for byte in range(256):
        sign = -1.0 if byte >> 7 else 1.0
        exponent, mantissa = (byte >> 2) & 31, (byte & 3) / 4
        table.append(sign * (mantissa * 2.0 ** -14 if exponent == 0 else (1 + mantissa) * 2.0 ** (exponent - 15)))
    table = torch.tensor(table, dtype=torch.float64, device=grad.device)
    table[[0x7C, 0x7D, 0x7E, 0x7F, 0xFC, 0xFD, 0xFE, 0xFF]] = float("nan")
    return table[grad.view(torch.uint8).long()]


def check_weighted_kernel(n_rows: int = 256, seed: int = 4242) -> str | None:
    """GPU self-check of the weighted kernel (eager, untimed; main() runs it on every rank at start-up, gpu_check.py on
    the node before a pool). None if all hold, else what failed:
      1. with every column weight 0, the weighted kernel equals #414's plain CPLM kernel compiled at WIDTH byte for byte
         (losses, e5m2 gradient bytes, d p_copy, d a_sink);
      2. with a weighted tail, its losses match an fp64 torch reference of the weighted mixture NLL plus the k = 1 MTP
         term, and its e5m2 logit gradient matches the fp64 autograd gradient of that loss within e5m2 rounding."""
    from track_1_short.perf.kernels import cplm
    assert KERNEL is not None, "stratified_cplm.init() first"
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    V, n_predict, copy, grad_s = WIDTH, 2, 7, 2.0 ** -10
    logits = (torch.randn(n_rows, V, device=dev, generator=g) * 4.0).clamp(-448, 448).to(torch.float8_e4m3fn)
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
                SOFTCAP_A, SOFTCAP_B, SOFTCAP_C, grad_s, p_copy, a_sink, d_pc, d_as, copy_col), shared_mem=V * 2)
        torch.cuda.synchronize(dev)
        return losses, grad, d_pc, d_as

    plain = run(cplm._compile(V), None)
    zero = run(KERNEL, torch.zeros(V, device=dev))
    if not all(torch.equal(a.view(torch.uint8) if a.dtype == torch.float8_e5m2 else a,
                           b.view(torch.uint8) if b.dtype == torch.float8_e5m2 else b) for a, b in zip(plain, zero)):
        return "with zero column weights the weighted kernel differs from #414's plain CPLM kernel"

    logw = torch.zeros(V, device=dev)
    logw[V - TAIL_IDS:] = math.log(19.125)  # a tail at the default run's weight
    losses, grad, _, _ = run(KERNEL, logw)
    # The kernel keeps the softcapped sigmoid in fp16: the reference starts from the same rounded values.
    s = torch.sigmoid((logits.float() + SOFTCAP_B) / SOFTCAP_C).half().double()
    z = (SOFTCAP_A * s).requires_grad_(True)
    lse = torch.logsumexp(z + logw.double(), dim=1)
    rows = torch.arange(n_rows, device=dev)
    pl = torch.exp(z[rows, targets] - lse)
    al = torch.exp(z[:, copy] - lse)
    r = 1.0 / (1.0 - al).clamp_min(1e-6)
    pmix = pl * (1.0 + al * a_sink.double() * r) + al * p_copy.double()
    ref = -torch.log(pmix + 1e-9) * mtp[0].item()
    nxt = (lse - z[rows, targets.roll(-1)]) * mtp[1].item()
    ref = ref + torch.cat([nxt[:-1], nxt.new_zeros(1)])  # the last row has no k = 1 target
    loss_gap = float((losses.double() - ref.detach()).abs().max())
    if not torch.allclose(losses.double(), ref.detach(), rtol=2e-3, atol=2e-3):
        return f"weighted losses differ from the fp64 reference (max abs {loss_gap:.3g})"
    (grad_z,) = torch.autograd.grad(ref.sum(), z)
    ref_grad = grad_z * (SOFTCAP_A / SOFTCAP_C / grad_s) * s * (1 - s)
    got = _e5m2_values(grad)
    # Rows but the last: #414's kernel sums every MTP weight into the softmax coefficient even on the last row, which
    # has no k = 1 target (#414's plain kernel does the same; check 1 ties the weighted kernel to it), the reference not.
    within = float(((got - ref_grad).abs() <= 0.13 * ref_grad.abs() + 2.0 ** -15)[:-1].double().mean())
    if not within > 0.999:
        return f"weighted gradient differs from the fp64 reference: only {within:.5f} of entries within e5m2 rounding"
    return None


@torch.library.custom_op("nanogpt::stratified_cplm_ce_fwd_bwd", mutates_args={"losses", "grad_input", "d_pc", "d_as"})
def stratified_cplm_ce_fwd_bwd(
    logits: Tensor, targets: Tensor, mtp_weights: Tensor, prefix_targets: Tensor, prefix_weight: Tensor,
    col_logw: Tensor, p_copy: Tensor, a_sink: Tensor, copy_col: Tensor, losses: Tensor, grad_input: Tensor,
    d_pc: Tensor, d_as: Tensor, n_rows: int, n_predict: int, A: float, B: float, C: float, grad_s: float,
) -> None:
    """cplm.cplm_ce_fwd_bwd's plain kernel with column log weights (col_logw, fp32 [WIDTH])."""
    assert logits.shape[1] == WIDTH and col_logw.numel() == WIDTH, f"a stratified set is {WIDTH} wide"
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
    """cplm.SampledCPLMCrossEntropy on chunks of the microbatch, one column-weighted candidate set per chunk.

    `slabs` holds, per chunk, the set's (P, D) rows, (D, P) rows_t and (V,) vocab_pos (ChunkedSampledLoss.slabs).
    target_pos / prefix_pos are positions in the row's own chunk's set; col_logw is the (chunks * P,) log weight of every
    column, chunk after chunk (0 for exact ids and <copy>, log(rest / tail) for the random tail ids). Each chunk's <copy>
    column is its own vocab_pos[COPY_TOKEN_ID].
    """
    @staticmethod
    def forward(ctx, x, mtp_weights, target_pos, prefix_pos, prefix_weight, lm_head_weight, col_logw, x_s, w_s, grad_s,
                p_copy, a_sink, *slabs):
        chunks = len(slabs) // 3
        n_rows = x.shape[0]
        chunk_rows = n_rows // chunks
        assert chunks * chunk_rows == n_rows and target_pos.shape[0] == n_rows and prefix_pos.shape[0] == n_rows
        P = slabs[0].shape[0]
        x_f8 = x.div(x_s).to(torch.float8_e4m3fn)
        losses, grad_inputs, d_pcs, d_ass = [], [], [], []
        for k in range(chunks):
            rows = slice(k * chunk_rows, (k + 1) * chunk_rows)
            chunk_set, vocab_pos = slabs[3 * k], slabs[3 * k + 2]
            logits = _ce_logit_gemm(x_f8[rows], chunk_set.T, x_s, w_s)  # chunk_set.T is column-major
            chunk_losses, grad_input, d_pc, d_as = _run(
                logits, target_pos[rows], mtp_weights, prefix_pos[rows], prefix_weight, col_logw[k * P:(k + 1) * P],
                p_copy[rows], a_sink[rows], vocab_pos[COPY_TOKEN_ID:COPY_TOKEN_ID + 1], grad_s)
            losses.append(chunk_losses)
            grad_inputs.append(grad_input)
            d_pcs.append(d_pc)
            d_ass.append(d_as)
        ctx.save_for_backward(x_f8, torch.cat(d_pcs), torch.cat(d_ass), target_pos, prefix_pos,
                              *grad_inputs, *slabs[1::3], *slabs[2::3])
        ctx.scales = (x_s, w_s, grad_s)
        ctx.chunks = chunks
        ctx.n_predict = mtp_weights.shape[0]
        # #414's decision for its own sampled steps (SampledCPLMCrossEntropy.backward): the rank's rows, not the chunk's.
        ctx.sample_dw = n_rows >= sampled_head.MIN_ROWS
        return torch.cat(losses)

    @staticmethod
    def backward(ctx, grad_output):
        chunks = ctx.chunks
        x_f8, d_pc, d_as, target_pos, prefix_pos, *saved = ctx.saved_tensors
        grad_inputs, rows_t, vocab_pos = saved[:chunks], saved[chunks:2 * chunks], saved[2 * chunks:]
        chunk_rows = x_f8.shape[0] // chunks
        grad_x, grad_w = [], None
        for k in range(chunks):
            rows = slice(k * chunk_rows, (k + 1) * chunk_rows)
            if ctx.sample_dw:
                # sampled dW (positive part 1 row in GROUP, negative part and <copy> exact); dX exact
                chunk_grad_x, grad_w_c = sampled_head.ce_backward(
                    grad_inputs[k], rows_t[k], x_f8[rows], *ctx.scales, ctx.n_predict,
                    vocab_pos[k][COPY_TOKEN_ID:COPY_TOKEN_ID + 1], target_pos[rows], prefix_pos[rows])
            else:
                chunk_grad_x, grad_w_c = _ce_backward_gemms(grad_inputs[k], rows_t[k], x_f8[rows], *ctx.scales)
            grad_x.append(chunk_grad_x)
            # As SampledCPLMCrossEntropy: freshly allocated and never zeroed, densify writes every element.
            dense = torch.empty((x_f8.shape[1], vocab_pos[k].numel()), dtype=grad_w_c.dtype, device=grad_w_c.device)
            sampled_densify(grad_w_c.contiguous(), vocab_pos[k], dense)
            grad_w = dense if grad_w is None else grad_w + dense
        # One slot per forward input; grad_w lands on lm_head_weight.
        return (torch.cat(grad_x), None, None, None, None, grad_w, None, None, None, None,
                d_pc * grad_output, d_as * grad_output, *([None] * (3 * chunks)))
