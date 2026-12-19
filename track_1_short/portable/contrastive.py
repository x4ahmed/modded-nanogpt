"""CoRM for the single-rank #422 trainer. One packed key/query projection per layer."""
import math
from importlib.util import find_spec

import torch
import torch.nn.functional as F

if find_spec("triton") is not None:
    from track_1_short.perf.kernels.contrastive import ContrastiveGap

DIM = 64
ALPHA = 0.01


def reference_gap(packed, null):
    """packed [tokens, 1 + experts, d], null [experts, d] already normalized."""
    unit = F.normalize(packed, dim=-1)
    return ((unit[:, 1:] - null) * unit[:, :1]).sum(-1) / math.sqrt(packed.size(2))


def contrastive_logits(rows, weight, mean, temperature, dim=DIM):
    # rows already passed through the model's RMS normalization. The router
    # applies its own parameter-free LayerNorm, as in the released CoRM code.
    x = F.layer_norm(rows, (rows.size(-1),), eps=1e-5)
    packed = F.linear(x, weight).view(rows.size(0), -1, dim)
    # Detach the historical state only. The reference projection shares the
    # live queries and contributes to their gradient even when mean is frozen.
    acc = torch.float64 if rows.dtype == torch.float64 else torch.float32
    ref = F.linear(mean.detach().to(weight.dtype), weight[dim:])
    null = F.normalize(ref.view(-1, dim).to(acc), dim=-1)
    if packed.is_cuda and packed.dtype == torch.bfloat16 and packed.shape[1:] == (9, DIM):
        gap = ContrastiveGap.apply(packed, null)
    else:
        gap = reference_gap(packed.to(acc), null)
    return (gap * temperature.clamp(0.1, 10.)).clamp(-10., 10.), x.detach()


@torch.no_grad()
def finish_step(model, tokens):
    """Commit a token-weighted reference only after all microbatches finished."""
    batch_mean = model.corm_sum / tokens
    # Seed with the first complete batch, then apply the paper's EMA.
    model.corm_mean.copy_(torch.where(model.corm_ready, model.corm_mean.lerp(batch_mean, ALPHA), batch_mean))
    model.corm_ready.fill_(True)
    model.corm_sum.zero_()


@torch.no_grad()
def report(model, layers, print0):
    counts = model.corm_hits.cpu()
    if not model.corm_ready.item() or not torch.isfinite(model.corm_mean).all().item():
        raise RuntimeError("CoRM reference was not updated or is nonfinite")
    for layer, hits, temp in zip(layers, counts, model.corm_temp.detach().cpu()):
        if hits.sum() == 0:
            raise RuntimeError(f"No CoRM dispatches in layer {layer}")
        shares = hits.double() / hits.sum()
        print0(f"CORM_USAGE layer={layer} temperature={temp.clamp(0.1, 10.).item():.5f} "
               f"expert_pct={','.join(f'{100*s:.2f}' for s in shares.tolist())}", console=True)
