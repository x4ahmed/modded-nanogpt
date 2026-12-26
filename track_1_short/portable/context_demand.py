"""Use the existing signed n-gram embedding to modulate long-window query sharpness."""
import torch
from torch import nn
from torch.nn import functional as F


def init_control(model):
    # Keep both the CPU and CUDA training RNG streams identical to the control.
    generator = torch.Generator(device="cpu").manual_seed(torch.initial_seed() ^ 0xCDA)
    weight = torch.randn(1, model.ngram_dim, generator=generator, device="cpu") / model.ngram_dim**0.5
    model.demand_weight = nn.Parameter(weight.to(model.device))
    model.demand_gain = nn.Parameter(torch.zeros(2, model.num_heads, device=model.device))


def token_score(embedding, weight):
    # One projection in the embedding dtype. The nonlinear control runs in fp32.
    return torch.tanh(F.linear(embedding, weight.to(embedding.dtype)).flatten().to(weight.dtype))


def head_offsets(embedding, weight, gain):
    score = token_score(embedding, weight)
    # Head-major for contiguous token tiles in the fused backward.
    return (gain[..., None] * score).contiguous().unbind(0)


@torch.no_grad()
def check_learned_control(model, batch, print0):
    """After the timer, recompute scores for one validation batch without changing the model."""
    from track_1_short.perf.kernels.ngram_embed import ngram_embedding

    e = ngram_embedding(model.ngram_cache, batch.ngram_ids, model.ngram_sign_pool,
                        model.ng_norm_map[batch.inputs], None)
    spread = token_score(e, model.demand_weight).std()
    gains = model.demand_gain.abs().amax(dim=1)
    stats = torch.cat((spread[None], gains))
    if not (torch.isfinite(stats) & (stats > 0)).all().item():
        raise RuntimeError(f"Inactive or nonfinite context control: {stats.tolist()}")
    print0(f"demand score_std={spread.item():.6g} gain3_max_abs={gains[0].item():.6g} "
           f"gain10_max_abs={gains[1].item():.6g}", console=True)
    print0("CONTEXT_DEMAND_CHECK score_varies=1 active_layers=3,10", console=True)
