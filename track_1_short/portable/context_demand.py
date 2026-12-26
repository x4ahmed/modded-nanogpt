"""Use the signed n-gram embedding to modulate every attention layer's query sharpness."""
import torch
from torch import nn
from torch.nn import functional as F


def init_control(model, layers):
    # Keep both the CPU and CUDA training RNG streams identical to the control.
    generator = torch.Generator(device="cpu").manual_seed(torch.initial_seed() ^ 0xCDA)
    weight = torch.randn(1, model.ngram_dim, generator=generator, device="cpu") / model.ngram_dim**0.5
    model.demand_weight = nn.Parameter(weight.to(model.device))
    model.demand_layers = tuple(layers)
    model.demand_gain = nn.Parameter(torch.zeros(len(layers), model.num_heads, device=model.device))
    assert model.demand_gain.shape == model.ssmax_scale.shape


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
    summary = " ".join(f"gain{i}_max_abs={v:.6g}" for i, v in zip(model.demand_layers, gains.tolist()))
    print0(f"demand score_std={spread.item():.6g} {summary}", console=True)
    layers = ",".join(map(str, model.demand_layers))
    print0(f"CONTEXT_DEMAND_CHECK score_varies=1 active_layers={layers}", console=True)
