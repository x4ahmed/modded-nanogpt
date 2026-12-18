"""Keep the baseline's per-expert initialization and RNG stream when reducing width or adding experts."""
import torch

EXTRA_EXPERT_SEED_OFFSET = 0x4D6F45   # "MoE": the side stream of experts past the control's eight


def extra_expert_generator():
    """CPU generator for the experts (and router rows) past the control's eight, seeded from the run's seed."""
    return torch.Generator().manual_seed(torch.initial_seed() + EXTRA_EXPERT_SEED_OFFSET)


def init_expert_up_(weights, bound, generator=None):
    experts, width, dim = weights.shape
    if width == 1024:
        weights.uniform_(-bound, bound, generator=generator)
    elif width == 896:
        # Draw once per layer exactly as in the control, before the timed run.
        # Taking the prefix of each expert preserves all later draws, including the router.
        full = weights.new_empty(experts, 1024, dim).uniform_(-bound, bound, generator=generator)
        weights.copy_(full[:, :width])
    else:
        raise ValueError(f"Unexpected expert width {width}")
