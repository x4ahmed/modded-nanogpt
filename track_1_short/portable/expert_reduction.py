"""Keep the baseline's per-expert initialization and RNG stream when reducing width."""


def init_expert_up_(weights, bound):
    experts, width, dim = weights.shape
    if width == 1024:
        weights.uniform_(-bound, bound)
    elif width == 768:
        # Draw once per layer exactly as in the control, before the timed run.
        # Taking the prefix of each expert preserves all later draws, including the router.
        full = weights.new_empty(experts, 1024, dim).uniform_(-bound, bound)
        weights.copy_(full[:, :width])
    else:
        raise ValueError(f"Unexpected expert width {width}")
