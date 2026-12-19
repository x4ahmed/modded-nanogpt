"""Initialize independent top-1 groups while preserving the control's draw order."""
import torch


def init_dual(bank, bound):
    """bank [layers, 2 groups, 2 projections, 8 experts, 512 hidden, dim]."""
    layers, groups, projections, experts, hidden, dim = bank.shape
    assert (groups, projections, experts, hidden) == (2, 2, 8, 512)
    with torch.no_grad():
        for layer in bank.unbind(0):
            # Group A gets the first half of each control expert, B the second.
            up = bank.new_empty(experts, 1024, dim).uniform_(-bound, bound)
            layer[:, 0].copy_(up.view(experts, 2, hidden, dim).transpose(0, 1))
            layer[:, 1].zero_()
    a = 0.01 * torch.randn(layers, experts, dim, device=bank.device)
    side = torch.Generator(device=bank.device).manual_seed(torch.initial_seed() ^ 0x4455414C)
    b = 0.01 * torch.randn(layers, experts, dim, device=bank.device, generator=side)
    return torch.stack((a, b), dim=1).flatten(0, 1)
