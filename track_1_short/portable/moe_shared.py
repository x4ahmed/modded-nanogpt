"""Phase 4 idea 2: an always-on shared expert next to the routed experts (RTX_MOE_SHARED=<width>).

DeepSeekMoE's shared expert: every token of MoE layers 1, 3, 5 and 6 also runs one dense relu^2 MLP of
RTX_MOE_SHARED hidden units (256 with RTX_MOE_HIDDEN=768: the active width is the control's 1024 again).
Layer 8 already has its own parallel dense MLP (2816), so it gets none. Unset or 0 = the control: no parameter, no
draw, no optimizer entry.

The weights are one ANVIL bank, moe_shared [layer][c_fc, c_proj] of [width, 768] (8 matrices), labelled and treated
like the other MLP banks: c_proj at twice the lr, the dense Frobenius margin, tail averaging, bank blend and the
final norm restore. c_fc starts uniform with mlp_bank's bound and c_proj at zero, both from a side generator seeded
from the run's seed, so every other draw is the control's. The forward runs in bf16 (torch matmuls under compile),
not the fp8 kernels: the time is a slight overestimate of a tuned shared path.
"""
import os

import torch

from track_1_short.portable.config import PORTABLE

SHARED_LAYERS = (1, 3, 5, 6)
SHARED_SEED_OFFSET = 0x5348   # "SH": the side stream of the shared expert's c_fc draw
LABEL = "moe_shared"

MOE_SHARED = int(os.environ.get("RTX_MOE_SHARED", "0") or 0) if PORTABLE else 0
if MOE_SHARED not in (0, 256):
    raise ValueError("RTX_MOE_SHARED must be 0 (off) or 256")
SHARED_INDEX = {layer: k for k, layer in enumerate(SHARED_LAYERS)} if MOE_SHARED else {}


def shared_generator():
    """CPU generator for the shared expert's draw, seeded from the run's seed."""
    return torch.Generator().manual_seed(torch.initial_seed() + SHARED_SEED_OFFSET)


def init_shared_bank(width: int, model_dim: int, bound: float) -> torch.Tensor:
    """[len(SHARED_LAYERS) * 2, width, model_dim]: per layer c_fc uniform(-bound, bound) then c_proj zero."""
    bank = torch.zeros(len(SHARED_LAYERS), 2, width, model_dim)
    bank[:, 0].uniform_(-bound, bound, generator=shared_generator())
    return bank.view(-1, width, model_dim)


def shared_mlp(x: torch.Tensor, c_fc: torch.Tensor, c_proj: torch.Tensor) -> torch.Tensor:
    """relu(x @ c_fc.T)^2 @ c_proj in x's dtype (c_fc, c_proj [width, dim], as the other MLP banks)."""
    return torch.relu(x @ c_fc.type_as(x).T).square() @ c_proj.type_as(x)


def proof_line() -> str:
    """The start-up line tools/run_pair.py looks for in the candidate's console log."""
    return f"RTX_MOE_SHARED hidden={MOE_SHARED} layers={','.join(map(str, SHARED_LAYERS))}"
