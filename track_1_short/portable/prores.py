"""Progressive residual warmup (ProRes, arXiv 2603.05369 Eq. 2-3) on the RTX #422 port.

Each layer's branch output is multiplied by a fixed schedule alpha(l, t), folded into that branch's
existing post-lambda (attention o_gain, the MLP / MoE down-projection fold) or, on the MUDD layer 10,
into its attention o_gain and the MLP output that mu[13] mixes. No parameters.

Knobs (portable/config.py):
  RTX_PRORES_STEPS     W > 0: the step at which the deepest layer reaches alpha = 1 (0 = off).
  RTX_PRORES_SHAPE     linear (paper): alpha = min((t + 1) L / (W l), 1), so layer rank l reaches 1 at
                       step W l / L; equal: every layer min((t + 1) / W, 1) (a plain branch warmup, the
                       paper's "equal" control for depth order).
  RTX_PRORES_BRANCHES  both (paper) | attn | mlp: which branches ramp; the others stay at 1.

l is the 1-based rank among layers that have a branch: 0, 1, 2, 3, 4, 5, 6, 8, 10 (layers 7 and 9 are
empty), so L = 9. t is the 0-based optimizer step; t + 1 keeps the first update's gradients nonzero.
"""
import torch

SHAPES = ("linear", "equal")
BRANCHES = ("both", "attn", "mlp")


def ranks(no_attn, no_mlp, num_layers):
    """{layer: 1-based rank} over the layers with at least one branch."""
    active = [i for i in range(num_layers) if not (i in no_attn and i in no_mlp)]
    return {layer: r + 1 for r, layer in enumerate(active)}


def alpha_table(steps, shape, branches, no_attn, no_mlp, num_layers):
    """[steps + 1, num_layers, 2] fp32 (attention, MLP); row t is the schedule at optimizer step t, row
    `steps` (and every later step) is all ones."""
    assert steps > 0 and shape in SHAPES and branches in BRANCHES
    rank = ranks(no_attn, no_mlp, num_layers)
    L = len(rank)
    t = torch.arange(steps + 1, dtype=torch.float64)[:, None]
    table = torch.ones(steps + 1, num_layers, 2, dtype=torch.float64)
    for layer, r in rank.items():
        ramp = (t + 1) * L / (steps * r) if shape == "linear" else (t + 1) / steps
        ramp = ramp.clamp(max=1.0)[:, 0]
        if branches in ("both", "attn") and layer not in no_attn:
            table[:, layer, 0] = ramp
        if branches in ("both", "mlp") and layer not in no_mlp:
            table[:, layer, 1] = ramp
    table[steps] = 1.0
    return table.float()


def init_schedule(model, steps, shape, branches, no_attn, no_mlp):
    n = model.num_layers
    model.prores_steps, model.prores_shape, model.prores_branches = steps, shape, branches
    model.prores_ranks = ranks(no_attn, no_mlp, n)
    model.register_buffer("_prores_table", alpha_table(steps, shape, branches, no_attn, no_mlp, n).to(model.device),
                          persistent=False)
    # Address-stable (CUDA graphs and the captured fp8 refresh read it): written in place, never rebound.
    model.register_buffer("_prores_alpha", model._prores_table[0].clone(), persistent=False)


def set_step(model, step):
    """Device-to-device copy of row min(step, W): no host sync."""
    model._prores_alpha.copy_(model._prores_table[min(step, model.prores_steps)])


def startup_line(model):
    layers = ",".join(map(str, model.prores_ranks))
    return (f"RTX_PRORES steps={model.prores_steps} shape={model.prores_shape} branches={model.prores_branches} "
            f"layers={layers} depth={len(model.prores_ranks)}")


@torch.no_grad()
def check_final(model, print0):
    """At the final validation every alpha must be exactly 1 (the control's network)."""
    if not bool((model._prores_alpha == 1).all()):
        raise RuntimeError(f"ProRes alpha not 1 at the end: {model._prores_alpha.tolist()}")
    print0(f"PRORES_CHECK final_alpha=1 ramp_end_step={model.prores_steps}", console=True)
