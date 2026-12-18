"""Phase 4 idea 3: decay the MoE load-balancing loss weight over the run (RTX_MOE_AUX_END).

The control adds MOE_AUX = 0.01 times the Switch load-balancing loss at every step. On one GPU without expert
parallelism an imbalance costs no time, so the term is only a regularizer that keeps the router spread; late in the
run it may hold back the experts' specialization. With RTX_MOE_AUX_END=e the weight falls linearly from 0.01 at
step 0 to e at the last optimizer step of the full schedule (a smoke run follows the same schedule, truncated).
Unset = the control's constant 0.01 and its exact code path (a Python constant, no buffer).
"""
import os

from track_1_short.portable.config import PORTABLE

AUX_START = 0.01   # model/moe.py MOE_AUX, the control's constant weight

_raw = os.environ.get("RTX_MOE_AUX_END", "") if PORTABLE else ""
MOE_AUX_END = float(_raw) if _raw else None
if MOE_AUX_END is not None and not 0.0 <= MOE_AUX_END <= AUX_START:
    raise ValueError("RTX_MOE_AUX_END must lie in [0, 0.01]")


def aux_weight(step: int, total_steps: int) -> float:
    """The load-balancing weight of optimizer step `step` (0-based) of a `total_steps`-step schedule."""
    assert MOE_AUX_END is not None and 0 <= step < total_steps
    frac = step / max(total_steps - 1, 1)
    return AUX_START + (MOE_AUX_END - AUX_START) * frac


def proof_line() -> str:
    """The start-up line tools/run_pair.py looks for in the candidate's console log."""
    return f"RTX_MOE_AUX start={AUX_START:g} end={MOE_AUX_END:g} schedule=linear"
