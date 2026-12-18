# Phase 4, idea 3 • Decay the MoE load-balancing loss

**Status (2026-12-18)** — Seed 999 completed on the RTX 5090. Loss improved by 0.001558, short of the 0.002 threshold. Timing remains uncertain.

Branch `experiment/moe-aux-decay` from the RTX control `pr422-moe-baseline` f369135 (PR #414 port + #422 MoE kernels).
One knob, `RTX_MOE_AUX_END=e` (unset = the control, bit for bit: the Python constant 0.01, no buffer).
Set, the Switch load-balancing weight falls linearly from 0.01 at step 0 to `e` at the last of the 1,049 updates
(`track_1_short/portable/moe_aux.py`). The weight is a 0-d fp32 buffer filled before each step, so the decay never
recompiles. Nothing else changes: eight top-1 experts of 1024 in layers 1/3/5/6/8, router, init and RNG stream.

Why: on one GPU without expert parallelism an imbalance costs no time, so the term is only a regularizer
that keeps the router spread. Late in the run it may hold the experts back from specializing.
Cost: none on the clock (one 4-byte fill per step). It can only win on loss.

Proof line in the candidate's console log, checked by `tools/run_pair.py`:
`RTX_MOE_AUX start=0.01 end=0 schedule=linear`.

## Pre-registered test

Seed-999 pair against a fresh f369135 arm, `RTX_MOE_AUX_END=0` (label `moe-aux-decay0`).
Seeds 1000-1003 only if loss beats its paired baseline by more than 0.002 (2 mnat). Time is recorded, not judged.

```bash
bash tools/run_phase4_pair.sh 2>&1 | tee logs/phase4-moe-aux-decay0.console.txt
```

CPU: `tests/test_moe_aux.py` (5) and the proof lines in `tests/test_pair_runner.py`; suite 77/77.

### Result (2026-12-18, seed 999, control f369135, candidate 242328c)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| moe-aux-decay0 | 3.297363 / 745.713 | 3.295805 / 706.151 | -0.001558 | -39.562 s (-5.305%) |

- Loss: -1.56 mnat, better but inside the 2 mnat bar (same-seed pair noise on this port ~0.5-1.4 mnat SD).
  By the pre-registered rule, no seeds 1000-1003; the user decides.
- The control was the slowest of the four seed-999 controls (720.966 to 745.713 s). The schedule keeps
  the expert count and width fixed. Review per-step timings and stalls before attributing the 39.562 s
  difference to auxiliary decay.
- From the user's PAIR_COMPLETE line only; the console log (logs/phase4-moe-aux-decay0.console.txt) was not reviewed.
