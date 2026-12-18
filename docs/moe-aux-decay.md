# Phase 4, idea 3 • Decay the MoE load-balancing loss

**Status (2026-12-18)** — Built, CPU tests pass, not run on the GPU yet.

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
