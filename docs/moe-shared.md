# Phase 4, idea 2 • 768 routed experts plus a 256-wide shared expert

**Status (2026-12-18)** — Seed-999 pair done: +1.41 mnat and 53.4 s SLOWER (+7.3%). Fails the screen; no seeds.

Branch `experiment/moe-shared` from the RTX control `pr422-moe-baseline` f369135.
Knobs `RTX_MOE_HIDDEN=768` (from experiment/expert-reduction) and `RTX_MOE_SHARED=256` (default 0 = off: no parameter,
no draw, no optimizer entry). Both unset = the control.

Every token of MoE layers 1, 3, 5 and 6 runs its top-1 routed expert (768) and one shared dense relu^2 MLP (256):
active width 1024, the control's. Layer 8 keeps its 2816-wide parallel dense MLP and gets no shared expert.
Question: does an always-on shared path recover moe768's +5.5 mnat (DeepSeekMoE), at about the control's compute?

Cost model: routed experts are ~27% of MLP compute; idea 1 saved 8.7 s by cutting them 25%. The shared path puts
back ~4/5 of that, and it runs in bf16 (plain matmuls under compile), not fp8, so expect roughly -2 to +2 s
against the control. It must win on loss.

## Changes
- `portable/moe_shared.py`: knob, layers, init, `shared_mlp`, proof line `RTX_MOE_SHARED hidden=256 layers=1,3,5,6`.
- `model/moe.py`: bank `moe_shared` [layer][c_fc, c_proj] of [256, 768] (8 matrices). c_fc uniform with mlp_bank's
  bound, c_proj zero (starts as a no-op), from a side generator (seed + 0x5348): every control draw is unchanged.
- `model/gpt.py`: the shared output joins the routed one before the residual update, under the layer's post-lambda
  (folded into the routed fp8 output, so applied explicitly there). bf16 cast with the other banks.
- `training.py`, `optim/anvil.py`, `tail_average.py`: an ANVIL bank like mlp_bank (c_proj 2x lr, dense margin
  1.05), updated right after moe_bank; tail average, bank blend and final norm restore like mlp_bank.

## Pre-registered test

Seed-999 pair against a fresh f369135 arm (label `moe768-shared256`). Seeds 1000-1003 if loss beats the control by
> 2 mnat, or loss <= +0.5 mnat with a saving at <= 1.2 mnat per 1%.

```bash
bash tools/run_phase4_pair.sh 2>&1 | tee logs/phase4-moe768-shared256.console.txt
```

CPU: `tests/test_moe_shared.py` (5: knob, init and RNG stream, fp64 reference and gradients, forward placement,
optimizer and tail wiring); suite 85/85.

## Result (seed 999, RTX 5090, 2026-12-18)

| Arm | Commit | Loss | Time |
|---|---|---:|---:|
| Control | f369135 | 3.297353 | 729.023 s |
| moe768 + shared256 | d7f8aba | 3.298764 | 782.430 s |
| Delta | | +1.41 mnat | +53.407 s (+7.326%) |

- Loss: the shared path recovers ~4.1 of moe768's +5.5 mnat, but still loses to the control.
- Time: +53 s, not the -2..+2 s of the cost model. The extra bf16 MLP and its ANVIL bank cost ~62 s over moe768.
- Fails both arms of the rule (loss not < -2 mnat; slower, so no price). Closed unless the shared path gets fp8 and
  a cheaper optimizer path, and even then the loss does not beat the control.
- wandb: baseline-for-moe768-shared256-1gpu-seed-999, moe768-shared256-1gpu-seed-999.
