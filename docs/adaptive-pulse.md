# Adaptive pulse on the #422 RTX port

## Pilot design and acceptance criteria

Start from pr422-moe-baseline f369135. Keep the 1,049 updates and validation
unchanged. RTX_ADAPTIVE_PULSE defaults to off. This is a quality screen.
The pilot found repeated gradient reversals but no consistent loss stall.
A single short pulse may be much smaller than the run-to-run noise.

- Only the input projection of the dense MLP at layer 10 (zero-based
  mlp_bank matrix 6) receives a pulse. Scale its staged ANVIL effective LR
  by 0.90 on two consecutive updates. The optimizer uses this rate for
  both the direction and its gated decay term. Preserve all other rates,
  the base decay coefficient, momentum rules, Adam and the scheduler.
- Use one-based printed updates 361–410. Keep the gradient at 360 as
  history. At t use the four observations ending at t, each containing
  the cosine with the previous gradient and the matrix's fraction of
  the dense MLP bank's squared gradient norm. Use the released BF16
  gradient reduced to the optimizer, accumulated statistics in FP32.
- Adaptive mode fires once on the first complete window with mean cosine
  below −0.80 and mean share above 0.55. Earliest start 364, latest 409.
  Zero norms invalidate the window. No trigger means no pulse, reported
  as a miss. Random mode collects identical measurements and selects a
  start uniformly in 364–409 using an isolated, seeded RNG. Both modes
  return to the scheduled rate after two updates. Do not retry misses.
- Confirm pulse location, actual per-matrix rates and recovery in the logs.
  Check the startup proof, window audit and final validation. Exercise
  both modes on synthetic data and replay the recorded pilot signals.
  The two-update training smoke test only checks startup and integration.
- Use seeds 1001 and 1002 in opposite orders, sharing one fresh unchanged
  control within each seed. Compare adaptive against both control and
  random timing. Require two actual pulses on different starts from the
  random controls, lower validation loss against both comparators on both
  seeds and mean gain over 0.002 vs stock to justify expansion. Retain all
  results. A miss or timing collision limits the timing comparison.

## Run on one allocated RTX 5090

```bash
source ~/venvs/nanogpt/bin/activate &&
cd ~/speed-run/modded-nanogpt &&
git fetch origin &&
git switch experiment/adaptive-pulse &&
git pull --ff-only &&
mkdir -p logs &&
set -o pipefail &&
bash tools/run_adaptive_pulse.sh 2>&1 | tee "logs/adaptive-pulse-$(date -u +%Y%m%dT%H%M%SZ).txt"
```

The script runs the synthetic checks and two startup smoke tests. Full
runs use stock, adaptive, random on 1001 and random, adaptive, stock on
1002. Random starts are 367 and 397. Each treatment observes the same
signals and records the actual rates for the affected steps and recovery.
No training or data RNG is consumed by timing selection. The stock
checkout does no logging beyond its usual output.

```bash
grep -hE '^(PULSE_CHECK|PULSE_RESULT|PAIR_COMPLETE|PULSE_SUMMARY|PAIRED_SUMMARY|RuntimeError|Traceback)' ~/speed-run/modded-nanogpt/logs/adaptive-pulse-*.txt
```

Each seed report under logs/pairs contains all three commits, validation
losses, training seconds, pulse timing, LR checks and per-update training
loss on 360–426 for adaptive and random. PULSE_RESULT reports adaptive
minus each comparator. Negative favors adaptive. next8_vs_random compares
the same eight training batches immediately following the adaptive start,
even if the random intervention falls outside them. This diagnostic can
reflect divergence before the trigger. Judge the screen by final validation.
PULSE_SUMMARY reports misses and exact collisions through the distinct count.
The stock timing includes no pulse detection costs. The two instrumented
arms include the detector and diagnostics.

## Pre-run verification

The two archived gradient traces reproduced starts 364 on seed 999 and
371 on seed 1000 using their recorded dot products and norms. The replay
only checks timing. The original model trajectories contain no pulses.
The earlier window screening counted all flags in 361–410. This run uses
four complete observations within the window and leaves room for recovery.
The full-size RTX 3050 component test checked the native ANVIL scalar
buffer with a synthetic gradient and a recording callback. The full
optimizer and training path still require the allocated 5090.
