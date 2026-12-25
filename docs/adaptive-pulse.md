# Adaptive pulse on the #422 RTX port

**Status (2026-12-25)** 18/18 RTX 5090 runs complete. The adaptive
screen missed. Fixed timing led on mean validation loss (−0.000762)
and was 1.778% slower. No mode met the quality target or saved mean time.

## One-command extended screen

Keep the original adaptive, random and unchanged #422 comparison as primary.
The extended batch uses one fresh stock control per seed, 1001 and 1002,
in reverse orders. Each arm uses 1049 updates. All changes target only
layer 10 matrix 6 for two updates at a time. RTX_ADAPTIVE_PULSE defaults
to off. Additional modes are exploratory.

| Mode | Effective rate | Start rule |
| --- | --- | --- |
| observe | unchanged | log all three windows without changing any rate |
| fixed | 0.90× | update 386, near the middle of the eligible range |
| deep | 0.75× | first reversal, test stronger damping |
| boost | 1.10× | first reversal, test the opposite direction |
| repeat | 0.90× | first reversal independently in each pilot window |
| random3 | 0.90× | one independent uniform start per window using a private RNG |

The windows are 361–410, 518–567 and 609–658. Each resets its four-sample
history, uses the preceding gradient and allows starts from offset 3 to
48. Misses stay in the results. Compare repeat with random3 for timing
only when counts match. A start one step apart overlaps the other pulse.
Check RTX_ADAPTIVE_PULSE startup, PULSE_AUDIT and exact LR recovery per
window in synthetic tests and full runs. Compare final validation against
stock and observe. Use aligned training losses and gradient traces around
each event to examine short-lived effects. If an exploratory arm leads,
confirm it separately on fresh seeds before considering a shorter schedule.

Run the command below with `bash tools/run_adaptive_pulse.sh --sweep`
in place of `bash tools/run_adaptive_pulse.sh` and use a pulse-sweep log
name. This includes the original six runs. Run only one launcher at a time.
The first order is stock, adaptive, random, fixed, observe, deep, boost,
repeat, random3. The second order is its reverse. Both smoke tests and
the synthetic checks run before the 18 full runs. Allow at least 3.6 hours
for timed training at 720 seconds per run, plus compilation and uploads.

PULSE_ARM reports starts (0 for no action) and per-seed deltas.
PULSE_TIMING identifies misses or overlapping pulses. PULSE_SWEEP reports
averages for each mode. PULSE_BUNDLE prints the ZIP of seed reports and
summary. Each signal row contains cosine, squared gradient share and
validity. Local differences use the same updates as observe, four batches
through the trigger and the next 4, 8 and 16 batches. Observe records all
three windows while single-pulse modes record only the first. Later
interventions can inherit an earlier change. Timing relative to stock
includes instrumentation. A short-lived improvement alone cannot
establish a gain in final quality or training speed.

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
optimizer and training path were subsequently exercised on the 5090.

## Sweep results (2026-12-25)

Run on the allocated RTX 5090 from the experiment checkout.

```bash
bash tools/run_adaptive_pulse.sh --sweep
```

Batch `20261225T132159724910Z`. Expected code bdb18b8 against #422
f369135 based on the launcher. Source is the pasted console summary.
The ZIP is needed to verify the exact commits, individual traces and
absolute results for seed 1002. Seed 1001 stock ran at 3.294776 in
707.711 s and adaptive at 3.294648 in 714.616 s.

Each cell is the run minus its own seed's fresh stock control.
Loss is in millinats (0.001 loss). Times are percentage changes.
Means follow PULSE_SWEEP. SD is the sample deviation of printed deltas.

| Mode | Starts 1001 / 1002 | Loss 1001 / 1002 | Mean ± SD | Mean vs observe | Time 1001 / 1002 | Mean ± SD |
|---|---|---:|---:|---:|---:|---:|
| Adaptive | 364 / 364 | −0.128 / −0.566 | −0.347 ± 0.310 | −0.066 | +0.976 / +1.873 | +1.424 ± 0.634 |
| Random | 367 / 397 | +0.314 / −0.574 | −0.130 ± 0.628 | +0.152 | +0.349 / +0.669 | +0.509 ± 0.226 |
| Fixed | 386 / 386 | −0.414 / −1.109 | −0.762 ± 0.491 | −0.480 | +1.565 / +1.991 | +1.778 ± 0.301 |
| Observe | none | −0.198 / −0.365 | −0.282 ± 0.118 | 0 | +1.317 / +0.371 | +0.844 ± 0.669 |
| Deep | 364 / 380 | −0.609 / −0.389 | −0.499 ± 0.156 | −0.218 | +0.353 / +1.116 | +0.735 ± 0.540 |
| Boost | 364 / 364 | −0.588 / −0.170 | −0.379 ± 0.296 | −0.098 | +0.383 / +0.614 | +0.498 ± 0.163 |
| Repeat | 372,526,612 / 367,531,617 | +0.127 / −0.471 | −0.172 ± 0.423 | +0.109 | −0.306 / +0.695 | +0.194 ± 0.708 |
| Random3 | 367,533,617 / 397,559,638 | +0.590 / +0.382 | +0.486 ± 0.147 | +0.768 | +0.467 / +1.050 | +0.759 ± 0.412 |

- Adaptive beat random by 0.442 mnat on 1001 and lost by 0.008 on 1002.
  It beat both controls once and missed the required mean gain over 2 mnat.
  Adaptive loss SE was 0.219 mnat (paired t = −1.58, one degree of freedom).
- Fixed beat adaptive by 0.286 and 0.543 mnat. Its stock comparison had
  SE 0.348 mnat (t = −2.19). The lead is exploratory after eight comparisons
  sharing two controls. The measured time includes diagnostics and machine
  variation. The fixed implementation still computed the detector.
- Repeat beat random3 by 0.463 and 0.853 mnat but trailed observe by
  0.109 mnat on average. Random3 lost to stock twice.
- Inspect the first four gradient observations and pre-pulse losses in
  `pulse-sweep-20261225T132159724910Z.zip`. On seed 1002, adaptive,
  deep and repeat first fired on 364, 380 and 367 despite identical
  eligibility rules. Differences arise before dose can explain them.
  Check threshold margins and the next 4/8/16 losses against observe
  before deciding whether a fixed pulse without detection deserves testing.
