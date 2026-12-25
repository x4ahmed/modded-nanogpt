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

Batch `20261225T132159724910Z`. The user-provided ZIP confirms bdb18b8
against #422 f369135. All 18 reports of W&B imports indicate success.

| Seed | Stock loss / s | Adaptive loss / s | Fixed loss / s | Observe loss / s |
|---|---|---|---|---|
| 1001 | 3.294776 / 707.711 | 3.294648 / 714.616 | 3.294362 / 718.787 | 3.294578 / 717.029 |
| 1002 | 3.298429 / 705.400 | 3.297863 / 718.611 | 3.297320 / 719.441 | 3.298064 / 708.014 |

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

### Trace audit

Run `python tools/audit_pulse_sweep.py logs/pulse-sweep-20261225T132159724910Z.zip`.
SHA256 `9ab842cf24ccfad2b656209169c26c4cc1e0ff2fb283574de31f1b1e426270b7`.
All 28 windows passed. Replaying the four-step rule and seeded controls
reproduced every start. Recorded rates for 22 pulses matched their intended
scales on both updates and recovered on the third.

At 364 on seed 1002, the four-step cosine and share were −0.916 and
77.4% for adaptive, −0.716 and 59.0% for deep, −0.455 and 47.6% for repeat.
Deep missed the cosine threshold. Repeat missed both. Their first starts
were 364, 380 and 367 respectively. Differences were present at the first
logged loss on update 360, before any pulse. The cause is unresolved.

Training loss differences in millinats on aligned updates appear below.
The trigger batch is computed before its optimizer update. Pre averages
the four batches through that batch. Post averages begin one batch later.
Change is next 8 minus pre. A negative change favors the first arm.

| Comparison | Seed | Start | Pre | Next 4 | Next 8 | Next 16 | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| Adaptive − random | 1001 | 364 | −3.131 | −3.900 | −3.000 | −3.929 | +0.131 |
| Adaptive − random | 1002 | 364 | +0.767 | +0.441 | −0.808 | −0.241 | −1.575 |
| Adaptive − observe | 1001 | 364 | −9.161 | −3.490 | −3.753 | −3.673 | +5.408 |
| Adaptive − observe | 1002 | 364 | +4.349 | −0.163 | +0.845 | +0.674 | −3.504 |
| Fixed − observe | 1001 | 386 | −1.665 | −3.315 | −3.475 | −0.289 | −1.810 |
| Fixed − observe | 1002 | 386 | +1.746 | +1.730 | −1.653 | −1.715 | −3.399 |

- Adaptive already led random on 1001. Random fired at 367 inside
  the comparison period on that seed. The two random modes received the
  same first pulse on each seed, yet their next-eight training losses
  differed by −3.293 and +5.723 mnat before any further pulses.
- For fixed versus observe, repeat the change calculation with hypothetical
  starts 364–378, before either arm changed rate. These 15 overlapping
  windows span −2.743 to +2.960 and −3.981 to +4.150 mnat respectively.
  Both observed changes fall inside these ranges. This is a scale check,
  not a significance test. At updates 403–426 fixed averaged +1.073 and
  +0.591 mnat worse than observe despite slightly better final validation.
- The adaptive run's next-eight mean gradient cosine was more negative
  than observe on both seeds (−0.664 vs −0.595 and −0.742 vs −0.658).
  There is no consistent evidence of weaker reversals or faster progress.
- Before more full runs, replay the same model, optimizer, RNG, data and
  schedule state just before intervention on identical batches. Compare
  duplicate no-pulse replays first to measure residual variation, then
  compare 0.90× against 1.00× for two updates across several checkpoints.
  The ZIP contains summaries only. This test needs a fresh checkpoint.
