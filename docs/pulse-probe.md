# Gradient pilot for learning-rate pulses

## Pilot results · 2026-12-25

**The gradient reversal repeats. Its cost to learning is unresolved.**
The strongest candidate for a controlled test is the layer 10 dense MLP
input projection at updates 361–410. No intervention was made.

### Logging check

Both controls used f369135. The logged build was 8623b8c. The ZIP passed
its CRC check. The four bank traces per seed cover all 1,049 training
updates. All 8,392 bank rows agreed with the norms and cosines reconstructed
from the per-matrix data. The first update has no direction history.

| Seed | Control loss / s | Logged loss / s | Loss change | Time change |
| --- | --- | --- | --- | --- |
| 999 | 3.297279 / 710.209 | 3.296879 / 725.179 | −0.000400 | +14.970 s (+2.108%) |
| 1000 | 3.295905 / 709.761 | 3.295509 / 728.144 | −0.000396 | +18.383 s (+2.590%) |
| Mean ± sample SD | | | −0.000398 ± 0.000003 | +16.677 ± 2.413 s (+2.349 ± 0.341 percentage points) |

The two logged runs took longer. Time differences include machine drift.
The loss differences are small relative to past repeat variation. Identical
training trajectories were not established. The learning rate was unchanged.

### Discovery and replication

The MLP bank stores projection pairs in layer order 0, 2, 4, 10, 8, then
padding. Zero-based matrix index 6 is the layer 10 input projection.
For each update compute its gradient cosine with the previous gradient
and its share of the squared gradient norm of the dense MLP bank. Flag
the update when their trailing four-update means are below −0.80 and
above 55%, respectively. This rule uses only pre-update signals.

On seed 999, choose the three non-overlapping 50-update windows with the most
flags, staying inside one training stage, prefix weight, sampled vocabulary
and momentum blend. Check the same windows and thresholds on seed 1000.

| Printed updates | Flags out of 50 (999 / 1000) | Median cosine (999 / 1000) | Median share (999 / 1000) |
| --- | --- | --- | --- |
| 361–410 | 20 / 18 | −0.825 / −0.808 | 61.9% / 62.0% |
| 518–567 | 19 / 10 | −0.766 / −0.608 | 57.8% / 54.4% |
| 609–658 | 23 / 13 | −0.849 / −0.769 | 67.0% / 55.8% |

Each flag is a qualifying update. Consecutive flags may belong to one
episode. The windows are descriptive, selected retrospectively. Across
the full traces 117 and 89 updates qualified, only 43 at identical indices.
No flags occurred after update 796.

A global increase has little support from this diagnostic. After update
30 neither seed had two consecutive updates where at least three banks
had positive cosine between the gradient and previous descent direction.
The fast and slow momentum buffers had positive cosine at every bank
observation with history, so a sign test on those buffers alone would
be ineffective. Large negative gradient cosine also does not imply a
large reversal in applied updates. The median gradient cosine with the
previous descent direction for matrix 6 was only −0.033 and −0.034 on
flagged steps.

### Does the pattern predict a stall?

For each seed, greedily match an onset to the nearest unflagged update
16–48 steps away, with the same parity and training regime. Each comparison
uses updates t−7 through t and t+1 through t+8. Exclude the first 30 updates
as event centers and reject overlapping windows or regime changes.
The cosine averaged over the next two updates was more negative after
10/11 onsets for seed 999 and 9/11 for seed 1000. Mean differences were
−0.177 and −0.204. Over the next four updates they were −0.089 and −0.202.
Training loss fell more after the flagged onset in 8/11 and 6/11 comparisons.
These observations do not support a consistent slowdown.

The two seeds share the data schedule. Their first differences in training
loss correlate at 0.998 over steps 596–845. As a secondary check, take
the earliest non-overlapping 16-update windows where precisely one seed
is flagged at t, keeping the same regime restrictions. Compare the change
in the two eight-step mean losses at the same update across seeds.
Progress was worse for the flagged seed in 11/20 comparisons and better
in 9/20. The mean difference was +0.000056 (descriptive SE 0.000492).
The two runs do not establish independence or causality.

### Decision

If testing a pulse, start with a small reduction limited to this one
matrix. Compare the unchanged schedule, a two-update 10% reduction at
the first qualifying onset in the selected window, and an equal pulse
at a randomly chosen matched update. Treat 361–410 as a test region.
Use new seeds and check that triggers actually fire. A short checkpoint
replay with identical batches and fixed evaluation targets can test both
the direction and recovery before full training. Keep evaluation results
out of the online trigger. There is no measured convergence gain yet.

## Acceptance criteria

Observe the unchanged #422 RTX port (f369135). No pulse or schedule change.
With RTX_PULSE_DIR unset, create no trace and run no probe operations.
After the warmup reset, observe the released gradient before each optimizer
step, covering all matrices in qk_bank, vo_bank, mlp_bank and moe_bank.
Exclude Adam, sparse tables and validation gradients. Reductions must leave
weights, gradients, optimizer state and random generators untouched.

Run seeds 999 and 1000 in opposite orders, each with a fresh unlogged control.
Require a two-update RTX smoke check, a PULSE_PROBE startup line, 1,049
complete updates per trace, finite statistics and full final validation.
Test known directions, zeros, non-finite data, schedule boundaries, exact
master-weight reconstruction, non-mutation and archive integrity.

## Run on one allocated RTX 5090

From a clean checkout of `experiment/pulse-probe` on the training node:

```bash
set -o pipefail
mkdir -p logs
bash tools/run_pulse_probe.sh 2>&1 | tee "logs/pulse-$(date -u +%Y%m%dT%H%M%SZ).txt"
```

The runner checks the frozen baseline and the instrumented build with two
smoke updates each. It runs control then trace on 999 and trace then
control on 1000. All four training runs keep the same learning rates,
batch schedule, data settings and validation. The normal paired runner
attempts W&B metrics upload after training. The diagnostic files stay local.
Use the ZIP path printed by `PULSE_READY`. Each batch has a new directory.
The two smoke updates are stored separately and excluded from the archive.

## Reading the data

- Each seed CSV has 4,196 rows, one per update and bank. Updates start
  at 1 as in the training console. The loss is the current batch's
  pre-update objective per token and is repeated across banks. The
  sampled_classes field is zero on full-softmax steps. LR limits describe
  active matrices including their shape and projection multipliers.
- grad_norm is the L2 norm of the released optimizer gradient after
  accumulation and BF16 conversion. grad_norm_per_token multiplies it by
  8 / batch_tokens to undo virtual rank averaging and normalize the sum.
  Keep comparisons within a bank and phase. A batch-size change also
  changes gradient noise.
- cos_prev_grad compares adjacent released gradients. cos_fast and
  cos_slow compare the gradient with each pre-update momentum buffer.
  cos_fast_slow measures agreement between the buffers. They share
  history, so a high value alone is weak evidence. The slow buffer
  accumulates from the start and joins the update on printed step 515.
- cos_prev_move compares the current gradient with the previous master
  weight minus the current master weight, including decay. Positive means
  the last movement is still downhill to first order on the current batch.
  A blank cosine means at least one vector was zero. Treat step 1 as
  having no history.
- NPZ files hold FP32 sums of squares and dot products for every matrix,
  indexed by update minus one, matrix slot and field. Read `fields` for
  their order. Multiply each bank's `_base_lr` array by lr_factor for
  per-matrix rates. Zero rates indicate frozen slots. CSV statistics sum
  the matrix contributions before computing norms and cosines.
  The archive contains no individual gradient elements or raw tokens.
- pairs.json provides both commits, paired time and loss measurements.
  Use the time difference to estimate logging overhead only. Training
  time includes reductions and CSV flushes, excluding final packaging.

## Analysis plan

1. Develop hypotheses on seed 999 only. Compare like-for-like windows
   within a phase and sampled vocabulary regime. Separate transitions in
   prefix weights, the momentum blend, batch size and the extension.
   The training target changes over time, including the MTP weights.
2. Look for persistence, reversals and unusual magnitudes against a
   trailing reference. A trigger for step t may only use information
   available before that update. Evaluate subsequent 4–16 step behavior,
   with non-overlapping windows and matched nearby controls. Discard
   windows crossing a regime change. Freeze the rule before checking 1000.
3. This is observational. A pattern can identify candidate times but
   cannot establish that increasing or lowering the rate helps. A later
   experiment should compare triggered, equally frequent random pulses
   matched by phase and an unchanged schedule on fresh matched seeds.
   Keep validation separate from trigger design.
