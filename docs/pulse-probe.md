# Gradient pilot for learning-rate pulses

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
