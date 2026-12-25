# Fixed layer 10 learning-rate dip

**Status** Ready for paired RTX 5090 testing. No new training result yet.

The earlier fixed pulse averaged −0.000762 final loss vs stock with
1.778% more training time on seeds 1001 and 1002. Gradient monitoring
alone averaged −0.000282 and +0.844%. Those two seeds selected this
setting, so we use new seeds for confirmation. The matched checkpoint
test did not establish that gradient reversals provide useful timing.

## Plan and acceptance criteria

Start directly from pr422-moe-baseline f369135. With RTX_FIXED_PULSE=1
apply 0.90× to the current FP32 effective ANVIL rate of layer 10 c_fc
(mlp_bank matrix 6) on one-based updates 386 and 387. This includes
the original gated decay. Return to the scheduled rate on update 388.
No gradient measurements, learned trigger, repeated intervention or
change to other settings. Off by default. Keep the 1,049 updates,
validation, data, optimizer and model identical to the #422 port.

Test the four boundary updates and full schedule with a simulated bank,
including untouched matrices, changing rates, stale rates and recovery.
Check the knob, both arm orders and rejection of missing proof. Require
RTX_FIXED_PULSE and a successful FIXED_PULSE_CHECK on the candidate
alone. Read back the small rate snapshots after timing. The two-update
smoke runs check startup and layout only. Full runs check the pulse.

All 82 local tests passed, including simulated schedules on CPU and CUDA.
On an RTX 3050 Laptop GPU, the port's BankScalarStaging with the archived
base rates from the fixed arms of pulse-sweep-20261225T132159724910Z
reproduced the exact applied FP32 values at 386–388 on seeds 1001 and
1002. Full training on the RTX 5090 remains unverified.

## Run on one allocated RTX 5090

```bash
bash tools/run_fixed_pulse.sh
```

Seed 1007 runs stock first. Seed 1008 runs the candidate first.
Measure final validation loss and training seconds within each pair.
Report both seeds, including any disagreement. The quality screen is a
mean loss improvement greater than 0.002 with both seeds improving and
no repeatable slowdown. Smaller improvements remain exploratory. The
goal is better validation at similar cost. No direct speedup is expected.
