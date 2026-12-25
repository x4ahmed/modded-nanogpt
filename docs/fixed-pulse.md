# Fixed layer 10 learning-rate dip

**Status (2026-12-25)** Two full RTX 5090 pairs complete. The earlier
validation gain did not replicate. Both candidates finished faster, but
the cause remains uncertain. Recommend retaining stock #422.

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
1002. The full runs below checked the applied rates on the RTX 5090.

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

### Result (2026-12-25, seeds 1007 and 1008, commit f8f63d6)

From the shared PAIR_COMPLETE and FIXED_PULSE_CHECK output. Both pairs
used fresh pr422-moe-baseline f369135 controls. Both candidates confirmed
the 10% dip, restoration at 388 and unchanged rates for other matrices.
Changes are candidate minus control.

| Seed, first arm | Control loss / s | Pulse loss / s | Loss change | Time change |
|---|---:|---:|---:|---:|
| 1007, control | 3.296449 / 709.997 | 3.296208 / 700.596 | −0.000241 | −9.401 s (−1.324%) |
| 1008, pulse | 3.294652 / 702.834 | 3.294883 / 698.649 | +0.000231 | −4.185 s (−0.595%) |
| Mean | 3.2955505 / 706.4155 | 3.2955455 / 699.6225 | −0.000005 | −6.793 s (−0.960%) |

| Paired change | Sample SD | SE | t (1 df) |
|---|---:|---:|---:|
| Validation loss | 0.000334 | 0.000236 | −0.02 |
| Training seconds | 3.688 | 2.608 | −2.60 |

- Only one seed improved. The mean is 0.005 millinats against a target
  of 2. The earlier two seeds selected the setting and are excluded from
  the confirmation estimate.
- Both arms omit gradient monitoring and run the same 1,049 updates.
  Changing the rate of one matrix twice removes no scheduled work.
  Opposite run orders reduce order bias, but two pairs cannot establish
  a repeatable speedup. The figures alone cannot identify the cause.
- Deprioritize this pulse for H100 transfer. If the timing difference
  becomes important, first compare two identical stock runs under the
  same conditions and inspect per-window times and device clocks.
