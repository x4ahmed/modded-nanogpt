# Direct accumulation on the original 8 x 1024 model

**Status (2026-12-25)** Fused accumulation saved 1.057% on average across
two RTX 5090 pairs. Both losses rose by less than 0.0001. Use fused
8 x 1024 as the RTX reference when comparing expert shapes.

## Acceptance criteria

Branch directly from pr422-moe-baseline f369135. Both arms use the original
eight 1024-wide experts, top-1 router, five MoE layers, initialization, data,
1049 updates, validation and compile settings. Each seed has a fresh control
on the frozen branch. Run 999 control first and 1000 candidate first.
Compare only within pairs. Look for savings in both runs and stable loss.
Test off-by-default behavior, kernel agreement, smoke settings, startup
proof, full-run parsing and alternating order. GPU checks run before timing.

Only RTX_MOE_FUSED_ACCUM=1 changes computation. Require the proof
`RTX_MOE_FUSED_ACCUM enabled=1 rounding=bf16 sum=fp32`. Require exact agreement
for both expert projections after 8 and 24 microbatches including empty
experts. Keep BF16 rounding before FP32 accumulation and clear the sum on
release and reset. The control and candidate both use stock ANVIL.

## Interpretation

This isolates the extra collection pass of the one-GPU port. The flag
changes the expert gradient destination to the running FP32 sum. Each
contribution rounds to BF16 before the add. The model, eight-expert router,
optimizer and schedule stay on their original #422 paths. The old 16 x 768
comparisons changed additional variables.

MOE_PROFILE reports original minus fused weight-gradient time per
microbatch. Positive saves time. Multiply by 17,620 to estimate the full
gradient saving in microseconds. Compare the estimate with timed pairs.
The eight-GPU implementation already consumes the expert gradient buffer
in place, so do not project this saving onto H100.

## Launch and timing diagnostics

After fetching origin and switching to experiment/moe-8x1024-fusion on
an allocated RTX 5090, use the batch entry point from the repository root.

```bash
python -u tools/run_moe_investigations.py
```

The batch reads existing pair reports, then runs the fusion and ANVIL
branches sequentially. For this branch alone use
`bash tools/run_phase4_pair.sh`. Use `python tools/moe_timing.py` for
a read-only report. Missing archived logs produce warnings.

MOE_WINDOWS compares 42 intervals of cumulative training times. Signs
are candidate minus control. The last increment after the final training
line is separate. The sensitivity column removes the largest absolute
interval difference for diagnosis only. Keep the unadjusted total for
decisions. MOE_RANGE shows where differences accumulate. MOE_DRIFT compares
the same settings across batches by seed and is only a noise diagnostic.
The recorded step times are approximate wall times, not GPU kernel events.

## RTX 5090 result (2026-12-25)

The batch above used fresh #422 port controls (f369135). Candidate 1c663c5
is inferred from the launch branch because the excerpt omits commit lines.
Seed 999 ran control first. Seed 1000 ran candidate first.

| Seed | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| 999 | 3.296819 / 707.515 | 3.296846 / 701.995 | +0.000027 | −5.520 s (−0.780%) |
| 1000 | 3.295919 / 708.462 | 3.295989 / 699.011 | +0.000070 | −9.451 s (−1.334%) |
| Mean ± sample SD | | | +0.0000485 ± 0.0000304 | −7.486 ± 2.780 s (−1.057 ± 0.392%) |

Paired SE and t were 0.0000215 and +2.26 for loss, 1.966 s and −3.81
for time, 0.277 percentage points and −3.82 for relative time. Two pairs
give only one degree of freedom. The console mean loss rounds to +0.000048.

- Fusion saved 264.22 µs per microbatch in the profile, projecting 4.656 s
  over 17,620 microbatches. The full-run saving exceeded this by about 2.83 s.
- It won 33/42 and 42/42 windows. Removing the largest difference left
  5.084 and 8.601 s saved. Windows within each run are correlated.
- Earlier fused 16 x 768 beat stock #422 in 39/42 and 41/42 windows.
  With fusion on both sides, it won 26/42 and 4/42 against 8 x 1024 and
  took 0.540% longer overall. Changing shape alone also took 0.849% longer.
  The original 2.151% saving cannot be assigned to expert count.
- These isolated pairs miss the 2% speed target. The eight-GPU implementation
  already uses the gradient buffer in place. No H100 speedup was measured.
