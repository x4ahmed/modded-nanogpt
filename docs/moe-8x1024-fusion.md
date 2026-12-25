# Direct accumulation on the original 8 x 1024 model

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
