# Tall expert ANVIL on the original 8 x 1024 model

## Acceptance criteria

Branch directly from pr422-moe-baseline f369135. Both arms use the original
eight 1024-wide experts, top-1 router, five MoE layers, initialization, data,
1049 updates, validation and compile settings. Each seed has a fresh control
on the frozen branch. Run 999 control first and 1000 candidate first.
Compare only within pairs. Look for savings in both runs and stable loss.
Test off-by-default behavior, kernel agreement, smoke settings, startup
proof, full-run parsing and alternating order. GPU checks run before timing.

Only RTX_MOE_ANVIL changes computation. Default off. Require the selected
mode in the RTX_MOE_ANVIL proof, and exact state for the 80 expert matrices
after two synthetic updates before full training. Preserve X transpose
times X, all four maps, the momentum rails and the final right multiply.
Both arms use the original gradient collection path. Choose one validated
tile configuration for both seeds before measuring training.

## Interpretation

The expert matrices are 1024 x 768. ANVIL forms a 768 x 768 Gram matrix
by reducing over 1024 rows and multiplies the input by the resulting
polynomial on the right. The optimized launch covers the lower triangle
and writes the reflected tiles. A single owner for each column strip
supplies the input copy needed by the next multiply.

- t64, t128 and t64k128 specialize both tall Gram and square polynomial
  products. p128 keeps the stock tall Gram and changes only the polynomial.
- The profiler checks both momentum buffers, lane energy, low bits and
  weights byte for byte against stock for two complete updates. It chooses
  the fastest exact configuration and measures it again against stock on
  independent timing samples. If none pass, training stops.
- ANVIL_PROFILE reports stock minus candidate microseconds per update.
  Positive saves time. Multiply by 1,049 to estimate the saving in
  microseconds. A slower or tied profile still runs the requested pairs.
- The single GPU owns all 80 matrices. On eight H100s each rank owns 10.
  Retest at the sharded shape on Hopper before assuming transfer.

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
