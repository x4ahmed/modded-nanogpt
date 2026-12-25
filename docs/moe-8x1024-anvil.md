# Tall expert ANVIL on the original 8 x 1024 model

**Status (2026-12-25)** The t128 kernel was fastest on RTX 5090. The
profile projects 0.662 s saved per run. Full-run savings varied widely.
Measure the native H100 shape before budgeting a full training pair.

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

## RTX 5090 result (2026-12-25)

The batch above used fresh #422 port controls (f369135) and stock
accumulation in both arms. Candidate db98a98 is inferred from the launch
branch because the excerpt omits commit lines. Seed 999 ran control first.
Seed 1000 ran candidate first.

| Seed | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| 999 | 3.297347 / 707.816 | 3.297587 / 706.460 | +0.000240 | −1.356 s (−0.192%) |
| 1000 | 3.295392 / 715.290 | 3.295921 / 701.053 | +0.000529 | −14.237 s (−1.990%) |
| Mean ± sample SD | | | +0.0003845 ± 0.0002044 | −7.7965 ± 9.108 s (−1.091 ± 1.272%) |

Paired SE and t were 0.0001445 and +2.66 for loss, 6.441 s and −1.21
for time, 0.899 percentage points and −1.21 for relative time. Two pairs
give only one degree of freedom. The runner reported +0.000385 and −7.796 s.

- Four modes matched stock over two synthetic updates on 80 matrices.
  Median times in µs were stock 8797.89, t64 8488.06, t128 8159.42,
  t64k128 8539.62 and p128 8604.85. The independent recheck saved
  630.86 µs per update (8810.06 to 8179.20), about 0.093% of training.
- t128 won 24/42 and 40/42 windows. Omitting the largest difference
  left 0.913 and 13.004 s saved. The seed 1000 control ran 6.828 s
  slower than the same setup in the fusion batch, including 1.121 s in
  steps 701–725. Seed 999 drift was +0.301 s. Keep the paired totals.
- On fused 16 x 768 the earlier t128 test won 38/42 and 41/42 windows,
  but the unchanged model also varied by 16.966 and 6.479 s across batches.
  Sustained timing drift can affect many windows together.
- The result misses the 2% target. The two independent treatments cannot
  be added. Compare stock #422 and t128 at 10 matrices per H100 rank,
  including exactness and full optimizer timing, before a training pool.
