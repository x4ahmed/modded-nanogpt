# Canon-B kernel experiment

**Status (2026-12-19)** Lower loss on both seeds and slower on both. The combined kernels missed the loss and time targets. Inspect the existing timing logs first.

## Acceptance criteria

Branch `experiment/canon-b-fast` is based on the frozen #422 port f369135.
Keep the Canon-B model of 57d0501 including all taps on layers 8 and 10, all
1,049 updates, training data, optimizer, validation and the original timer.
RTX_CANON_B=1 alone retains original Canon-B. RTX_CANON_B_FAST defaults to off.
The modes reuse, fused and both isolate the forward, backward and combined
changes. With both flags unset the #422 path is unchanged.

Print RTX_CANON_B_FAST mode=<mode> at startup. Verify nonzero taps, zero
identity, segment boundaries, shifted keys, SSMax, FP8 layouts and gradients
against the original. Profile real widths on the same GPU before full pairs.
The seed-999 target is to recover 16.316 s if the gap repeats, retaining a
mean improvement of at least 0.002 validation loss across fresh pairs.

## Implementation

- `track_1_short/perf/kernels/canon_fast.py` has the two training kernels.
  Each forward program processes four runs of eight tokens. Per channel it
  loads the first three predecessors and rolls them through the eight outputs,
  checking the segment ID before every use. This trades the original 128
  logical references per 32 positions for up to 44. Actual memory traffic
  depends on caching.
- Backward fuses the normalization, rotary and SSMax derivatives with the
  transposed filter, partial tap gradients and dual FP8 stores. Each program
  owns one packed Q, K or V head and 32 positions. A four-row lookahead
  provides the three successors, including the shifted key case in layer 10.
  Only owned rows contribute to reductions. BF16 rounding precedes the filter
  and FP8 quantization. No global BF16 intermediate gradient is allocated.
  The partial tap and SSMax reductions remain separate.
- `qkv_rope.py` selects the kernels. The original implementation remains
  available for comparisons. BF16 evaluation is the original Canon-B path.

## RTX 5090 run

From a clean checkout of this branch on the allocated GPU with the environment active, run

```bash
bash tools/run_phase4_pair.sh
```

The launcher runs the isolated check and profile, both smoke tests, then
999 control/candidate and 1000 candidate/control. The candidate uses
`RTX_CANON_B=1 RTX_CANON_B_FAST=both`. The control is the frozen
`pr422-moe-baseline`. The pair runner verifies the configuration and update
count, saves logs and restores the branch. A failed correctness check stops
the batch. Timing alone does not select or exclude any variant.

`CANON_TOTAL` reports the sum of the two per-layer medians in microseconds.
`baseline` is the unfiltered packed projection, `off` is original Canon-B,
`reuse` is the new forward only, `fused` is the new backward only and `both`
enables both. Negative vs_original_us means a saving. These are warmed CUDA
graph replays over the projection and its backward at 16,384 tokens, with
synthetic inputs and fixed output gradients. They exclude attention itself,
segment preparation, optimization and the rest of the trainer. Compare
`PAIR_COMPLETE` and `PAIRED_SUMMARY` for end-to-end effects. A negative
microbenchmark delta cannot establish a full training speedup.

## Local verification and limitations

CPU tests cover the index math, segment boundaries, switches, launcher and
pair reports. A temporary checkout exercised the full launch order with mock
training and verified that failed checks stop the run. The two widths compiled
for SM120 with native e4m3 conversion. The local SM86 laptop ran the FP32
matrix multiplication substitute, actual Triton filtering, CUDA graph replay
at reduced size and compiled forward/backward. In the nonzero filter comparison
all forward outputs matched and the largest relative gradient error was below
0.00005. The SM86 software FP8 conversion produced unequal row and column bytes
in both original and fused paths. The generated emulation code reused one
lane's rounding bit in other lanes. The 5090 launcher runs its own byte equality check and real FP8 comparisons before profiling.

## Paired results on the RTX 5090 (2026-12-19)

The launcher tested both optimizations together against the frozen #422 port.
The expected commits are `049e12f` and `f369135` from the branch and launcher.
The pasted summary did not include the arm commit lines. The isolated comparisons
below use the same inputs. Only the combined candidate got full paired runs.

| Seed | Baseline loss / s | Combined loss / s | Loss change | Time change |
| --- | --- | --- | --- | --- |
| 999, control first | 3.297165 / 712.938 | 3.295357 / 725.167 | −0.001808 | +12.229 s (+1.715%) |
| 1000, candidate first | 3.295441 / 706.398 | 3.294170 / 743.520 | −0.001271 | +37.122 s (+5.255%) |
| Mean | 3.296303 / 709.668 | 3.294764 / 734.344 | −0.001540 | +24.675 s (+3.485%) |

The mean row uses PAIRED_SUMMARY for changes. The displayed per-seed times average to +24.6755 s.
The sample SD of the paired differences was 0.000380 loss, 17.602 s and 2.503 percentage points.
The respective standard errors were 0.000269, 12.4465 s and 1.770 points. With two pairs the
direction is informative, but the size of the effect remains uncertain.

### Isolated projection profile

Sum of the two per-layer medians in microseconds per microbatch. Differences use
the profiler's own rounded fields.

| Mode | Projection plus backward | Change vs original Canon-B | Change vs #422 |
| --- | ---: | ---: | ---: |
| #422 | 1154.47 | −410.71 | 0.00 |
| Original Canon-B | 1565.18 | 0.00 | +410.71 |
| Window reuse | 1567.19 | +2.00 | +412.71 |
| Fused backward | 1471.79 | −93.40 | +317.31 |
| Both | 1479.04 | −86.14 | +324.57 |

- Fusion alone recovered 22.7% of the isolated overhead. Window reuse showed no measured saving. No variance was reported for these medians.
- The combined projection remained 324.57 µs above #422. A linear extrapolation over 17,620 microbatches gives about 5.72 s. This estimate excludes the rest of the trainer. The full paired time penalties differed by 24.893 s, so attributing all the slowdown to the projection would be unwarranted.
- Fused-only beat both by 7.25 µs in the profile, roughly 0.13 s per run if it scales linearly. Switching that flag alone is unlikely to recover the full gap.
- [Original Canon-B](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/canon-b/docs/canon-b.md) improved loss by 0.002675 on one seed. These new runs improved loss twice, but neither met the 0.002 quality target. There was no paired original-vs-combined training comparison.

### Next diagnostic

Before another full run, inspect the existing cumulative times by stage and the
last increment from training through finalization. Look for an isolated stall
or a consistent penalty across both seeds. The checkpoints below approximate
the stage transitions because the trainer prints every 25 steps.

```bash
grep -hE '^(CANON_PROFILE |PAIR arm=|step:(275|600|975|1025|1049)/1049 |final_val_loss=)' ~/speed-run/modded-nanogpt/logs/canon-b-fast-*.console.txt
```
