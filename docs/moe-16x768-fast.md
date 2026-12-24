# 16 x 768 with direct expert gradient accumulation

**Status (2026-12-24)** Faster and lower loss in both RTX 5090 pairs
against #422. Mean time fell 2.151% and mean loss fell 0.000638.
The contribution of fusion alone and transfer to 8xH100 remain open.

## Acceptance criteria

Start from pr422-moe-baseline f369135. Keep the 16 x 768 experiment's top-1
routing, initialization, five MoE layers, precision, optimizer and 1049 updates.
RTX_MOE_EXPERTS=16 RTX_MOE_HIDDEN=768 reproduces that architecture.
RTX_MOE_FUSED_ACCUM=1 additionally lets both expert projections add BF16-rounded
weight gradients directly to the FP32 sum. The option defaults off. No other
bank changes. The default control is 8 x 1024. Require the candidate proof
line `RTX_MOE_FUSED_ACCUM enabled=1 rounding=bf16 sum=fp32`.

Test window boundaries, reset and disabled behavior locally. Check exact GPU
agreement with the old accumulation path before training. Compare fresh
controls on one RTX 5090 with seeds 999 and 1000 in opposite orders. Aim for
lower loss without a slowdown in both pairs. The old mean penalty of 6.037 s
over 17620 microbatches implies a target near 343 us/microbatch. This is an
estimate, not a measured cost of accumulation.

## What changes

The two expert gradients in each of five layers used to land in a
160 x 768 x 768 BF16 buffer. Each microbatch then read that buffer back
and added it to the FP32 sum. The new grouped FP8 backward kernel keeps
the same rounding point, then reads, adds and writes the FP32 sum directly.
Each tile has one writer. The trainer owns one shared accumulator for
the expert bank. It skips that bank during collection, then divides the
sum by eight, casts it for ANVIL and clears it on every update as before.
Reset also clears it after warmup. The dense and Adam paths stay separate.

This removes a 180 MiB temporary and 360 MiB of logical reads and writes
per microbatch. Peak memory and actual DRAM traffic may change by different
amounts. Kernel occupancy and the cost of updating the larger bank still matter.

## RTX 5090 protocol

On one allocated GPU in a clean checkout run `bash tools/run_phase4_pair.sh`.
The launcher starts `python -u tools/bench_moe_accum.py` in a separate process.
The profiler checks exact sums for both projections, alternating full and
skewed routing with an empty expert. It measures the original and direct
paths in alternating order and times ANVIL separately. The inputs are synthetic.
Each reported time is the median of 20 warmed CUDA-event samples.

* MOE_DW includes ten weight-gradient calls and collection for one microbatch.
  The standalone collection number is already included in the original time.
* MOE_ACCUM saved_us_per_microbatch compares the two 16 x 768 paths.
  Positive is faster. The target is an estimate based on earlier pairs.
* MOE_ANVIL measures one expert optimizer update per shape, excluding the
  gradient handoff, FP8 cache refresh and communication.
* MOE_PROFILE status=pass confirms correctness checks and completion.
  Timing is diagnostic. A numerical failure aborts before the full runs.

Next the runner checks both arms for two updates, then runs #422 followed by
the candidate for 999 and the reverse order for 1000. Use PAIR_COMPLETE and
PAIRED_SUMMARY to judge loss and end-to-end time against #422. The full runs
compare the combined architecture and optimization with #422. Only the
microbenchmark isolates the effect of fusion at fixed shape.

## Local checks

93 CPU tests passed. The RTX 3050 tested the isolated BF16-to-FP32 addition
against the original across windows of 8, 16, 24, 20 and 8 microbatches.
Both FP8 operand orders compiled offline for SM120.

## RTX 5090 paired results (2026-12-24)

Did direct expert gradient accumulation preserve the 16 x 768 loss advantage
and remove the slowdown against the frozen #422 port?

```bash
bash tools/run_phase4_pair.sh
```

The user reported the seed 1000 line and the two-seed summary from
`logs/pairs/20261224T183858774908Z/`. The launcher pins #422 at
`f369135`. Candidate `d9d8237` is inferred from the launch branch.
The protocol runs the control first for 999 and the candidate first for 1000.

| Seed | #422 loss / s | Candidate loss / s | Loss change | Time change |
| --- | --- | --- | --- | --- |
| 999 (estimated) | unavailable | unavailable | -0.000598 | -16.614 s (-2.306%) |
| 1000 | 3.295779 / 717.773 | 3.295101 / 703.445 | -0.000678 | -14.328 s (-1.996%) |
| Mean reported | | | -0.000638 | -15.471 s (-2.151%) |

The 999 changes are twice the rounded mean minus the printed 1000 change.
Rounding can affect the last digit. The arm-level numbers for 999 were
absent from the excerpt. The statistics below use those approximate changes.

| Paired change | Sample SD | SE | Paired t |
| --- | --- | --- | --- |
| Loss | 0.000057 | 0.000040 | -15.95 |
| Seconds | 1.616 | 1.143 | -13.54 |
| Percentage points | 0.219 | 0.155 | -13.88 |

- Both pairs improved both measures. The mean clears the 2% time screen
  with loss within +0.002. At two pairs there is just one degree of freedom.
  The small loss difference is consistent with preserving quality.
- The [original 16 x 768 experiment](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-16x768/docs/moe-16x768.md)
  averaged -0.001077 loss and +6.037 s. Each batch used separate controls.
  The 21.508 s difference between the paired means cannot isolate fusion.
- Inspect the raw 999 result, arm hashes, gradient and ANVIL profile before
  attributing the saving. To test architecture, apply the same accumulation
  method to 8 x 1024 and compare with fused 16 x 768 in matched runs.
  The current flag only accepts 16 x 768. Keep the frozen control unchanged.
- The 8-GPU step graph already passes the expert gradient buffer directly
  to the optimizer. The single-GPU collection cost does not transfer directly.
  See [step_graphs.py](../track_1_short/perf/cuda_graphs/step_graphs.py#L260-L264).
