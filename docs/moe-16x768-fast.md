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

The user supplied both PAIR_COMPLETE lines, PAIRED_SUMMARY and the
profiler output. The pair directory was `logs/pairs/20261224T183858774908Z/`.
The launcher pins #422 at `f369135`. Candidate `d9d8237` is inferred from
the launch branch. The protocol runs the control first for 999 and the
candidate first for 1000.

| Seed | #422 loss / s | Candidate loss / s | Loss change | Time change |
| --- | --- | --- | --- | --- |
| 999 | 3.296893 / 720.222 | 3.296294 / 703.608 | -0.000599 | -16.614 s (-2.307%) |
| 1000 | 3.295779 / 717.773 | 3.295101 / 703.445 | -0.000678 | -14.328 s (-1.996%) |
| Mean | 3.296336 / 718.9975 | 3.2956975 / 703.5265 | -0.0006385 | -15.471 s (-2.151%) |

The mean of the printed loss deltas is -0.0006385. The runner displayed
-0.000638. Percentages below use each pair's own control time.

| Paired change | Sample SD | SE | Paired t |
| --- | --- | --- | --- |
| Loss | 0.00005586 | 0.00003950 | -16.16 |
| Seconds | 1.616 | 1.143 | -13.54 |
| Percentage points | 0.220 | 0.155 | -13.85 |

Both pairs improved both measures. Mean time clears the 2% screen with
loss within +0.002. Two pairs give just one degree of freedom. Treat this
as evidence of preserved quality and a promising speedup.

### What the profiler explains

The RTX 5090 check passed. The direct path matched the reference exactly
over 8 and 24 microbatches across 160 slots, including an empty expert.

| Synthetic median | #422 8 x 1024 | Original 16 x 768 | Fused 16 x 768 |
| --- | ---: | ---: | ---: |
| Expert weight gradients including collection, us/microbatch | 1300.70 | 1302.46 | 896.11 |
| Collection timed alone, us/microbatch | 403.10 | 605.86 | no separate pass |
| Expert ANVIL, us/update | 7599.70 | 11984.54 | 11984.54 |

ANVIL was timed once per shape. The two 16 x 768 paths share that update.
Do not add standalone collection to the first row.

- **At fixed 16 x 768**, fusion saved 406.35 us per microbatch (31.2% of
  the gradient path). This exceeds the 342.62 us break-even estimate from
  the [original pairs](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-16x768/docs/moe-16x768.md).
  Across 17,620 microbatches this projects to 7.16 s. The previous +6.037 s
  slowdown already included the larger optimizer cost.
- **Against frozen #422**, the gradient advantage was 404.59 us per
  microbatch (7.13 s projected). The optimizer cost an extra 4384.85 us
  per update (4.60 s over 1,049 updates). Together these project to 2.53 s
  saved. The remaining 12.94 s of the measured 15.471 s saving is unassigned.
  Isolated medians exclude forward passes, activation gradients, other
  training work and interactions between kernels. They cannot establish
  an end-to-end breakdown or rule out timing drift.
- **Next comparison**. Give 8 x 1024 the same direct accumulation and pair
  it with fused 16 x 768 to isolate the architecture. This requires a
  separate control branch because the current flag only accepts 16 x 768.
  Keep the original #422 baseline frozen.
- The [8-GPU step graph](../track_1_short/perf/cuda_graphs/step_graphs.py#L260-L264)
  already passes the expert gradient buffer directly to the optimizer.
  The single-GPU collection saving cannot be assumed on 8xH100.
