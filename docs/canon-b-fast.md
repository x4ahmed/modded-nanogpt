# Canon-B kernel experiment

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
lane's rounding bit in other lanes. The 5090 must pass its own byte equality
check and real FP8 comparisons. No 5090 performance or loss result yet.
