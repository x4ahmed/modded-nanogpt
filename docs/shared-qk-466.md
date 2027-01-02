# Shared Q/K projection on the #466 port (`analysis/shared-qk-466`)

**Status (2027-01-02)**. All RTX 5090 checks and benchmarks passed. No configuration covered its estimated loss
cost in both timing modes. Hold training pending a decision on the dense BF16 control. Training speed, validation
loss and 8xH100 transfer remain open.

User request (2027-01-02), after the Q/K/V sharing diagnostic (`analysis/qkv-share-466`, docs/qkv-share-466.md):
test whether Q and K share a learned low-dimensional subspace that can cut projection time at preserved quality.
Hardware feasibility first, no training yet. Branch from `experiment/rtx-466` 82ef865 (the local baseline), worktree
`../modded-nanogpt-shared-qk-466`. The #466 architecture and training settings are untouched; nothing here is wired
into the trainer.

## Architecture under test (the user's)

Per attention layer, with V and everything after the projection unchanged (QK-norm, rotary, SSMax, pairing, key offset,
attention):

    Z = s P x        [T, r]            s = the layer's sa_lambdas[0], as on the #466 projection
    [Q; K] = [A; B] Z
    V = s Wv x

P, A, B trainable; Z computed once per forward. Stored as W1 = [Wv; P] (V first, so V and Z come from one GEMM) and
W2 = [A; B]. SVD only for the offline analysis. Model: dim 512, 4 heads of 128; narrow layers 0/2/5 (Q/K 64, V 128,
paired heads), half-V layers 1/8 (64/64), wide layers 3/10 (128/128, key offset). Ranks 128 and 192.

## Phase 1: hardware feasibility (built, not yet run)

`track_1_short/portable/shared_qk.py` writes each path as named steps over a state dict, on the port's own kernels:

- **orig**: #466's projection, PackedFP8QKVFunction's computation step by step: x quantize (e4m3 both layouts), one fp8
  GEMM against the packed [Q; K; V] cache (two on paired layers, so V is dense), the fused QK-norm/rotary/SSMax
  forward, the fused backward that writes the e4m3 QKV gradient in both layouts, the weight- and input-gradient fp8
  GEMMs, and the epilogue (the scale gradient, the s-scaled weight gradients, fp32 accumulation). The GPU check
  compares it with PackedFP8QKVFunction bit for bit.
- **shared**, three precision configurations (the user's, 2027-01-02):
  - fp8: X->[V|Z] fp8; Z quantized (new `quant_into` kernel, both layouts); Z->QK fp8; the same QK-norm/rotary
    forward. Backward: a split copy of #466's fused backward (`shared_qk_kernels.py`; same loads and arithmetic, the
    QK gradient and the V gradient to separate buffers), dZ = G_qk W2 and dW2 = G_qk^T Z in fp8 (dZ sums the Q and K
    contributions in one GEMM), dZ quantized into its slot of the V gradient's buffer so dX and dW1 are one fp8 GEMM
    each, the epilogue.
  - hybrid: X->[V|Z] fp8; Z->QK and its two backward GEMMs in bf16 (no Z quantize; the split kernel writes the QK
    gradient in bf16); dX, dW1 fp8.
  - bf16: every affected GEMM in bf16; no x quantize and no fp8 caches (W1 pre-scaled by s once per step instead),
    bf16 gradients. The x quantize and fp8 caches exist only for this projection, so dropping them is inside scope.
  - `+packed` (paired layers): V and Z from one GEMM, V then copied dense, against two GEMMs (#466's choice).

`tools/shared_qk_bench.py` (RTX 5090) times one microbatch's forward and backward of the path (x in, dX and weight
gradients out) for orig and all shared variants, at the three layer shapes (checked against MODEL_KW and gpt.py) and
the run's three microbatch sizes (16,384 / 20,480 / 24,576 tokens; 10,720 / 576 / 8,704 microbatches per run):

- **graph**: CUDA-graph replays, GPU time without host launch cost (what a CUDA-graphed run, as the 8xH100 record,
  pays). **compiled**: torch.compile of the same steps, launched normally (the port compiles and runs without CUDA
  graphs: host launch cost included). **eager**, and the host's issue time. Interleaved rounds (a fresh random order
  of the variants per round), medians with spread.
- **Per step**: each step captured alone; GPU ms, achieved GB/s and TFLOP/s from a first-order byte/FLOP model
  (`step_model`) against this GPU's measured copy bandwidth and large-GEMM rates: memory-, compute- or overhead-bound.
  An **ideal-fusion bound** per shared variant: Z quantize, dZ-into-G1, the Z->QK GEMM and the dZ GEMM fused into
  neighbours, only their tensor-core time at the peak kept. This models one optimistic fusion scenario. Other kernels and
  memory access patterns can change the result.
- **torch.profiler**: kernels per iteration and device time by kind (GEMM, QK-norm/rotary, quantize, fused
  elementwise, transpose, copy), and the idle share of the end-to-end time.
- **Per optimizer step** (timed apart): the weight caches each path refreshes, s per run over 1,463 steps. Not
  measured: the optimizer's cost for P, A, B (ANVIL on new shapes); it depends on how those matrices would be
  optimized, which is a design choice to discuss before training.

`tests/check_shared_qk.py` (GPU, runs first): split backward against #466's fused backward byte for byte on every shape
(SSMax on, a token count off the kernels' 32-block too), untouched destination columns left as they were; `quant_into`
against torch; the orig steps against PackedFP8QKVFunction bit for bit; every variant's accuracy against fp64 autograd
of its own architecture (shared weights chosen so orig computes the same function, [Wq; Wk] = W2 P); torch.compile
against eager. `tools/shared_qk_summary.py` joins the check, the benchmark and the Phase 2 results into the tables.

Emulated accuracy on CPU (tests/test_shared_qk.py, 256 tokens; relative L2 against fp64): orig and hybrid ~3.8% on q,
k, v, dX and weight gradients, fp8 ~5.3% (the extra Z quantize), bf16 ~0.3%. The scale gradient is one cancelling sum;
against its terms' magnitude every path is within 5e-4.

## Phase 2: quality from the saved diagnostic tensors (done 2027-01-02)

`tools/shared_qk_quality.py` on the final model of the Q/K/V diagnostic run (seed 1400, `rtx466-qkvdiag-20270102T032336Z-
1982291`): the best rank-r shared code in the input's metric (fit on 8,388,608 validation tokens), scored on 2,097,152
others; `docs/shared-qk-466-quality.json`. All are reconstruction proxies; no validation loss of a shared-QK model has been
measured. "indep" is Q and K compressed separately at the same multiply-adds (ranks split to keep the most energy).

| Layer | r | Q err % | K err % | indep Q / K % | cos q / k | worst head | logit RMS / SD | QK MACs saved | all-QKV | est. mnat |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 128 | 3.107 | 2.225 | 4.160 / 3.058 | 0.9827 / 0.9878 | 0.9801 | 0.242 | 50.0% | 3.33% | +1.07 |
| 0 | 192 | 1.368 | 1.047 | 1.774 / 1.396 | 0.9924 / 0.9942 | 0.9909 | 0.164 | 25.0% | 1.67% | +0.49 |
| 2 | 128 | 2.521 | 1.830 | 3.191 / 2.284 | 0.9864 / 0.9887 | 0.9847 | 0.196 | 50.0% | 3.33% | +1.28 |
| 2 | 192 | 1.094 | 0.788 | 1.388 / 0.952 | 0.9941 / 0.9951 | 0.9934 | 0.128 | 25.0% | 1.67% | +0.55 |
| 5 | 128 | 2.309 | 1.642 | 2.679 / 1.966 | 0.9876 / 0.9906 | 0.9858 | 0.176 | 50.0% | 3.33% | +1.77 |
| 5 | 192 | 1.050 | 0.729 | 1.194 / 0.863 | 0.9944 / 0.9958 | 0.9935 | 0.121 | 25.0% | 1.67% | +0.79 |
| 1 | 128 | 1.930 | 1.247 | 2.951 / 1.906 | 0.9896 / 0.9921 | 0.9860 | 0.093 | 50.0% | 3.33% | +0.63 |
| 1 | 192 | 0.711 | 0.467 | 1.113 / 0.745 | 0.9962 / 0.9970 | 0.9949 | 0.054 | 25.0% | 1.67% | +0.24 |
| 8 | 128 | 3.397 | 3.491 | 3.792 / 3.919 | 0.9822 / 0.9807 | 0.9783 | 0.220 | 50.0% | 3.33% | +1.51 |
| 8 | 192 | 1.532 | 1.602 | 1.650 / 1.762 | 0.9920 / 0.9911 | 0.9901 | 0.141 | 25.0% | 1.67% | +0.69 |
| 3 | 128 | 7.642 | 5.396 | 10.260 / 7.392 | 0.9587 / 0.9683 | 0.9473 | 0.289 | 62.5% | 8.33% | +4.02 |
| 3 | 192 | 3.516 | 2.518 | 5.047 / 3.661 | 0.9818 / 0.9860 | 0.9802 | 0.162 | 43.8% | 5.83% | +1.86 |
| 10 | 128 | 5.462 | 5.817 | 6.953 / 6.921 | 0.9696 / 0.9684 | 0.9666 | 0.300 | 62.5% | 8.33% | +3.54 |
| 10 | 192 | 2.687 | 2.878 | 3.455 / 3.520 | 0.9853 / 0.9845 | 0.9836 | 0.200 | 43.8% | 5.83% | +1.75 |

- The shared code beats separate Q/K compression at equal compute for Q and K in all 7 layers at both ranks (this
  independently reproduces the earlier rank-192 analysis: layer 1 cosines 0.9962 / 0.9970).
- Cosines are after QK-norm on the 8,192-row input sample (rotary turns both alike; the long layers' key offset is
  ignored); worst head = the lowest head mean. The logit proxy is the RMS change of the normed pre-rotary q . k times the
  base softmax scale on random same-head token pairs, over the logits' SD.
- Heads: per-head errors are within about 2x of each other in every layer (highest: layer 3 head 1, Q 9.8% at r128); no
  single head dominates.
- **est. mnat is an extrapolation, not a measurement**: the earlier frozen-model merge test's per-layer loss per unit of
  Q or K energy left (one stream from the other at rank 64, a different operation), times these errors, added for Q and
  K. Layer 5 is the most sensitive per unit of error (36.6 / 56.3 mnat per unit for Q / K), layer 1 the least with its
  small errors (14.0 / 29.0).
- Quality order at r192: layer 1 (+0.24), then 0, 2, 8, 5 (+0.49 to +0.79), then the wide layers 3 and 10 (+1.75 to
  +1.86), which save the most arithmetic (43.8% of their Q/K projection). Rank 128 roughly doubles every error.

At #466's ~0.12 mnat per removed step and ~579 ms per step on the port, 1 mnat is worth ~4.8 s (an estimate): layer 1 at
r192 would have to save >= ~1.1 s per run of GPU time to pay for its estimated loss; the wide layers >= ~8-9 s each.

## Own choices (the user may change them)

- The shared code's quality is its best rank-r fit under the input's metric, not a trained result.
- The fp8 Z scale in the benchmark is the data's amax / 448; dZ shares the static gradient scale (1/448) with the V
  gradient so dX and dW1 stay one GEMM each. A training version needs a scale policy for Z and dZ.
- The ideal-fusion bound and the memory/compute/overhead thresholds (50% of the measured peak).
- The loss extrapolation and the s-per-mnat price above.

## Files and tests

`track_1_short/portable/shared_qk.py` (paths, references, emulated kernels, cost model), `shared_qk_kernels.py`
(Triton: split backward, quant_into), `tools/shared_qk_bench.py`, `tools/shared_qk_quality.py`,
`tools/shared_qk_summary.py`, `tools/run_shared_qk_466.sh`, `tests/check_shared_qk.py` (GPU), `tests/test_shared_qk.py`
(CPU, 16: references, every path against fp64 on emulated kernels, step lists, costs, shapes from the repo, the
schedule's microbatches, the quality math and committed results, the summary on a synthetic benchmark file). Suite
67/67.

```bash
bash tools/run_shared_qk_466.sh     # GPU checks, quick benchmark, full benchmark, summary (~40-60 min)
```

## Review fixes (2027-01-02, from a forwarded review of 6fc7038; all three confirmed in the code)

- Gradient dtype: the benchmark's sa_lambdas[0] was a [1] tensor, which promotes the bf16 weight gradients (and their
  accumulation reads) to fp32; the trainer's is 0-dim and keeps them bf16. Now 0-dim (a test checks the dtypes).
- Coverage: a torch.compile failure only printed a warning. Compilation is now fullgraph=True (check and benchmark),
  and the benchmark fails unless all cases (27 quick, 81 full) compiled and completed every round.
- Shared input quantization: layers 8 and 10 read the same input, quantized once (by layer 8). Layer 10's times for
  orig, fp8 and hybrid no longer include the x quantize (its measured step is subtracted), which had overstated the
  bf16 variants' saving there; the all-layer totals sum layer by layer.

## First GPU check (2027-01-02, ed868c7 debug run) and fixes

- Passed: split backward fp8 outputs byte-exact and bf16 outputs within one e4m3 code (<= 6.2e-6 of elements) on every
  shape; orig steps bit-exact vs PackedFP8QKVFunction; quant_into; accuracy of all 27 variant/shape cases within bounds
  (fp8 ~5.3%, hybrid and orig ~3.8%, bf16 ~0.3% on q, k, v, dX, weight gradients).
- Failed 1: the SSMax slope gradient of the split kernel was not bit-identical to #466's whenever the QK gradient is
  written in bf16 (the other parts of those cases all passed): the bf16-output variant compiles to another kernel and
  can sum in a different fp32 order. Now (portable/shared_qk.ssmax_grad_verdict, after a second review of 88356b1):
  bit-equality passes; otherwise two independent per-head bounds relative to sum|terms| (ssmax_grad_reference, fp64):
  within 2 (ceil(log2 T) + ceil(log2 d) + 2) 2^-24 of #466's kernel (summation order) and within
  (ceil(log2 T) + ceil(log2 d) + 16) 2^-24 of fp64 (accuracy). The bitwise flag is informational, not part of the
  verdict (88356b1 still counted it). The measured ratios are recorded. Every other check stays strict.
- Failed 2: fp8 and hybrid did not compile with fullgraph=True: writing through views of fp8 buffers (g1[:, hv:],
  g1_t[hv:]) made inductor emit fp8 copy kernels with an fp8 NaN constant this Triton cannot build (get_fp8e4nv). The
  Triton kernels now take whole buffers and explicit column / row offsets (split backward: V at offset 0 of G1;
  quant_into: dZ at column H d_v, and Z read from the packed [V|Z] output at column H d_v), so no fp8 view is passed.

## Phase 1 results (2027-01-02)

Run `shared-qk-466-20270102T055357Z-1994872` used commit `6aa4ecc`, one RTX 5090, PyTorch 2.10.0+cu128
and benchmark seed 0. The control reproduced the original #466 packed FP8 projection on all three shapes.
The launcher completed 27 quick cases over two rounds and 81 full cases over seven interleaved rounds each,
with full-graph compilation. Only the full benchmark contributes to the table.

### Projection forward and backward

Each entry estimates seconds for the seven attention layers over the 1,463-step schedule. For each shape, multiply
the median over rounds by 10,720, 576 and 8,704 microbatches at 16,384, 20,480 and 24,576 tokens respectively,
then sum across layers. Layer 10 reuses layer 8's quantized input. The summary subtracts one separately measured
input quantization there. Positive savings favor the shared variant. These totals exclude attention, optimizer
updates and the rest of the training step.

| Variant | CUDA graph (s) | Saved (s) | Compiled (s) | Saved (s) |
|---|---:|---:|---:|---:|
| orig (#466) | 58.43 | | 104.85 | |
| fp8 r128 | 54.14 | +4.29 | 128.42 | -23.57 |
| fp8 r192 | 57.61 | +0.82 | 128.81 | -23.96 |
| hybrid r128 | 57.97 | +0.46 | 108.23 | -3.38 |
| hybrid r192 | 65.52 | -7.09 | 108.64 | -3.79 |
| bf16 r128 | 58.75 | -0.32 | 62.85 | +42.00 |
| bf16 r192 | 67.17 | -8.74 | 70.96 | +33.89 |

**BF16 rank 128 won in compiled mode.** It reduced the isolated projection time by 40.1% and cost 0.32 s
extra in CUDA graph replay. The difference between compiled and replay totals fell from 46.41 s to 4.10 s.
Launch overhead plausibly matters. The FP8 path uses `selected_mm`, which plans some shapes through cuBLASLt
and sends others directly to `torch._scaled_mm`. BF16 uses ordinary matrix multiplies. Both precision and
factorization changed, so the 42.00 s saving cannot be attributed to sharing alone.

**FP8 rank 128 won in CUDA graph replay.** It saved 7.34% of projection time. The wide layers 3 and 10
contributed 1.64 s and 1.57 s. Each half-V layer saved 0.56 s, and the paired narrow layers were nearly flat.
The extra three matrix multiplies and two quantization passes absorbed much of the arithmetic saving.
Using packed V and Z on the paired layers improved compiled hybrid rank 128 to 98.39 s, but graph replay
took 58.51 s. No packed variant changed the winner in either mode.

### What the timings support

- Across 60 layer, rank, precision and layout comparisons, five saved time in both modes. At the estimated
  4.8 s per millinat, 14 cleared the estimated loss cost in compiled mode alone, all BF16. Zero cleared it
  in graph replay. The 60 comparisons reuse timings from three shapes.
- Layer 1 BF16 rank 128 saved 7.99 s compiled and 0.30 s in replay. Its estimated 0.633 millinat loss
  would require a 3.04 s saving. FP8 rank 128 across all layers saved enough in replay for 0.89 millinats
  versus 13.83 from adding the seven single-layer loss estimates. The latter extrapolates from a different
  frozen-model intervention. Training and interactions between layers could change it.
- The optimistic fusion model compares sums of isolated components, giving about 8.2 s for FP8 rank 128,
  6.0 s for hybrid rank 128, 4.9 s for FP8 rank 192 and 3.6 s for BF16 rank 128. These are modeled savings.
  Measured cache refresh took 0.027 to 0.046 s in total per schedule across the three shapes.
- If pursued, the smallest informative test is to time unmodified FP8, dense BF16 and shared BF16 rank 128
  in the same compiled training step on identical batches. Compare the two BF16 paths to isolate sharing
  before spending a training run. No further variant has been approved.

### Verification and limitations

All 18 split-backward cases passed. Ten SSMax gradients matched bitwise and eight passed the numerical bounds.
The largest non-exact difference was 0.056% of the summation-order bound. The summary's `byte-exact` label
overstates this. All 27 accuracy checks, two quantization checks, three baseline checks and seven compiled
comparisons passed. Q/K relative errors against each path's FP64 reference were 3.77 to 3.80% for the original
and hybrid, 5.30 to 5.35% for shared FP8 and 0.28 to 0.29% for shared BF16.

The median coefficient of variation across full cases was 0.10% in replay and 0.38% compiled. In all 81
compiled profiles, summed profiler durations exceeded separately timed elapsed time. Discard the resulting
negative idle percentages. The table uses CUDA event timings independently of those profiler sums.
