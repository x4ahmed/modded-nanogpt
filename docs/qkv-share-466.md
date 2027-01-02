# Q/K/V sharing diagnostic on the #466 port (`analysis/qkv-share-466`)

**Status, 2027-01-02.** The 5090 run found learned Q/K overlap. All tested per-head reconstructions took
longer in the projection benchmark. The fastest shared KV code lost 85.21 mnat in the frozen model.
A shared Q/K code at layer 1 is worth timing separately. Its loss and speed are both unmeasured.
[Results and controls](#results-2027-01-02) follow the protocol.

User idea (2027-01-02): if two of an attention layer's streams (Q, K, V) are partly alike, compute one from the
other plus a small learned difference and drop a projection (main interest: K and V). No earlier diagnostic measured
Q/K/V similarity (attn-diag: attention patterns; geo-stats: weight norms, rotation, gradient agreement). Analysis
only: it trains nothing new and changes no training computation. Branch from `experiment/rtx-466` 82ef865 (the local
baseline), worktree `../modded-nanogpt-qkv-share-466`. The model: dim 512, 4 heads of 128; narrow layers 0/2/5 (Q/K
64, V 128, paired), half-V layers 1/8 (64/64), wide layers 3/10 (128/128).

Revised 2027-01-02 after a forwarded review: random-source control, equal-cost controls in the merge test, targets
from both other streams, shared codes, head-to-head tables, the shared-input layers 8/10, per-point raw data and an
input sample, sensitivity proxies, the timing tool on the real shapes, the full-rank check through the factorization.

## What it measures

All streams are linear in the same normed attention input x (q = Wq x, k = Wk x, v = Wv x, before QK-norm, rotary,
SSMax, the value embeddings and XSA). So every linear question has an exact answer from the layer's weights and the
input's second moment S = E[x x^T], which the validation forward collects (fp64, per attention layer), with a strided
sample of 8,192 input rows per layer.

Pairs source>target: k>v, v>k, q>k, k>q, q>v, v>q, and each target from both other streams (qk>v, qv>k, kv>q).
Per pair, the share of the target's energy tr(B S B^T) left unexplained (0 = the target is a function of the source):

| Map | Extra cost per token | Meaning |
|---|---|---|
| tie / scale / diag | 0 / ~0 / ~0 | target = source; one scale per head; one per channel (the "weighted version") |
| head | H d_s d_t | a map per head (cheap) |
| best | H d_s d_t | each target head from its best single source head (head-to-head table, best assignment) |
| ceil | as much as the projection | a full map over the layer's heads: ~0 whenever the source has full rank (K is 512 x 512 on the wide layers), so it only shows what a costly map could do |
| head + rank r | + r (dim + H d_t) | map per head plus a rank-r correction read from x ("store the difference"), fitted jointly |

**Controls.** Independent streams of one input explain a lot by chance (a review's test: two random 512-wide
projections, rank-64 correction 62% explained). So every pair has:
- **ctrl**: a random source with the real source's output covariance (A_h S A_h^T per head) but random input
  directions (2 draws, sequential fits). Learned redundancy is what the real source explains beyond it.
- **own**: the target's own low-rank factorization at the same multiply-adds as map + correction (at equal rank the
  merge looks better than it is: the review's random case had merge 37.9% vs own 37.5% at equal cost). A merge pays
  only if it beats own at equal cost.

**Shared codes.** Each stack (qk, kv, qv, qkv) as one rank-r factorization z = P x, against its break-even rank.
**Shared input.** Layers with identical inputs (every attention layer after layer 7 reads norm(cache[7]): 8 and 10;
found automatically from identical second moments) get the cross-layer pairs, a stream of one from the other's.
**Sensitivity proxies.** V targets: the error through the output projection (heads summed independently). Q/K
targets: the per-token, per-head cosine on the input sample (QK-norm removes the scale, rotary turns both alike; the
long layers' key offset is ignored).

**Merge test** (after the final validation and the recorded result): the merged layer's weights (folded into one
matrix: what it computes, without retraining) are written into the banks, the validation loss on 8 chunks (2.1M
tokens) is compared with the unchanged model on the same chunks, and the banks are restored. 140 variants plus up to 12
cross-layer ones: every pair at ranks 0/32/128 on all 7 layers, each with its cost-matched own variant; shared kv and
qkv codes at ranks 128/256; every single pair at ranks 0/64 one layer at a time; 8<->10 k, v, q at ranks 0/64; and the
full-rank check (through the same factorization: must change nothing). Checks pass within the eval's own run-to-run
difference (base run twice, floor 1e-6 nats). This measures the trained model's redundancy; a merged model trained
from scratch could land lower or higher.

Points: step 0 and the stage ends 406/863/1407/1443 (off the clock, on the 8 chunks, sequential fits), then the final
model twice: on the 8 chunks (same fits as the checkpoints) and held out (fitted on the other 8.4M validation tokens,
scored on the 8 chunks, joint fits; the merge test writes these fits). Each point saves its second moments, the Q/K/V/O
weights it read and the input sample (`.pt`, ~85 MB; ~550 MB per run) for offline work: nonlinear and token-dependent
fits, subspace stability, residual directions.

The timing tool (`tools/qkv_gemm_bench.py`) gives the prize: the port's own fp8 GEMMs (selected_mm; forward e4m3 with
fast accumulation, paired layers as two GEMMs; backward e4m3 gradients), at the real shapes (read from MODEL_KW, gpt.py
and the schedule: 401,342,464 tokens in 16,384 / 24,576 / 20,480-token microbatches), now and merged (the target's
columns dropped, the correction's r added, map and up-projection as bf16 extras), in s per run. GEMMs only; the
extras' kernels would have to be at least as fast.

## Own choices (not from a paper; the user may change them)

- Uncentered second moment (no biases). Streams before QK-norm and rotary: a merge would share the raw projection.
- Joint fit: alternating least squares (map on what the correction leaves, correction on what the map leaves; at most
  100 rounds, stop below 1e-7), warm-started rank by rank. Only on the final held-out point (minutes); elsewhere, and
  for the controls and the cross-layer pairs, the sequential fit (exact, an upper bound).
- Control: spectrum-matched random directions, 2 draws. Costs: forward multiply-adds per token.
- Merge-test ranks and variants as listed; cross-layer merges use the best head assignment + sequential correction.

## Knobs and outputs

`RTX_QKV_DIAG=1` (default 0 = #466 as is: the capture buffers stay None and the eval branch is unchanged);
`RTX_QKV_DIAG_STEPS` stages (default) | final | comma list; `RTX_QKV_DIAG_BATCHES` 8; `RTX_QKV_DIAG_SURGERY` full
(default) | quick (4 variants, for the smoke) | off. Needs `val_loss_every = 0` (the port's default).

Output folder: `qkv-diag-<name>.jsonl` (a record per point, one for the merge test), `qkv-diag-<name>-step<N>-<chunks|
heldout>.pt`, console lines `QKV_DIAG layout ok`, `QKV_DIAG run points=...`, `QKV_DIAG step N chunks|heldout: ...`,
`QKV_SURGERY <variant> dloss_mnat=...`, `QKV_SURGERY done ... restore_ok=True check_ok=True`, `QKV_DIAG done`.

```bash
bash tools/run_qkv_diag_466.sh        # smoke, GEMM timing, full seed-1400 run, tables (~50-60 min)
python tools/qkv_diag_summary.py logs/rtx466-qkvdiag-<stamp>/qkv-diag-qkvdiag_s1400.jsonl
```

## Tests

`tests/test_qkv_diag.py` (24, CPU): capture and sample vs fp64; bank views (Q/K/V/O) against `GPT._attn_weights` run
from gpt.py's own source at the real shapes, writes only in the rows the forward reads; each map exact on its own
family, S-metric fits equal to least squares on samples; the joint fit finds a planted rank the sequential fit misses,
never does worse with more rank, and runs the full-rank check through the factorization; the head-to-head table finds a
permuted source the map per head misses; the control keeps the source's covariance and explains a dependent target
poorly; equal-cost ranks and output weighting; token cosine scale-free; shared-input detection; costs and plans (140 +
12); the timing tool's shapes and microbatch counts from the repo; an end-to-end fake run (points, held-out split,
shared-input layers, every report field, merge test with all variant kinds, restore, saved files, summary tables);
trainer/attention wiring; knob parsing. Whole suite 75/75. GPU-only paths (the capture inside the compiled eval graph,
the mid-run eval compiles, the layout check on the real banks, fp64 linear algebra on CUDA, the fp8 timing) run first
in the smoke.

## Results 2027-01-02

One instrumented #466 training run on an RTX 5090 at commit `0b07f8e`, seed 1400.
Run folder `rtx466-qkvdiag-20270102T032336Z-1982291`. The command above ran the seed-999 smoke,
projection benchmark and full diagnostic. The smoke passed two updates. Full training completed 1,463
updates on 401,342,464 tokens. Full validation loss was **3.2980504** over 10,485,760 tokens.
The trainer clock read 847.745 s and excluded the mid-run diagnostic passes. Headroom was 5.73 GiB.

The interventions replaced weights in this final model without retraining. The fits used 8,388,608
validation tokens. The control was the unchanged model on the other 2,097,152 tokens, **3.30941388**.
One mnat is 0.001 validation loss. Standard errors describe the eight paired chunks, not variation across
training seeds. This probes redundancy only. A future training experiment would learn from training data
and use a fresh matched baseline.

### Did the overlap develop during training?

Mean cosine across the 28 matching Q/K heads rose from 0.002 to 0.451. At the end, mean absolute
cosines for Q/V and K/V were both 0.026 on the 16 width-compatible heads. Small cosine still allows
a change of coordinates. A full 512 × 512 invertible source can recover any linear target of the same
input. That result alone says little about affordable sharing.

The columns below use the same eight diagnostic chunks at every point. The last three columns report
the percentage of target energy left by the sequential per-head map plus rank-64 residual, weighted
by target energy across layers. These are comparable across time. The final joint fit below uses a
different fitting procedure.

| Step | Q/K cosine | Q → K % | K → Q % | K → V % |
| --- | --- | --- | --- | --- |
| 0 | 0.002 | 31.24 | 31.38 | 35.09 |
| 406 | 0.371 | 4.38 | 5.00 | 15.96 |
| 863 | 0.390 | 4.39 | 5.31 | 15.40 |
| 1407 | 0.448 | 3.43 | 4.55 | 16.42 |
| 1443 | 0.453 | 3.40 | 4.52 | 16.49 |
| 1463 | 0.451 | 3.40 | 4.49 | 16.32 |

On the last held-out point, a single scale per Q head leaves 77.3% of K energy unexplained,
a per-channel scale leaves 53.9%, and a per-head matrix leaves 11.1%. Reassigning heads helps
mainly in the paired layers. For K → Q in layer 0 it removes 3.27 additional percentage points on
the fit split. The all-layer loss tests keep the original head order.

### Where does sharing help?

Read the first two columns together. Both use the same sequential fit and fit tokens at rank 64.
The control randomizes the source directions in whitened input space while preserving each head's
output covariance. The next two columns compare joint reconstruction on held-out tokens with compressing
the target alone at a similar compute budget. The independent rank rounds up to the next integer.
The last column counts layers with lower joint error than independent error.

| Direction | Random % | Real % | Joint % | Independent % | Wins / 7 |
| --- | --- | --- | --- | --- | --- |
| K → V | 21.40 | 16.34 | 11.78 | 12.61 | 6 |
| V → K | 6.26 | 4.20 | 2.39 | 2.64 | 6 |
| Q → K | 6.34 | 3.40 | 2.15 | 2.98 | 7 |
| K → Q | 8.18 | 4.49 | 2.81 | 3.93 | 7 |
| Q → V | 21.40 | 17.19 | 12.28 | 12.61 | 4 |
| V → Q | 8.10 | 5.69 | 3.25 | 3.46 | 5 |
| QK → V | 18.70 | 11.18 | 6.79 | 7.75 | 7 |
| QV → K | 5.20 | 1.84 | 0.84 | 1.42 | 7 |
| KV → Q | 6.74 | 2.64 | 1.16 | 1.86 | 7 |

The real source beats the random control in 63/63 sequential comparisons at rank 64.
The joint fit beats the comparable-cost independent approximation in 56/63. Some of the apparent
overlap comes from the common input. In the 8,192-row sample per layer, the mean vector alone
accounts for about 42–66% of Q energy and 43–71% of K energy. Removing each stream's sample mean
reduces layer 1's mean head cosine from about 0.61 to 0.28. Layer 3 retains 0.56 after centering.
The leading singular direction alone is therefore a poor guide to which token differences matter.

A second offline control in the local nulls.txt analysis projects the actual inputs with random weights.
Using the same fit tokens and a per-head map, Q → K leaves 11.07% with learned Q, 19.37% with random
input weights and 83.96% with the whitened control. With a sequential rank-64 correction the errors
are 3.40%, 5.49% and 6.34%. For K → V they are 16.34%, 19.27% and 21.40%. The stronger input-space
control shows a smaller advantage for learned sources. Two random draws give a descriptive comparison.

### Frozen-model loss and projection timing

The original QKV projection matrix multiplies sum to 53.15 s when extrapolated across the schedule.
Each time delta below is merged minus original, summed over the three groups in `gemm_bench.txt`.
These are estimates from isolated operations, not wall-clock changes in a trained candidate.
Positive time and loss both mean worse. The displayed MAC saving covers only QKV input projections.

| Source → target | Rank | Δ mnat ± SE | Own Δ mnat | Merge − own ± SE | MACs saved % | Δ s |
| --- | --- | --- | --- | --- | --- | --- |
| K → V | 0 | +407.975 ± 4.004 | +438.518 | -30.543 ± 1.670 | 33.3 | +13.27 |
| K → V | 32 | +140.150 ± 1.874 | +160.924 | -20.773 ± 0.610 | 27.9 | +11.69 |
| K → V | 128 | +14.007 ± 0.317 | +18.660 | -4.652 ± 0.155 | 11.7 | +16.48 |
| V → K | 0 | +151.619 ± 2.455 | +101.658 | +49.961 ± 0.941 | 23.3 | +18.27 |
| V → K | 32 | +23.338 ± 0.619 | +22.655 | +0.683 ± 0.213 | 18.5 | +18.60 |
| V → K | 128 | +1.250 ± 0.061 | +2.015 | -0.765 ± 0.079 | 4.2 | +21.86 |
| Q → K | 0 | +79.207 ± 1.771 | +124.018 | -44.811 ± 1.902 | 24.6 | +17.69 |
| Q → K | 32 | +14.179 ± 0.307 | +25.561 | -11.381 ± 0.386 | 19.8 | +17.82 |
| Q → K | 128 | +1.563 ± 0.020 | +2.267 | -0.704 ± 0.030 | 5.4 | +20.76 |
| K → Q | 0 | +68.635 ± 1.421 | +179.564 | -110.929 ± 3.489 | 24.6 | +17.23 |
| K → Q | 32 | +11.329 ± 0.277 | +32.361 | -21.032 ± 0.825 | 19.8 | +17.52 |
| K → Q | 128 | +1.063 ± 0.033 | +1.642 | -0.580 ± 0.080 | 5.4 | +20.70 |
| Q → V | 0 | +506.847 ± 4.473 | +438.518 | +68.329 ± 1.569 | 33.3 | +13.33 |
| Q → V | 32 | +161.814 ± 2.113 | +160.924 | +0.890 ± 0.464 | 27.9 | +13.02 |
| Q → V | 128 | +14.949 ± 0.341 | +18.660 | -3.710 ± 0.122 | 11.7 | +16.69 |
| V → Q | 0 | +189.760 ± 3.013 | +141.973 | +47.787 ± 0.903 | 23.3 | +17.99 |
| V → Q | 32 | +32.499 ± 0.835 | +29.904 | +2.595 ± 0.302 | 18.5 | +18.37 |
| V → Q | 128 | +0.995 ± 0.045 | +1.444 | -0.449 ± 0.044 | 4.2 | +21.81 |
| QK → V | 0 | +203.751 ± 2.507 | +166.995 | +36.757 ± 0.867 | 26.7 | +20.76 |
| QK → V | 32 | +68.301 ± 0.952 | +73.085 | -4.785 ± 0.365 | 21.2 | +21.37 |
| QK → V | 128 | +5.791 ± 0.158 | +10.095 | -4.304 ± 0.162 | 5.0 | +24.36 |
| QV → K | 0 | +23.616 ± 0.515 | +15.990 | +7.626 ± 0.397 | 17.9 | +25.33 |
| QV → K | 32 | +4.949 ± 0.117 | +6.237 | -1.288 ± 0.072 | 13.1 | +27.47 |
| QV → K | 128 | +0.240 ± 0.029 | +1.014 | -0.774 ± 0.052 | -1.2 | +30.09 |
| KV → Q | 0 | +25.371 ± 0.616 | +14.308 | +11.062 ± 0.438 | 17.9 | +25.45 |
| KV → Q | 32 | +4.736 ± 0.143 | +5.209 | -0.473 ± 0.118 | 13.1 | +27.61 |
| KV → Q | 128 | +0.178 ± 0.021 | +0.705 | -0.527 ± 0.032 | -1.2 | +30.18 |

Sharing beats the independent control on 18/27 loss comparisons, rising from 3/9 at rank 0 to
6/9 at rank 32 and 9/9 at rank 128. These 27 comparisons reuse 24 distinct controls, matched to
within 0.066 percentage points of total QKV MACs. The lowest cost in loss, KV → Q at rank 128,
still increases both arithmetic and time. K → Q at rank 128 reduces MACs by 5.4% but adds 20.70 s.
Across all 108 direction × rank × layer-group benchmark entries, none saves time. A smaller packed
FP8 projection has to pay for additional operations and memory traffic.

#### Shared codes across all seven layers

| Code | Rank | Δ mnat ± SE | MACs saved % | Δ s 0/2/5 | Δ s 1/8 | Δ s 3/10 | Total Δ s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KV | 128 | +85.209 ± 0.980 | 40.8 | -6.09 | -3.15 | -2.15 | -11.39 |
| KV | 256 | +11.580 ± 0.283 | 11.7 | +4.06 | +4.23 | +5.78 | +14.07 |
| QKV | 128 | +123.086 ± 1.432 | 63.3 | -4.52 | -1.54 | +0.49 | -5.57 |
| QKV | 256 | +19.285 ± 0.345 | 26.7 | -0.05 | +0.30 | +3.52 | +3.77 |

Only the two rank-128 shared codes save projection time overall among the loss-tested variants.
KV saves an estimated 11.39 s, about 1.34% of the instrumented clock. Its loss increase was
81.24–89.02 mnat across chunks. Shared QKV at rank 384 was timed only and added 16.94 s.
QK-only and QV-only stacks received spectral analysis but no dedicated timings or loss tests.

#### One layer at a time

Cells show Δ mnat for the per-head map alone / with a rank-64 correction on the same eight chunks.
These 84 replacements have no independent loss twins. Layer effects need not add.

| Layer | K → V | V → K | Q → K | K → Q | Q → V | V → Q |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 18.986 / 2.666 | 5.793 / 0.284 | 10.034 / 0.506 | 14.012 / 0.668 | 26.347 / 2.937 | 8.616 / 0.455 |
| 1 | 23.052 / 1.932 | 9.237 / 0.358 | 4.739 / 0.335 | 3.901 / 0.255 | 23.482 / 2.334 | 10.072 / 0.339 |
| 2 | 51.658 / 7.628 | 6.087 / 0.453 | 9.690 / 0.788 | 8.372 / 0.548 | 67.580 / 8.269 | 6.633 / 0.324 |
| 3 | 35.963 / 4.547 | 39.690 / 1.270 | 6.003 / 1.018 | 5.492 / 0.764 | 39.927 / 5.162 | 63.595 / 1.651 |
| 5 | 89.543 / 21.702 | 10.000 / 0.545 | 8.808 / 0.986 | 9.349 / 0.863 | 107.039 / 24.491 | 11.382 / 0.570 |
| 8 | 27.009 / 4.820 | 22.952 / 0.800 | 15.787 / 0.804 | 10.235 / 0.702 | 31.156 / 5.278 | 20.732 / 0.769 |
| 10 | 3.916 / 0.867 | 30.053 / 2.624 | 13.885 / 1.225 | 9.854 / 0.550 | 5.250 / 0.946 | 37.934 / 2.519 |

K → Q in layer 1 has the smallest single-layer cost, +0.255 ± 0.030 mnat at rank 64.
For K → V, layer 5 costs +21.702 mnat at the same rank versus +0.867 in layer 10.
Looking through the output projection leaves 19.16% of layer 5's projected V energy unexplained.
Layer 10 also receives auxiliary values from MUDD and token embeddings. This may help explain its
lower sensitivity, but the diagnostic did not isolate those contributions.

### Follow-up from the saved tensors

**A common Q/K basis is the best remaining lead.** Fit a shared projection Z = P x and two
separate readouts Q = A Z and K = B Z, leaving V unchanged. This avoids computing one full stream
before reconstructing the other. The benchmark did not directly test this architecture.

For each layer, take the leading output eigenspace of the stacked Q/K weights under the fit input
second moment and score the reconstruction on the held-out moment. The independent alternative
splits its available ranks between Q and K by taking the largest eigenvalues across both individual
fit spectra. This maximizes the retained aggregate energy at its budget. Rank 192 gives exactly
equal forward MACs for both alternatives in every layer. The cosines use the final sample of
8,192 rows per layer, averaged over tokens and heads before positional changes.

| Layer | Joint error % | Independent ranks Q/K | Independent error % | Q cosine | K cosine | QK MACs saved % |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.182 | 133/123 | 1.556 | 0.9924 | 0.9942 | 25.0 |
| 1 | 0.565 | 130/126 | 0.893 | 0.9962 | 0.9970 | 25.0 |
| 2 | 0.912 | 127/129 | 1.128 | 0.9941 | 0.9951 | 25.0 |
| 3 | 2.936 | 145/143 | 4.241 | 0.9819 | 0.9860 | 43.8 |
| 5 | 0.863 | 128/128 | 1.001 | 0.9944 | 0.9958 | 25.0 |
| 8 | 1.567 | 128/128 | 1.706 | 0.9920 | 0.9911 | 25.0 |
| 10 | 2.782 | 141/147 | 3.487 | 0.9854 | 0.9845 | 43.8 |

At layer 1 the original Q and K cost 262,144 MACs per token. A shared rank-192 code costs
196,608, saving 65,536 or **1.67% of total model QKV projection arithmetic**. Rank 128 saves
twice as many MACs there at 1.522% held-out error. In layers 1 and 8 all three widths match,
so a rank-128 QK code could use the same matrix dimensions as the timed KV code. That benchmark
saved about 1.58 s per layer before integration. Actual QK layout and backward costs need checking.

First time layer 1 at ranks 128 and 192 including layout, QK normalization, rotary and backward.
If a candidate saves time, check its loss with V untouched, then train against a fresh matched #466
control. Direct tying and the per-head correction tested here are different operations.

Price check (an estimate from the measured layer-1 points, not a measurement): one stream left 1.2–1.8%
unexplained in layer 1 cost +0.26 to +0.36 mnat (K → Q rank 64: 1.81%, +0.255; Q → K: 1.15%, +0.335;
V → K: 1.29%, +0.358). A rank-128 Q/K code leaves 1.52% across both streams, so roughly +0.3 to +0.7 mnat.
At #466's ~0.12 mnat per step and 579 ms per step on the port, 1 mnat is ~4.8 s, so the 1.58 s GEMM saving
buys ~0.33 mnat before any integration cost. This is at or below break-even. Measuring it needs a rerun,
because no full model snapshot was saved: add "qk" to `SURGERY_STACKS` in `portable/qkv_diag.py` and to
`STACKS` in `tools/qkv_gemm_bench.py`.

### Missing cross-layer validation

The automatic detector required a maximum relative second-moment difference of at most 1e-9.
The actual value on final fit tokens was 5.29e-6. The model explicitly reuses the normalized
input for layers 8 and 10, and all 8,192 sampled rows matched bit for bit at all six checkpoints.
The small discrepancy in accumulated statistics is consistent with numerical differences, with
no identified root cause. The launcher accepted 140 variants and skipped the 12 cross-layer loss tests.
Fixed after the run: the detector now accepts differences up to 1e-4 of the largest entry (different inputs
differ at order one). `tools/qkv_diag_nulls.py <run folder>` reproduces this section's inputs and the
input-space null above (`nulls.txt`) from the saved files.

The table recovers the planned errors offline using the source layer's moments, the best one-to-one
head permutation on the fit split, then a sequential residual fit. Each independent column gives the
target's own approximately cost-matched low-rank error. All entries are held-out percentages.

| From → to | Stream | Map only | Own at map cost | Map + 64 | Own at map + 64 cost |
| --- | --- | --- | --- | --- | --- |
| 8 → 10 | Q | 23.128 | 17.975 | 9.517 | 6.650 |
| 8 → 10 | K | 27.081 | 21.404 | 11.104 | 7.243 |
| 8 → 10 | V | 56.590 | 33.653 | 19.187 | 14.772 |
| 10 → 8 | Q | 12.683 | 9.184 | 3.937 | 2.591 |
| 10 → 8 | K | 11.651 | 8.469 | 3.716 | 2.522 |
| 10 → 8 | V | 39.557 | 27.974 | 13.319 | 9.468 |

All 12 have higher reconstruction error than their controls. The other 12 cross-stream directions
also trail their independent alternatives at both ranks. A full model snapshot would be needed to
recover validation loss. The saved files contain only the attention weights, input moments and samples.
A repeat of training solely for these missing checks has low priority.

### Verification

- All extracted files match the supplied tar archive by SHA-256. Regeneration of the summary reproduced
  the downloaded text. Smoke passed and all six checkpoints plus the final held-out fit are present.
- The 441 map-per-head errors recomputed from saved tensors differ from the logged values by less than
  4e-16. An independent SVD of the weights multiplied by the input Cholesky factor reproduced all 49
  final 1% ranks for individual streams and stacks.
- All 140 chunk means and standard errors agree with the JSONL records. The repeated baseline, full-rank
  check and restoration matched bitwise. No nontrivial variant lowered average loss. Individual chunk
  results are not independent training runs.
- The GEMM benchmark logged one failed cuBLASLt equality check for the 512 × 512 weight gradient with
  16,384 tokens. The selected kernel wrapper falls back to PyTorch for that key. The 16 logged checks
  in the full training console passed. This limits timing interpretation, with no evidence of incorrect
  model weights. All 123 benchmark entries are accounted for.
