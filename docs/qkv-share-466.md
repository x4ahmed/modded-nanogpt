# Q/K/V sharing diagnostic on the #466 port (`analysis/qkv-share-466`)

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
tokens) is compared with the unchanged model on the same chunks, and the banks are restored. 140 variants plus 12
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

## Status

Built 2027-01-02, revised the same day; not yet run on a GPU.
