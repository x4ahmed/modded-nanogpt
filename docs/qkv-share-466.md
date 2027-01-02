# Q/K/V sharing diagnostic on the #466 port (`analysis/qkv-share-466`)

User idea (2027-01-02): if two of an attention layer's streams (Q, K, V) are partly alike, compute one from the
other plus a small learned difference and drop a projection. Interest: K and V with a learned difference. No
earlier diagnostic measured Q/K/V similarity (attn-diag: attention patterns; geo-stats: weight norms, rotation,
gradient agreement). This branch measures it. Analysis only: it trains nothing new and changes no training
computation. Branch from `experiment/rtx-466` 82ef865 (the local baseline), worktree `../modded-nanogpt-qkv-share-466`.

## What it measures

All three streams are linear in the same normed attention input x (q = Wq x, k = Wk x, v = Wv x, before QK-norm,
rotary, SSMax, the value embeddings and XSA). So every linear question has an exact answer from the layer's weights
and its input's second moment S = E[x x^T], which the validation forward collects (fp64, per attention layer).

For each layer and ordered pair source>target (k>v, v>k, q>k, k>q, q>v, v>q), the share of the target's energy
tr(B S B^T) that stays unexplained (0 = the target is a function of the source, 1 = nothing in common):

| Map | Cost | Meaning |
|---|---|---|
| tie | 0 | target = source (equal widths only) |
| scale | ~0 | one scale per head (equal widths) |
| diag | ~0 | one scale per channel: the "weighted version" (equal widths) |
| head | H d_s d_t | a map per head: cheap |
| ceil | as much as the projection | a full map over the layer's heads: the ceiling for "the same information in other coordinates" |
| head + rank r | + r (dim + H d_t) | map per head plus a rank-r correction read from x ("store the difference"), fitted jointly |
| own rank r | r (dim + H d_t) | the target alone as a rank-r factorization: the competitor |

A merge pays only if source + correction needs fewer multiply-adds than both the target's own projection and its own
low-rank factorization (the summary's "Cheapest way" table compares them at 1% and 0.1% tolerance).

Energy is a proxy. The **merge test** measures loss: after the final validation and the recorded result, it writes
the merged layer's weights into the banks (map per head + rank-r correction folded into one matrix: exactly what the
merged layer computes, without retraining), runs the validation forward on 8 chunks (2.1M tokens) against the
unchanged model on the same chunks, and restores the banks. Retraining could only lower these costs: a small cost is
strong evidence for a merge; a large one is weak evidence against it. Checks: a full-rank fit must change nothing
(`check_ok`) and the restored model must reproduce the base losses (`restore_ok`), both within the eval's own
run-to-run difference (measured by running the base twice, floor 1e-6 nats; bitwise results are logged too).

Points: step 0 and each stage end (off the clock, on the 8 chunks), then the final model twice: on the 8 chunks (same
fit as the checkpoints) and held out (fitted on the other 8.4M validation tokens, scored on the 8 chunks; the merge
test uses these fits). The GEMM timing (`tools/qkv_gemm_bench.py`) gives the prize: the packed fp8 projection's three
GEMMs per layer group now and merged, in ms per microbatch and s per run.

## Own choices (not from a paper; the user may change them)

- Uncentered second moment (the projections have no bias). Streams measured before QK-norm and rotary: a merge would
  share the raw projection. Energy ignores that QK-norm removes each head's per-token scale; the merge test does not.
- Joint fit of map and correction: alternating least squares (map on what the correction leaves, correction on what
  the map leaves; at most 100 rounds, stop below 1e-7), warm-started rank by rank. Only on the final held-out point
  (it takes minutes); the checkpoints use the sequential fit (map first, then the best correction of what it leaves:
  exact, an upper bound).
- Merge-test variants (109): every pair at ranks 0/32/128 on all 7 layers at once; each stream's own rank 32/128 on
  all layers; every pair at ranks 0/64 on one layer at a time; plus the exact check.
- Costs: forward multiply-adds per token (the backward scales alike). The GEMM timing is GEMMs only (the real kernel
  fuses QK-norm and rotary into the epilogue; a merge keeps that) on the 5090; the H100 differs.

## Knobs and outputs

`RTX_QKV_DIAG=1` (default 0 = #466 as is: the capture buffers stay None and the eval branch is unchanged);
`RTX_QKV_DIAG_STEPS` stages (default) | final | comma list; `RTX_QKV_DIAG_BATCHES` 8; `RTX_QKV_DIAG_SURGERY` full
(default) | quick (4 variants, for the smoke) | off. Needs `val_loss_every = 0` (the port's default).

Output folder: `qkv-diag-<name>.jsonl` (one record per point, one for the merge test), `qkv-diag-<name>.pt` (both
second moments per layer and the final banks: offline re-analysis needs no rerun), console lines `QKV_DIAG layout
ok`, `QKV_DIAG run points=...`, `QKV_DIAG step N chunks|heldout: ...`, `QKV_SURGERY <variant> dloss_mnat=...`,
`QKV_SURGERY done ... restore_ok=True check_ok=True`, `QKV_DIAG done`.

```bash
bash tools/run_qkv_diag_466.sh        # smoke, GEMM timing, full seed-1400 run, tables (~40-50 min)
python tools/qkv_diag_summary.py logs/rtx466-qkvdiag-<stamp>/qkv-diag-qkvdiag_s1400.jsonl
```

## Tests

`tests/test_qkv_diag.py` (17, CPU): capture vs fp64; the bank views against `GPT._attn_weights` run from gpt.py's
own source (and writes land only in the rows the forward reads); each map exact on its own family and the S-metric fit
equal to least squares on samples; the joint fit finds a planted rank that the sequential fit misses and never does
worse with more rank; full-rank merges return the weights bit for bit; costs; plans; an end-to-end fake run (points,
held-out split, token-count checks, merge test restores exactly and writes the reported fits, summary tables);
trainer/attention wiring; knob parsing. Whole suite 68/68. GPU-only paths (the capture inside the compiled eval
graph, the mid-run eval compiles, the layout check on the real banks, the fp8 GEMM timing) run first in the smoke.

## Status

Built 2027-01-02; not yet run on a GPU.
