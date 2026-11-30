# PR #403 (stratified sampled softmax) on the PR #414 port (branch pr-vocab-prune)

Base: `pr-baseline` (PR #414 on one RTX 5090, docs/pr414-port.md). Knob: `RTX_STRATIFIED_SOFTMAX` = 0 (default,
#414's own candidate sets, same computation as pr-baseline) | 1 (this idea). Code: `track_1_short/portable/
stratified_softmax.py` (host builder, PR #403's plus `<copy>`), `portable/stratified_ce.py` (weighted CPLM CE),
wiring in `portable/sampled.py`, `perf/kernels/cplm.py` (one dispatch), `train_gpt_rtx.py`.

## Mapping (#92 -> #414)
| | #403 on #92 | here, on #414 |
|---|---|---|
| widest sampled stage (record P = 24576) | steps 965-1106 (142) | steps 845-969 (125), stage 2's last third |
| rows per rank on those steps | 49152 = 3 chunks of 16384 | same; the port's 24 microbatches = 8 virtual ranks x 3 |
| set per chunk | 8192 = 6144 exact + 2048 tail x (rest/2048) | same; `<copy>` forced into the exact part |
| exact fill | most frequent targets seen by this rank | same, per virtual rank (own counts, own tail RNG seeded by rank) |
| CE kernel | #92 CE + column log weights | #414 plain CPLM CE + the same column log weights |

Each virtual rank builds its 3 chunks in one call from its 3 microbatches' targets (lazily, at its first microbatch)
and counts them after the build; every sampled step is counted, as in #403. A microbatch is one chunk, so the loss
needs no chunking. Start-up GPU check: weights 0 == #414's plain CPLM kernel byte for byte; a weighted tail matches an
fp64 reference.

## Overlap with #414 and how it is resolved
- Sampled lm_head dW (#371/#382, kept by #414 on these steps: 49152 rows per rank >= 32768). Both cut lm_head work on
  the same steps: #403 cuts the columns of every lm_head GEMM and the CE kernel 3x, the sampled dW cuts the rows of the
  dW GEMM 4x. They compose (column sampling of the normalizer, row sampling of the dW's positive part; both unbiased;
  the target, `<copy>` and negative parts stay exact). Kept both: the dW decision is the step's (record rows per rank),
  not #403's 16384-row chunk's, which would have switched #414's sampled dW off on these steps. The overlap means
  #403's saving on the dW GEMM is smaller than on #92.
- CPLM `<copy>` gate: must be a column of every set (its logit is the mixture's alpha). Forced into the exact part at
  weight 1, so the mixture's closed forms read only exact columns.
- LUT CE kernels (#397): their 256-entry tables are per e4m3 byte and cannot carry a per-column weight, so these steps
  run #414's plain CPLM kernel (8192 wide) with the weights; #414's other steps keep the LUT kernels.

## Run
`run_pair.py --candidate-env RTX_STRATIFIED_SOFTMAX=1` pairs pr-baseline (48b9c66) with this branch, 1049 updates.
Proof lines: `STRATIFIED_SOFTMAX on: steps 845-969 (125) ...`, `STRATIFIED_SOFTMAX warmup served=8 ...`,
`STRATIFIED_SOFTMAX run served=3000 ...` (125 steps x 24 microbatches).
