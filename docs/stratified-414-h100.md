# PR #403's stratified softmax on PR #414, 8xH100 (branch experiment/stratified-414-h100)

**Status (2026-12-01):** built, CPU-tested (25/25), not yet run on a GPU. Base: PR #414 `5df6c16` (29.8578 s, val
3.27869 +/- 0.00144, n=16). Setting: X11136 (13,184-wide sets), the one that passed five seeds on the RTX 5090 port
(pr-vocab-prune, now `1d2619e`; in-window -4.10 s SE 0.27, loss +0.03 mnat SE 0.25; docs/stratified-pr414.md there).
Node kit: `records/track_1_short/2026-12-01_StratifiedX11136On414/`.

## What runs
- Steps 845-969 (125; #414's P = 24576 steps, checked on the 1049-step schedule: 49,152 rows per rank, one MTP
  target): each rank's microbatch is 3 chunks of 16,384 rows for the loss only; each chunk normalizes over 13,184
  columns = 11,136 exact (every chunk target + `<copy>`, filled by this rank's running target counts, weight 1) +
  2,048 tail drawn uniformly without replacement from the rest (weight 39,168 / 2,048 = 19.125). Per-rank tail RNG
  `PCG64([20011, rank])`, per-rank counts over every sampled step (after each build), both reset after warmup.
- Kernel: #414's plain CPLM CE kernel + PR #403's column log weights (`perf/kernels/stratified_cplm.py`); the LUT
  kernels cannot carry a weight. 13,184 % 2,048 != 0: the kernel's last pass is partial and guarded per 8-column
  load (as at 50,304; CPU test covers the index math).
- Sampled lm_head dW (#371/#382) stays on: decided by the rank's 49,152 rows (>= MIN_ROWS), applied per chunk
  (3 sampled dW calls per step, the counter advances 3x); the chunks' densified dW are summed (as #403 on #92).
- Sets are built on #414's prep thread (`SampledSoftmax.prefetch` -> `_stage`), uploaded with #414's copy stream
  (column weights in the same pinned slot).

## Knobs (environment, read at import; the record runs with none)
- `STRATIFIED_SOFTMAX` = 1 (default on this branch) | 0 = #414's computation (same sets, buffers, kernels, census
  names; only the extra log line differs). On by default because the pool and a record PR run `train_gpt.py` with
  no environment (project convention for 8xH100 branches).
- `STRATIFIED_EXACT_IDS` = 11136 (default) -> P = 13184; needs the knob on; width checked (>= 6144 exact, 128-aligned,
  < 24576, not a record width).

## Proof lines (rank 0)
- `STRATIFIED_SOFTMAX on: steps 845-969 (125) run P=13184 (11136 exact incl. <copy> + 2048 weighted tail, w=19.12)
  per 16384-row chunk, 3 chunks per rank, rank 0 of 8; weighted CPLM CE kernel self-check passed ...`
- `STRATIFIED_SOFTMAX run served=375 chunk sets on rank 0; chunks with a grown exact part 0; host build X ms on the
  prep thread (Y ms per stratified step), main-thread wait for it Z ms` (Z = the build's critical-path cost).
- Start-up self-check on every rank (fails the run loudly): zero weights == #414's plain CPLM kernel at 13184 byte for
  byte; weighted tail losses and e5m2 gradient vs fp64 autograd.

## Differences from the 5090 port (pr-vocab-prune)
- Real ranks: one 49,152-row microbatch per rank, chunked inside the loss (`ChunkedSampledLoss`,
  `StratifiedCPLMCrossEntropy`), as #403 on #92; the port had 8 virtual ranks x 3 microbatches, one chunk each.
- The build runs on the prep thread, overlapped with the previous step (the port built inline per virtual rank).
- Same builder (full stable sort, no fast order), same `<copy>` handling, same weighted kernel patch.
- Step graphs: key uses `sampled_loss.width`; the address census lists every chunk slab and `col_logw`.

## Files
`track_1_short/stratified_softmax.py` (knob, builder), `sampled_softmax.py` (ChunkedSampledLoss, wiring, counters),
`perf/sampled_softmax_overlap.py` (weights slot), `perf/kernels/stratified_cplm.py` (kernel, check, loss),
`perf/kernels/cplm.py` (dispatch), `perf/cuda_graphs/step_graphs.py` (key, census), `train_gpt.py` (init, check,
lines), `config.py` (docstring), `tests/test_stratified_414.py`, the record folder kit.

## Tests (CPU, `C:/Users/Ahmed/anaconda3/python.exe -m unittest discover -s tests -p 'test_*.py'`)
25 tests: set composition (targets + `<copy>` exact, fill = most frequent, tail weight), unbiased normalizer, prefix
targets exact only, grown exact part, per-rank RNG and counts determinism, knob parsing (subprocess), widths,
845-969 mapping, knob-off identity (counts, buffers, census names, #414's sets), per-chunk upload/gather, the
weighted CPLM source == #414's + weights, kernel argument order, the partial-pass guard, the chunked loss vs fp64
autograd (loss, dx, dW, d p_copy, d a_sink; mutation-checked), the dW decision by rank rows, wiring in cplm.py /
step_graphs.py / train_gpt.py, pool_statistics regexes vs the printed lines and not the source.

## Open (needs the GPU)
- Compile and CUDA-graph capture of the chunked loss under #414's stack; #414's compile time per leg is unknown
  (its own print says ~7 min on first execution).
- Whether the prep-thread build (~3 ms per step on the port's CPU) stays hidden on the node: read the wait in the
  `run served=` line.
- Forecast (researcher, from the port): about -0.11 to -0.28 s, loss ~+0 to +0.3 mnat; 18 + 9 pool.

## Result on 8xH100 (Nebius, 2026-12-01) and decision

| run | train_time | val_loss |
|---|---|---|
| smoke (3248aac) | 29.629 s | 3.2785 |
| pool leg 1, this branch | 29.626 s | 3.2781 |
| pool leg 2, #414 (5df6c16), same node | 29.683 s | 3.2766 |
| smoke2 (e4c977d) | 29.644 s | 3.2800 |

- **Changed:** #403's stratified sets, 13,184 wide (11,136 exact + 2,048 tail), on #414's steps 845-969.
- **Result:** -57 ms against #414 on the same node, all of it inside the window: about 0.45 ms per
  stratified step (forecast 1.4-2.2). Blocks of 25 steps: before -3 ms, 850-949 -46 ms, 950-974 -9 ms,
  after -10 ms. Loss within one-run noise.
- **Likely reason:** on the GPU. The host build costs 3.35 ms of numpy per step and runs ahead of the
  device (36 ms of each "build" is the pinned slot waiting for the GPU), so building two steps ahead
  (e4c977d) changed nothing. Unmeasured suspects: #414's LUT CE kernel much faster than the plain
  weighted kernel on Hopper (equal on the RTX 5090), and the per-chunk overhead (3 row gathers, 3x the
  GEMMs and CE launches, the sampled dW per chunk).
- **Decision (user, 2026-12-01):** stop the #403-on-#414 line; no microbenchmark, no pool.
