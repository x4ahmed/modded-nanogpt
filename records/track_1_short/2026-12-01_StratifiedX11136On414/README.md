# PR #403's stratified sampled softmax on PR #414 (13,184-wide sets): 8xH100 test kit

Not a record write-up yet: the node kit for the decisive same-node test of this branch
(`experiment/stratified-414-h100`) against PR #414 (`5df6c16`, 29.8578 s, val 3.27869 +/- 0.00144, n=16).

## The change
On #414's widest sampled steps (P = 24,576, steps 845-969 of 1049), each GPU's 49,152-row microbatch is split
into 3 chunks of 16,384 rows for the loss only. Each chunk normalizes over its own 13,184-column set:

| Part | Ids | Weight |
| --- | --- | --- |
| Exact | 11,136: every target in the chunk and the CPLM `<copy>` gate, filled up with the ids this GPU has seen most often as targets so far | 1 |
| Tail | 2,048 drawn uniformly without replacement from all remaining ids | 39,168 / 2,048 = 19.125 |

The loss uses #414's plain CPLM CE kernel with one log weight per column (its LUT kernels cannot carry one);
#414's sampled lm_head dW stays on (decided by the rank's 49,152 rows). Sets are built on #414's prep thread.
`STRATIFIED_SOFTMAX=0` restores #414's computation; `STRATIFIED_EXACT_IDS` (default 11136) sets the exact part.
Details: `docs/stratified-414-h100.md`.

## Files
- `node.sh smoke | pool <candidate> <baseline>`: stack check (torch 2.10.0+cu128, Triton 3.6.0 with Gluon,
  tiktoken, 8x H100, driver >= 580), data, offline FA3 cache, then `gpu_check.py` + one run, or the pool.
- `run_pool.sh`: interleaved legs, this branch vs #414 at `5df6c16` from `../modded-nanogpt-record-414`;
  logs land in `this_pr/` and `baseline/`.
- `pool_statistics.py`: every log counts; checks the proof lines (`STRATIFIED_SOFTMAX on: steps 845-969 (125)`,
  `STRATIFIED_SOFTMAX run served=375`), rule 2 (one-sided p < 0.01 under 3.28) and rule 4 (Welch).
- `gpu_check.py`: the weighted kernel against #414's plain CPLM kernel (zero weights, byte for byte) and an fp64
  reference (weighted tail), on every GPU.
