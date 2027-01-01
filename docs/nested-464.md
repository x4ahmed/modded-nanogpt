# Nested stage-2 sampling (#464 port)

Branch `experiment/nested-464` from `experiment/multirate-461` c374595 (the #464 port; local baseline 3.298781 ±
0.000937, 835.2 s, seeds 1400-1404). Knob `RTX_NESTED=1` (default 0 = the #464 port). A speed idea: fewer lm_head
columns on stage 2a/b. Code: `track_1_short/portable/nested.py` (the subsample), `portable/sampled.py` (host build and
upload), `perf/kernels/cplm.py` (one stratified LUT kernel per width; direct dW densify for the nested width),
`portable/config.py` (knob), `train_gpt_rtx.py` (start-up check, proof lines). Built 2027-01-01 without an idea-review
doc; reviewed and committed the same day. Status: **built, CPU-tested, not yet run on a GPU.**

## What changes

On steps 883-1253 (371 steps, stage 2a/b) the record gives each rank one 14,336-wide candidate set for its 49,152
rows: every target, `<copy>`, and stride-sweep negatives (`CandidateBuilder`). The port runs a rank's rows as two
24,576-row microbatches that share that set. With the knob, the host still builds the record's 14,336 set (the
parent), then each microbatch gets its own 8,192-wide subset of it:

- **exact part**: the microbatch's own targets and `<copy>`, filled up to 6,144 with the parent's most frequent ids
  (the rank's target counts before this step), rounded up to a multiple of 8 (the fp8 kernel loads 8 columns at a
  time). Weight 1.
- **tail**: 8,192 − exact ids drawn uniformly, without replacement, from the rest of the parent, weight
  (14,336 − exact) / (8,192 − exact) = 4 at exact 6,144.

The weighted sum of exponentials is an unbiased estimate of the parent's normalizer, so the loss approximates the
record's own 14,336-wide loss (not the full softmax). Its log is biased low (Jensen), and the gradient is biased too;
both shrink with the tail's share of the mass. The kernel is the late stage's stratified LUT kernel (exact-first
sets), compiled for width 8,192. Steps outside 883-1253 keep the control's sets: the parent build is the record's,
so the stride-sweep offsets and the rank target counts match the control after every step, and the late stratified
stage (1254-1474) gets the same sets.

Cost: on 5,936 microbatches per run (371 steps × 8 ranks × 2), the logit GEMM, the CE kernel, the dX GEMM and the
sampled dW (1 row in 4) run over 8,192 instead of 14,336 columns. Host side, each rank's build gets slower: 0.89 vs
0.40 ms (laptop CPU, synthetic Zipf targets), so about +1.5 s per run on the clock. Start-up (untimed): one more
NVRTC compile and two numerical checks of the 8,192-wide kernel.

## Choices made by the builder (not from a paper; confirm)

- Width 8,192 (vocab-prune's best width), exact floor 6,144 and minimum tail 256 (the stratified builder's constants).
- Frequency fill of the exact part (as the stratified builder does), and the tail drawn from the parent, not the
  full vocabulary.
- Tail RNG seeded by (464, step, rank): the same draws for every training seed, like the record's stratified tail RNG.
- Only steps 883-1253 (the 14,336 block). Next-token loss only: the start-up check refuses MTP or a prefix weight
  there (the #464 schedule has neither).

## Prior result in this project

vocab-prune (#414 port, docs/vocab-prune.md on experiment/vocab-prune), same cut with the tail drawn from the full
vocabulary (6,144 exact by frequency + 2,048 weighted uniform tail):

| Block | Width | Seeds | Loss | Time |
| --- | --- | --- | --- | --- |
| steps 681-964 | 14,336 → 8,192 | 999 | +1.6 mnat | −13.7 s (−1.64%) |
| steps 965-1106 | 24,576 → 8,192 | 999-1003 | +1.00 ± 0.51 mnat SD | −2.12 ± 0.16% |

Cutting steps instead cost +4.3 mnat for −1.85% there (2 seeds), so pruning beat a step cut. On #464 the block is
371 steps (vs 284). **By the rule below, the 681-964 analog would be neither GO nor KILL**: nested has to cost at least
0.6 mnat less than it to pass.

## Checks

- CPU (`tests/test_nested_464.py`): the schedule (only 883-1253 change, 14,336 → 8,192, 5,936 chunks), sweep and
  histogram parity with the control, every target in its set and mapped, `<copy>` exact, no duplicates, the weight
  identity, the unbiased normalizer (4 disjoint draws), overflow and missing-`<copy>` errors, LUT dispatch by the live
  width, the direct backward only for the nested width, the run-end check order, and the pair runner.
- GPU smoke (`tools/smoke_nested_464.sh`): `tests/check_rtx5090.py` with the knob off (no NESTED line), then
  `--nested`: host replay of steps 0-1253 on all 8 ranks on the real data (all 5,936 sets checked), the 8,192 kernel
  check at 6,144 and 6,152 exact columns, the device mapping on warmup steps 883 and 1253, 2 updates, validation.
- Every pool run needs its proof lines: `NESTED run parent=14336 width=8192 steps=883-1253 lut=pass`,
  `NESTED warmup chunks=...`, `NESTED complete chunks=5936 grown=...`; the control must have none. A run that
  misses a chunk prints `final_val_loss` and then fails without a `SCREEN_RESULT`.

## Pre-registration (DRAFT: the user confirms before the pool)

- One pool: 5 pairs, seeds 1400-1404, one allocation, one command (`tools/run_nested_464.py`). Each pair has a fresh
  control (pr464): the vocab-prune analog saved 1.64%, less than the 1.8% drift seen between sessions (MoD,
  2027-01-01). Even seeds run the control first, odd seeds the candidate first.
- Per pair: loss delta (candidate − control, mnat) and time change (%). Decide on the mean over the 5 pairs.
- **GO** (next: estimate the 8xH100 cost): mean loss ≤ +1.0 mnat **and** mean time ≤ −1.0% (the ideas-464 speed rule).
- **KILL**: mean loss > +2.0 mnat, **or** mean time > −0.5%.
- In between: no go. Report, and the user decides.
- Stopping early on a bad trend is fine. Stopping early on a good trend does not count as a GO.

## Commands (RTX 5090)

Setup once (login node):

```bash
cd ~/speed-run/modded-nanogpt && git fetch -q origin && git worktree add ../modded-nanogpt-nested-464 experiment/nested-464 && mkdir -p ../modded-nanogpt-nested-464/logs
```

In a GPU shell inside tmux (`tmux new -s nested464`, then `srun --gres=gpu:rtx5090:1 --time=05:00:00 --pty bash`):

```bash
. ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt-nested-464 && export DATA_PATH=$HOME/speed-run/modded-nanogpt
bash tools/smoke_nested_464.sh 2>&1 | tee logs/smoke-nested464.console.txt
```

Only if it ends with `SMOKE_SUMMARY all=pass` (10 runs; at ~15 min per run, as in the ideas-464 pool, about
2.5 h):

```bash
python -u tools/run_nested_464.py --seeds 1400 1401 1402 1403 1404 2>&1 | tee logs/pool-nested464.console.txt
grep -h "^PAIR_COMPLETE" logs/pool-nested464.console.txt
```

Each finished pair also writes `logs/pairs/nested464-<UTC>-<pid>/seed-<seed>.json`. Ctrl-C stops the pool; finished
pairs stay.
