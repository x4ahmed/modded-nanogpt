# Nested stage-2 sampling (#464 port)

Branch `experiment/nested-464` from `experiment/multirate-461` c374595 (the #464 port; local baseline 3.298781 ±
0.000937, 835.2 s, seeds 1400-1404). Knobs `RTX_NESTED=1` (default 0 = the #464 port) and `RTX_NESTED_WIDTH=8192`
(default) or `12288`. A speed idea: fewer lm_head columns on stage 2a/b. Code: `track_1_short/portable/nested.py`
(the subsample), `portable/sampled.py` (host build, upload, warmup edges), `sampled_softmax.py` (the `NestedSampledLoss`
type), `perf/kernels/cplm.py` (one stratified LUT kernel per width; `NestedCPLMCrossEntropy`), `portable/config.py`
(knobs), `train_gpt_rtx.py` (start-up check, proof lines). Built 2027-01-01 without an idea-review doc; reviewed and
committed the same day; the 12,288 arm added by the user the same day.

The user stopped the pool after three complete seeds on 2027-01-01. Seed 1403 was incomplete.
At 8,192 columns, mean validation loss rose by 1.17 mnat and the mean time saving was 0.16% (SD 2.10 percentage
points). The output head took 41% less time under the profiler. The full runs show no reliable speedup.

## What changes

On steps 883-1253 (371 steps, stage 2a/b) the record gives each rank one 14,336-wide candidate set for its 49,152
rows: every target, `<copy>`, and stride-sweep negatives (`CandidateBuilder`). The port runs a rank's rows as two
24,576-row microbatches that share that set. With the knob, the host still builds the record's 14,336 set (the
parent), then each microbatch gets its own subset of it, `RTX_NESTED_WIDTH` columns wide:

- **exact part**: the microbatch's own targets and `<copy>`, filled up to 6,144 with the parent's most frequent ids
  (the rank's target counts before this step), rounded up to a multiple of 8 (the fp8 kernel loads 8 columns at a
  time). Weight 1.
- **tail**: width − exact ids drawn uniformly, without replacement, from the rest of the parent, weight
  (14,336 − exact) / (width − exact).

| Arm | Exact (floor) | Tail | Tail weight | Columns removed |
| --- | --- | --- | --- | --- |
| nested8192 | 6,144 | 2,048 | 4 | 6,144 of 14,336 (43%) |
| nested12288 | 6,144 | 6,144 | 1.33 | 2,048 of 14,336 (14%) |

12,288 is the tail length of the upstream stratified record (2026-12-02, #403's estimator with 6,144 exact + 6,144
tail, now #464's late stage), but here the tail is drawn from the 14,336 set, not the whole vocabulary.

The weighted sum of exponentials is an unbiased estimate of the parent's normalizer, so the loss approximates the
record's own 14,336-wide loss (not the full softmax). Its log is biased low (Jensen), and the gradient is biased too;
both shrink with the tail's share of the mass. The kernel is the late stage's stratified LUT kernel (exact-first
sets), compiled for the nested width. Nested sets have their own loss type (`NestedSampledLoss`, through
`NestedCPLMCrossEntropy`), so at both widths the backward keeps the fused dW densify of the ordinary head they
replace, and a 12,288-wide subset never shares the late stratified input. Steps outside 883-1253 keep the control's
sets: the parent build is the record's, so the stride-sweep offsets and the rank target counts match the control
after every step, and the late stratified stage (1254-1474) gets the same sets. The warmup visits both edges of the
block (882-883 and 1253-1254) at both widths: 1254 is not a stage start, and at 12,288 the width does not change
there, so without this the late graph would compile on the clock.

Cost: on 5,936 microbatches per run (371 steps × 8 ranks × 2), the logit GEMM, the CE kernel, the dX GEMM and the
sampled dW (1 row in 4) run over the nested width instead of 14,336 columns. Host side, each rank's build gets
slower: 0.89 vs 0.40 ms at 8,192 (laptop CPU, synthetic Zipf targets), about +1.5 s per run on the clock. Start-up
(untimed): two numerical checks of the nested-width kernel (and one NVRTC compile at 8,192).

## Choices made by the builder (not from a paper)

- Width 8,192 (vocab-prune's best width); 12,288 added by the user (2027-01-01) for the upstream tail length. Exact
  floor 6,144 and minimum tail 256 (the stratified builder's constants).
- Frequency fill of the exact part (as the stratified builder does), and the tail drawn from the parent, not the
  full vocabulary (user, 2027-01-01, for the 12,288 arm too).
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
371 steps (vs 284).

## Checks

- CPU (`tests/test_nested_464.py`, both widths): the schedule (only 883-1253 change, 5,936 chunks), warmup edges equal
  to the control's, sweep and histogram parity with the control, every target in its set and mapped, `<copy>` exact,
  no duplicates, the weight identity, the unbiased normalizer (4 equally likely draws), overflow and missing-`<copy>`
  errors, the late 12,288 input kept apart and uncounted, the width knob, LUT dispatch by the live width, the backward
  path by loss type, the run-end check order, and the pool runner.
- GPU smoke (`tools/smoke_nested_464.sh`): `tests/check_rtx5090.py` with the knob off (no NESTED line), then
  `--nested --nested-width 8192` and `12288`: host replay of steps 0-1253 on all 8 ranks on the real data (all
  5,936 sets checked), the nested-width kernel check at 6,144 and 6,152 exact columns, the device mapping on warmup
  steps 883 and 1253, 2 updates, validation.
- **Smoke 2027-01-01 at c557268 (8,192 only): all pass.** Off 9.123910, on 9.123918 (val loss after 2 updates);
  762 of 5,936 chunks (13%) needed a bigger exact part, max 6,776, so the smallest 8,192 tail is 1,416 ids at weight
  5.34 (at 12,288: 5,512 ids at weight 1.37); 40 nested warmup chunks.
- Every pool run needs its proof lines: `NESTED run parent=14336 width=<W> steps=883-1253 lut=pass`,
  `NESTED warmup chunks=...`, `NESTED complete chunks=5936 grown=...`; the control must have none. A run that
  misses a chunk prints `final_val_loss` and then fails without a `SCREEN_RESULT`.

## Judging (user, 2027-01-01: no fixed rule)

- One pool: seeds 1400-1404, one allocation, one command (`tools/run_nested_464.py`): per seed a fresh control
  (pr464) and both arms, 15 runs. Fresh controls because the vocab-prune analog saved 1.64%, less than the 1.8% drift
  seen between sessions (MoD, 2027-01-01). The order rotates with the seed (seed % 3), so each arm takes every slot.
- Per seed and arm: loss delta (arm − control, mnat) and time change (%). The result is judged against the noise this
  project has measured, not a fixed threshold: paired same-session loss deltas SD ~0.5 mnat (vocab-prune 965-1106
  ±0.51, pr414-stratified ±0.58), same-seed reruns ~1 mnat, paired time SD ~0.2% (vocab-prune ±0.16%), and the
  vocab-prune 681-964 analog above (+1.6 mnat / −1.64%).

## Three-seed results (2027-01-01, logs/pairs/nested464-20270101T164641Z-1887323)

| Seed (run order) | nested8192 loss / time | nested12288 loss / time |
| --- | --- | --- |
| 1400 (12288, control, 8192) | +0.92 mnat / +2.19% | +0.28 mnat / +3.12% |
| 1401 (control, 8192, 12288) | +1.16 mnat / −1.82% | +0.43 mnat / +4.00% |
| 1402 (8192, 12288, control) | +1.43 mnat / −0.87% | +0.96 mnat / −0.90% |
| **mean, n = 3** | **+1.17 ± 0.26 SD mnat / -0.16 ± 2.10 SD%** | **+0.56 ± 0.36 SD mnat / +2.07 ± 2.61 SD%** |

Time against the control by segment (s); steps 0-874 and 1275-end run the same code in every arm:

| Seed, arm | Steps 0-874 | Steps 875-1274 (block) | Steps 1275-end |
| --- | --- | --- | --- |
| 1400 nested8192 | +11.2 | +6.5 | +0.4 |
| 1400 nested12288 | +14.1 | +12.0 | −0.3 |
| 1401 nested8192 | −5.9 | −5.6 | −3.8 |
| 1401 nested12288 | +19.1 | +16.0 | −1.4 |

- Loss: 8,192 costs about +1.2 mnat, positive in all 3 seeds with SD 0.26 (vocab-prune's cuts: +1.0 and +1.6);
  12,288 about +0.6 mnat, also 3 of 3, smaller.
- Time after 3 seeds: no gain in either arm. Pair SD is 2.1-2.6%, so even 5 seeds leave a standard error near 1%;
  the pool cannot settle a ~2% speed change. (Segment split below: seeds 1400-1401.)
- Time: identical-code segments swing by up to 19 s (~4%) between runs in one allocation, as large as the
  effect, so wall time cannot resolve ~2% here in a few seeds. In the block, 8,192 got +6.5 / −5.6 s against about
  −18 s expected from the vocab-prune analog (13.7 s over 284 steps); 12,288 was slower in the block both times, but
  also slower before it.
- `tests/check_rtx5090.py` with `TORCH_LOGS=graph_breaks`, knob off and `--nested --nested-width 12288`: both pass,
  0 graph breaks, so the nested loss compiles fully. No recompile-limit warnings in the pool logs.
- The profile below tests whether the output head itself got faster.

## Profile (control against 8,192; `RTX_PROFILE_STEPS`, built 2027-01-01, run 2027-01-01)

`track_1_short/portable/nested_profile.py`, wired into `train_gpt_rtx.py` (off unless `RTX_PROFILE_STEPS=a:b`,
which needs `RTX_MAX_STEPS >= 2b - a`). `tools/profile_nested_464.sh` runs the control, then the 8,192 arm, each to
step 1032 at seed 1400 with `RTX_PROFILE_STEPS=1000:1016`, and prints `tools/profile_nested_464.py`'s table. Both
windows are 16 consecutive steps of the timed loop, after the warmup, with all 8 virtual ranks, inside the nested
block, one stage and one attention window (checked at start-up):

- steps 1000-1015, no profiler: host time of candidate construction (`build_rank`), upload (`sampled.microbatch`:
  its copies block until the GPU catches up), the forward and backward calls and the rest; GPU time (CUDA events)
  of upload + row gather, forward and backward.
- steps 1016-1031, `torch.profiler` with CPU ops and shapes: GPU busy time; the output GEMMs by shape (logits,
  dX, sampled dW, all through `nanogpt::selected_lt`); the dW op as a whole; the weighted CE kernel; the row
  gather; host time blocked in CUDA syncs (under the profiler's overhead).
- Uncovered time is the profiled window's wall time minus the union of recorded device intervals in that window.
  It can include tracing overhead. These measurements cannot isolate CPU stalls in the clean window.
- Each measure is ms per step (16 microbatches); the table also checks 16 calls per step for each lm_head part.
  Per run: `logs/profile-nested464-<UTC>/<arm>/profile-prof-<arm>_s1400.json`, and `compare.txt`.

Result (2027-01-01 at 952b872, seed 1400, one run per arm; logs/profile-nested464-20270101T201606Z in the
../modded-nanogpt-nested-464-prof worktree), ms per step (16 microbatches):

| Measure | Control | nested8192 | Difference |
| --- | --- | --- | --- |
| lm_head: logit GEMM | 15.54 | 9.93 | −5.61 |
| lm_head: dX GEMM | 17.28 | 9.09 | −8.20 |
| lm_head: dW op (incl. its GEMM 4.01 → 2.50) | 6.31 | 4.05 | −2.26 |
| lm_head: weighted CE kernel | 7.47 | 4.23 | −3.24 |
| lm_head: row gather | 0.13 | 0.08 | −0.05 |
| **lm_head total** | **46.73** | **27.38** | **−19.35** |
| host: candidate construction | 7.03 | 11.48 | +4.45 |
| host: forward / backward call | 214.37 / 277.13 | 236.38 / 299.53 | +22.01 / +22.39 |
| GPU: forward / backward (events) | 226.58 / 277.17 | 239.67 / 300.76 | +13.09 / +23.59 |
| step wall time (clean window) | 628.51 | 665.88 | +37.38 |
| step wall time (profiled window) | 1768.90 | 1825.26 | +56.36 |
| recorded device activity (profiled window) | 1569.71 | 1609.29 | +39.58 |
| uncovered time (profiled window) | 199.20 | 215.97 | +16.78 |

- Each output operation ran 16 times per step in both arms. If the measured 19.35 ms saving carried through
  unchanged for all 371 affected steps, it would save 7.18 s (about 0.86% of an 835 s run) before overhead.
  This extrapolation depends on the hardware and the trace.
- In the clean window, building candidates took an extra 4.45 ms per step. Forward and backward elapsed time
  also increased. Host and device intervals overlap. Their durations cannot be added to assign a cause.
- The profiler slowed steps by 2.7–2.8×. Commit `952b872` subtracted busy time from a different window, producing
  negative idle estimates. Mixing the windows also makes the apparent 56 ms increase outside the head unreliable.
  The source of the clean-window slowdown remains unresolved.
- Reanalysis of the original JSON files with `d400f2a` found that the largest increase among groups in both
  top 30 lists was 0.33 ms/step (attention backward). The largest decrease was 17.25 ms/step (a cuBLAS GEMM).
  The ten displayed group deltas sum to −16.63 ms/step. They can overlap the output-head measurements.
  The comparison excludes groups appearing in only one list and smaller kernels. It cannot establish the cause
  of the slowdown. The table uses the original JSON precision before rounding each displayed value.
- Since `d400f2a`, the comparison script recomputes uncovered time from the two profiled measurements even for
  old JSON files. It counts the dW GEMM once and compares kernel groups present in both top 30 lists.
  Use the updated script with the original profile directory to inspect them without another GPU run.

```bash
p="$HOME/speed-run/modded-nanogpt-nested-464-prof/logs/profile-nested464-20270101T201606Z"
python tools/profile_nested_464.py "$p/control/profile-prof-control_s1400.json" "$p/nested8192/profile-prof-nested8192_s1400.json"
```

GEMM algorithm check (2027-01-01): `selected_lt` prints one `[Lt check]` line per (shape, alignment) key when it
first compares its tuned cuBLAS kernel with the default. All 9 pool runs and both profile runs had 16 checks, all
True, none after the warmup, so failed checks explain neither the run-to-run noise nor the nested run's extra
time. Not visible in the logs: the silent fallback to the default kernel when cuBLAS's algorithm list for a call
lacks the tuned one (unchecked).

Late-stage split variants, skipped (user, 2027-01-01): the late stage (1254-1474) at 12,288 with 8,192 exact +
4,096 tail or 10,240 + 2,048, and 8,192 + 2,048 at 10,240, were proposed and not built. In this project the tail,
not the exact part, is the lever: vocab-prune's wider exact part (same 2,048 tail) was no better; #403's +1.23 mnat
on #414 went away upstream when the tail tripled to 6,144 at the same exact part; here the 3x longer tail halved
nested's cost. The late exact part is already at its floor (each chunk's own targets), and 10,240 would save only
about 1.4 s per run (3.2 ms per 1,000 columns per step, from the profile).

## Commands (RTX 5090)

Setup once (login node); later updates: `git -C ~/speed-run/modded-nanogpt-nested-464 pull --ff-only`.

```bash
cd ~/speed-run/modded-nanogpt && git fetch -q origin && git worktree add ../modded-nanogpt-nested-464 experiment/nested-464 && mkdir -p ../modded-nanogpt-nested-464/logs
```

In a GPU shell inside tmux (`tmux new -s nested464`, then `srun --gres=gpu:rtx5090:1 --time=06:00:00 --pty bash`):

```bash
. ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt-nested-464 && export DATA_PATH=$HOME/speed-run/modded-nanogpt
bash tools/smoke_nested_464.sh 2>&1 | tee logs/smoke-nested464.console.txt
```

Only if it ends with `SMOKE_SUMMARY all=pass` (15 runs; at ~15 min per run, as in the ideas-464 pool, about
3.75 h):

```bash
python -u tools/run_nested_464.py --seeds 1400 1401 1402 1403 1404 2>&1 | tee logs/pool-nested464.console.txt
grep -h "^PAIR_COMPLETE" logs/pool-nested464.console.txt
```

Each finished seed also writes `logs/pairs/nested464-<UTC>-<pid>/seed-<seed>.json`. Ctrl-C stops the pool; finished
seeds stay.

Profile (about 15 min per arm; waits for any running training on the node):

```bash
bash tools/profile_nested_464.sh 2>&1 | tee logs/profile-nested464.console.txt
```
