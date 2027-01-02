# Asymmetric radial gains for Geo (#466 port)

Branch `experiment/geo-radius-466` from `experiment/rtx-466` 82ef865 (the #466 port, docs/rtx-466.md). Knob
`RTX_GEO_RADIUS` = `off` (default, #466: 0.25 and 0.25) | `balanced` (up 0.1875, down 0.375) | `reverse` (up 0.3125,
down 0.125). Proposed 2027-01-01 in an idea review, built at the user's request with both variants. Status: **built,
CPU-tested; smoke passed 2027-01-01. Pool stopped by the user after 2 of 5 seeds (2027-01-02): both
variants worse, no gain.** See Result below.

Smoke (2027-01-01 at 1ac200b, all pass): #466's Geo kernels match the fp64 reference on the RTX 5090 (worst error
1.1e-5 of the update's size, tolerance 2e-3, all four gain cases); off, balanced and reverse each passed with their
proof lines and step-64 gains; validation after 2 updates 9.106134 / 9.106215 / 9.106082.

## What changes

#466's Geo scales each dense-MLP and MoE-expert projection's proposed change in log radius by a gain g, the same g
for the up (reader) and the down (writer) projection. With ReLU², the MLP output scales with up² × down, so the up
projection's radius moves the output twice as much as the down projection's. The variants move g between the two
while keeping 2 g_up + g_down = 0.75, so a uniform scaling of both projections moves the output by the same factor in
all three (CPU test through the fp64 Geo reference). Balanced halves the up projection's share relative to #466's;
reverse doubles it, as a direction check. With equal, independent noise in the two projections' log radii, the
output-scale variance weight 4 g_up² + g_down² is 0.9x #466's for balanced and 1.3x for reverse.

Unchanged: the angular gain (0.70, then 0.625 from step 892), the plain proposal for the down projections on steps
0-63, the ANVIL LR gains, every other bank, and the kernels: they already read separate reader and writer gains, so
there is no time cost.

Code: `training.GEO_RADIAL` and `geo_schedule`; the knob in `portable/config.py`; `train_gpt_rtx.py` sets the pair
before the TrainingManager is built and prints `GEO_RADIUS run <name> up=<u> down=<d> (2 up + down = 0.75)`; #466's
`GEO run` line shows the step-64 gains.

## Checks

- CPU (`tests/test_geo_radius_466.py`): the schedule per variant, the invariance (a uniform 1.2x scaling of a ReLU²
  MLP moves its output by 1.2^0.75 in every variant), the variance weights, the knob values, the wiring and the pool
  runner.
- GPU smoke (`tools/smoke_geo_radius_466.sh`): `tests/check_geo.py` (#466's kernels against the fp64 reference on
  this card), then `tests/check_rtx5090.py` off, balanced and reverse, each with its proof lines.

## Judging (no fixed thresholds)

Loss at matched steps (1,463) against a fresh #466 control per seed (the control arm is also the local #466
baseline). Time is only a sanity check: no time effect is expected. Pair noise is about 0.3-0.5 mnat, so about 3 pairs
show a 0.5 mnat change and about 8 pairs a 0.3 mnat change. The reverse arm tells whether the mechanism is real: if
balanced helps and reverse hurts, the up/down asymmetry matters. At #466's rate, 1 mnat is about 8 steps or 140 ms on
8xH100.

## Commands (RTX 5090)

Setup once (login node):

```bash
cd ~/speed-run/modded-nanogpt && git fetch -q origin && git worktree add ../modded-nanogpt-geo-radius-466 experiment/geo-radius-466 && mkdir -p ../modded-nanogpt-geo-radius-466/logs
```

In a GPU shell inside tmux (`tmux new -s georadius`, then `srun --gres=gpu:rtx5090:1 --time=05:00:00 --pty bash`):

```bash
. ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt-geo-radius-466 && export DATA_PATH=$HOME/speed-run/modded-nanogpt
bash tools/smoke_geo_radius_466.sh 2>&1 | tee logs/smoke-georadius466.console.txt
```

Only if it ends with `SMOKE_SUMMARY all=pass` (15 runs, about 15 min each, about 3.75 h):

```bash
python -u tools/run_geo_radius_466.py --seeds 1400 1401 1402 1403 1404 2>&1 | tee logs/pool-georadius466.console.txt
grep -h "^PAIR_COMPLETE" logs/pool-georadius466.console.txt
```

## Result (2027-01-02, cf1002c, pool stopped by the user after seeds 1400-1401)

Folder `logs/pairs/georadius466-20270101T225520Z-1945325` (cluster). Loss change against the same seed's fresh #466
control, at 1,463 steps:

| seed | balanced | reverse |
|---|---|---|
| 1400 | +0.44 mnat (+3.44% time) | +0.46 mnat (+2.02%) |
| 1401 | +0.75 mnat (+2.28%) | +1.14 mnat (+0.99%) |
| mean | +0.59 | +0.80 |

- Both arms are worse on both seeds; pair noise is about 0.3-0.5 mnat, so neither is clearly outside it yet.
- The direction check fails: balanced and reverse moved the same way, not opposite ways, so the up/down asymmetry
  shows no effect; #466's equal 0.25 / 0.25 looks at or near the best split. Caveat: the two arms share one control
  per seed, so a lucky control lifts both deltas.
- Time changes are session noise (same kernels, no time effect expected).
- The diagnostic (analysis/geo-stats-466) had already removed the arms' stated reason (output-scale noise is about
  0.05% per step); what they tested was the up/down step-size shift. Verdict: closed, no gain.

