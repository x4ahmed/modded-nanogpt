# Same-state pulse replay on the single-GPU #422 port

**Status (2026-12-25)** The 25% dip at reversals did not reproduce its
early gain across fresh seeds. The timing test missed its criterion.
I would hold off on full adaptive runs. Neither replay measured final
validation loss or speed.

## Timing follow-up (2026-12-25)

Run `python -u tools/run_pulse_replay.py --timing` on this branch for
fresh seeds 1005 and 1006. The original command stays available. This
diagnostic asks whether the identical 25% dip helps more during a strong
reversal than outside the trigger. Keep the two-update layer 10 pulse,
the original schedule, two no-pulse controls, and the 16-batch horizon.
The early smoke is excluded. No parameter change persists on the trunk.

Use the same three 50-update windows. In each, take one strong reversal
(four-step mean cosine below −0.80 and share above 55%) and one weaker
or absent reversal (cosine at least −0.60, any share). Both require four
valid observations. Skip intermediate cases. This tests the combined
rule. The gradient share can differ between conditions. Prefer a strong
reversal first on seed 1005 and the other condition first on 1006 for
the first eight eligible start positions. After that take either.
Use the first opposite case at least 20 updates later with matching
step modulo four. This separates the four-step histories and follow-ups
and matches Adam and sparse-table cadence. Keep all misses visible.

Primary measure is the next-eight loss change versus duplicate controls
at a reversal minus the same change at its matched comparison. Negative
favors triggering. Average complete pairs within seed, then weight seeds
equally. Also report 1–4, 9–16 and 1–16. If either seed has no complete
pair, the result is inconclusive. Look for agreement across seeds and
compare to control variation before testing full training. Verify threshold
boundaries, spacing, misses, rates and summary signs with local tests.

```bash
source ~/venvs/nanogpt/bin/activate &&
cd ~/speed-run/modded-nanogpt &&
git fetch origin &&
git switch experiment/pulse-replay &&
git pull --ff-only &&
mkdir -p logs &&
set -o pipefail &&
python -u tools/run_pulse_replay.py --timing 2>&1 | tee "logs/pulse-timing-$(date -u +%Y%m%dT%H%M%SZ).txt"
```

Read TIMING_PAIR and TIMING_MISS for coverage, TIMING_SUMMARY for the
loss contrast and REPLAY_BUNDLE for the pulse-timing ZIP. For batches=8
look for a negative reversal delta and a negative difference on both
seeds, with effects larger than duplicate control variation.

67 tests passed locally including simulated timing and original launches.
On the archived 999/1000 pilot traces the two order preferences produced
11 complete pairs in 12 window checks. This only tests sampling coverage.

### Result (2026-12-25, seeds 1005 and 1006, commit 897fcae)

Verified the RTX 5090 archive `pulse-timing-20261225T201437Z.zip` against
the #422 port f369135. Checked the trigger histories, spacing, sampler
cursors, applied rates and recovery. Recomputed all four horizons from
the per-batch losses. Both middle windows had only an outside checkpoint
(529 and 521). Both were excluded, along with the two smoke tests.

Changes below are training loss in millinats relative to the mean of two
unchanged replays at each checkpoint. Negative differences favor reversals.

| Seed | Reversal / outside update | Reversal, 1–8 | Outside, 1–8 | Difference |
|---|---|---:|---:|---:|
| 1005 | 371 / 399 | −0.1423 | +0.3016 | −0.4439 |
| 1005 | 612 / 632 | −0.1476 | −0.0226 | −0.1251 |
| 1006 | 390 / 370 | +0.5971 | −2.0739 | +2.6710 |
| 1006 | 640 / 612 | −0.1708 | −0.0875 | −0.0833 |

| Batches | Reversal | Outside | Difference | Control gap, reversal / outside |
|---|---:|---:|---:|---:|
| 1–4 | −0.2679 | −0.1328 | −0.1351 | 0.0696 / 0.0694 |
| 1–8 | +0.0341 | −0.4706 | +0.5047 | 0.1383 / 0.1409 |
| 9–16 | +0.2123 | +0.3464 | −0.1342 | 0.3996 / 0.5899 |
| 1–16 | +0.1232 | −0.0621 | +0.1853 | 0.2537 / 0.2888 |

- The primary eight-batch difference was −0.2845 on seed 1005 and
  +1.2938 on 1006 (mean +0.5047, sample SD 1.1160, SE 0.7892).
  The two windows per seed share a training trajectory. Three of four
  comparisons favored reversals, but the seeds disagreed.
- The largest comparison passed the same checks as the others. At 370
  the outside dip gained 2.0739 mnat over the first eight batches, then
  lost 2.6749 over the next eight. All pairs count. Neither timing has
  a convincing advantage over 16 batches.
- The earlier six reversals averaged −0.2998 mnat over eight batches.
  The fresh reversal mean of +0.0341 fails to replicate that gain.
  If testing a full schedule, prioritize a fixed 10% dip at 386–387
  without gradient logging against fresh matched #422 runs. That separate
  hypothesis comes from the earlier sweep and fixed replay.

## Original checkpoint experiment

**Status (2026-12-25)** Complete. The 25% reduction beat both controls
over the next eight batches at all six reversals. The mean advantage
nearly disappeared over batches 9–16. Only two training trajectories
were sampled. Final validation and speed remain untested.

## Plan and acceptance criteria

Branch directly from pr422-moe-baseline f369135. RTX_PULSE_REPLAY defaults
to off. This is a local training diagnostic. Leave ordinary training,
validation, data, schedule, stage boundaries and optimizer rules unchanged.
Use fresh seeds 1003 and 1004. On each unchanged trajectory, look for the
first four-sample reversal per pilot window (361–410, 518–567, 609–658).
Mean consecutive gradient cosine must be below −0.80 and mean share of
dense MLP squared gradient norm above 55%. Reserve the last update for
the second pulse step. Record misses. Also test fixed update 386, merging
identical starts. All updates here are one-based.

Pause after the triggering backward, before any optimizer work. Snapshot
the weights, FP8 buffers, optimizer and table state, pending gradients,
sampled-softmax cursor and RNG to host memory. Cache future batches once.
Run two unmodified controls and three two-update pulses (0.90×, 0.75×,
1.10×) on layer 10 dense input matrix 6, including gated decay. Reverse
the treatment order for seed 1004. Restore the checkpoint for each replay
and for the continuation. Check restored bytes, trigger gradient, actual
matrix rates, recovery and sampled cursor. Never cross a stage boundary.

Measure the next 16 per-token training losses, excluding the trigger batch.
Primary diagnostic is next-eight mean versus the two-control mean at
reversal events. Also inspect 4 and 16 batches, gradient cosine, the gap
between duplicate controls and fixed timing separately. A difference
within control variation is inconclusive. Require consistent direction
across seeds before considering full pairs. No timing or validation claims.
Test state restoration, branch isolation, order, thresholds, missing and
overlapping windows, and bundling. Require RTX_PULSE_REPLAY startup,
an early real replay smoke check, and completion records for both seeds.

## Run on one allocated RTX 5090

```bash
source ~/venvs/nanogpt/bin/activate &&
cd ~/speed-run/modded-nanogpt &&
git fetch origin &&
git switch experiment/pulse-replay &&
git pull --ff-only &&
mkdir -p logs &&
set -o pipefail &&
python -u tools/run_pulse_replay.py 2>&1 | tee "logs/pulse-replay-$(date -u +%Y%m%dT%H%M%SZ).txt"
```

The launcher checks the pinned ancestor and runs tests/check_rtx5090.py
with replay off, then two partial training trajectories with replay on.
Each does a small five-arm replay at update 4 to test the actual training
path. It is excluded from summaries. The trajectory continues with
original settings to the last trigger or update 657. A missed window
is logged as 0. No earlier ZIP or checkpoint file is needed.

Each checkpoint lives in CPU RAM until its branches finish. Allow roughly
15 GiB of extra host memory for a snapshot of the single-GPU port. The
REPLAY_CHECKPOINT line reports the actual tensor payload. The trainer
reuses the next 16 batches, including their CPU target arrays, in all
arms and the continuing run. The first control uses the live state.
The second control checks restored tensor bytes against the saved copy.
The trainer checks the first gradient in every arm, reads the high and
low bits of the updated weights and checks the first update norm against
the requested multiplier. Later gradients can diverge. The local reports
record actual rates, update norms, sampler offsets, gradient signals and
losses. The ZIP intentionally contains no model weights or tokens.

REPLAY_RESULT shows next-eight loss change for each event. Negative
favors the pulse. control_gap is the absolute gap between the two
unchanged controls over the same horizon. REPLAY_SUMMARY averages within
each seed, then across seeds. If a reversal coincides with update 386,
the same event contributes to both categories. Interpret comparisons
with fixed timing descriptively. A coincident event adds no independent
evidence. A seed with no reversal leaves that summary inconclusive.
REPLAY_BUNDLE gives the ZIP path. No W&B upload.

## Verification

The 64 local tests passed, including a small synthetic CPU and CUDA
optimizer, real bank scalar staging for 16×2816×768 synthetic CUDA
gradients, schedule and data checks, and a simulated two-seed launcher.
The rerun exercised the full compiled #422 optimizer on a 5090.

The first RTX attempt (20261225T181357Z, seed 1003) finished warmup
but stopped before update 1. Replay omitted num_buckets when building
the prefix table. Both paths now use the same single-bucket initializer.
The regression reproduced the original TypeError and checks the model
and sampler tables on a small vocabulary.

## RTX 5090 results (2026-12-25)

Verified the ZIP for batch `20261225T182658Z` (aca73cf on f369135).
SHA256 `9e6e5d00dc1b86350090f88bd3439c2387f5fe0ef74512e541f8c44b7e77b676`.
Both restore smokes passed. Recomputed all saved loss summaries from
the traces, checked rates, recovery and sampled cursors, and verified
first-update norm ratios within 0.0001 of the intended multipliers.
The earlier traceback is from the separate 181357Z launch.

Lower is better. Units are millinats of per-token training loss, relative
to the mean of two unmodified replays. The gap is the absolute difference
between those controls. To beat both controls the delta must be below
minus half the gap. This comparison is descriptive.

| Seed | Trigger | Control gap | −10% | −25% | +10% |
|---|---:|---:|---:|---:|---:|
| 1003 | 364 | 0.2421 | −0.2252 | −0.7818 | −0.0092 |
| 1003 | 532 | 0.0520 | −0.0679 | −0.0795 | +0.2495 |
| 1003 | 617 | 0.0739 | −0.2172 | −0.1363 | +0.3755 |
| 1004 | 373 | 0.0116 | −0.2100 | −0.1936 | +0.2076 |
| 1004 | 530 | 0.1891 | −0.1871 | −0.5030 | −0.4249 |
| 1004 | 612 | 0.2019 | +0.1163 | −0.1046 | +0.1168 |
| Fixed 1003 | 386 | 0.0731 | −0.5937 | −0.2990 | +0.2580 |
| Fixed 1004 | 386 | 0.2916 | −0.0324 | −0.0809 | +0.1269 |

The table above covers the primary eight batches. Below, batches
9–16 are evaluated separately to check whether the early gain lasts.

| Events | Batches | Control gap | −10% | −25% | +10% |
|---|---|---:|---:|---:|---:|
| Reversal | 1–4 | 0.0976 | −0.1053 | −0.3277 | +0.1491 |
| Reversal | 1–8 | 0.1284 | −0.1319 | −0.2998 | +0.0859 |
| Reversal | 9–16 | 0.2548 | −0.0870 | −0.0053 | +0.2003 |
| Reversal | 1–16 | 0.1778 | −0.1094 | −0.1525 | +0.1431 |
| Fixed | 1–4 | 0.1746 | −0.3641 | −0.3237 | +0.0267 |
| Fixed | 1–8 | 0.1823 | −0.3131 | −0.1900 | +0.1924 |
| Fixed | 9–16 | 0.2148 | −0.3498 | +1.3604 | −0.4521 |
| Fixed | 1–16 | 0.1986 | −0.3314 | +0.5852 | −0.1298 |

- The 25% dip averaged −0.3325 and −0.2671 mnat for the two seeds
  over batches 1–8. It beat both controls six times, with five gains
  larger than the entire control gap. Mean gradient cosine moved from
  −0.6263 to −0.5588. It was less negative at all six events.
- Over batches 9–16 the seed means were +0.3689 and −0.3795 mnat.
  Their near-zero average hides disagreement. The change in mean
  cosine also reversed direction. The 16-batch cumulative gain includes
  the initial eight batches.
- Fixed 0.90× beat both controls over 16 batches on each seed (−0.3387
  and −0.3241 mnat). At 386 the four-step cosine was −0.7034 for 1003
  and −0.9190 for 1004. The second qualified as a reversal and its
  replay overlaps the end of the earlier 373 window. This comparison
  cannot isolate the value of the trigger.
- The timing follow-up above tests whether the reversal trigger adds value.
