# Paired-layer reach cap on the PR #414 port (experiment/pr-paired-window)

Question (user, 2026-12-04): do the two frozen paired-window successes (experiment/paired-window, docs/paired-window.md
there) still pay on the newer base, pr-baseline 69b98a8 = upstream PR #414 ported to one RTX 5090 (docs/pr414-port.md)?

On the #92 port (seeds 1000-1003): REACH=128 +0.32 mnat, -1.46%; REACH=64 +1.53 mnat, -2.46% (both passed the go rule).

## Change
Branch from pr-baseline 69b98a8 + the pair runner pinned to it (tools/run_pair.py from pr-vocab-prune 1d2619e).
Knob `RTX_PAIRED_REACH` (portable/config.py): 0 (default) = pr-baseline bit for bit; R > 0 (a multiple of 64) caps the
paired layers' (0, 2, 5) mask window at min(ws_short, 2R) doubled positions = R tokens, every stage and the final
validation. Two things #414 adds over #92, both made to follow the cap:
- SSMax (PR #409, mask-aware): the paired layers' visible-key cap (model/gpt.py update_ssmax_window) is the capped
  window, so log N_vis counts the keys they really see. Normal short and long layers unchanged.
- Truncated attention backward (stages 1-3: 384 -> 256, 640 -> 384 tokens): the paired mask keeps its own truncation
  only where the backward window is narrower than its cap. At R = 64 and 128 it never is (caps 128 / 256 doubled
  positions <= 256 / 384), so their paired backward is exact over the capped window; the normal short layers keep
  the record's truncation.
Not changed: rotary tables (YaRN), attn_scale, bm_size, the window schedule, other layers' masks, model, data.
Proof line: `RTX_PAIRED_REACH=128 paired_reach stages=64,128,128,128,128 val=128 record=64,192,320,320,384
layers=paired yarn=record ssmax_cap=capped`.

CPU tests: tests/test_pr_paired_window.py (10: reach 0 = pr-baseline's masks bit for bit, training builds and
truncated backward included; capped paired mask = reference in the forward and after enter_backward(); normal
masks unchanged; the candidate points never truncate the paired backward; SSMax cap; proof line; bad values; smoke
gate keeps the knob; only expected files changed). Suite 61/61.

## Pre-registered test (seeds 1000-1003 pairs, tools/run_pair.py, baseline = pr-baseline)
- Points: REACH=128 and REACH=64, as on the #92 port.
- Forecast: time saving smaller than on #92 in seconds' share if #414's step is faster elsewhere, about the same
  in absolute seconds (~12 s / ~21 s on the 5090); loss about the same (+0.3 / +1.5 mnat).
- Same go rule: loss <= +2 mnat AND price <= 1.2 mnat per 1% time saved AND saving >= 0.4%.

```bash
for R in 128 64; do python -u tools/run_pair.py --seeds 1000 1001 1002 1003 --label pr-paired-window-$R --candidate-env RTX_PAIRED_REACH=$R 2>&1 | tee logs/pair-pr-paired-window-$R.console.txt; done
grep -h "PAIR_COMPLETE" logs/pair-pr-paired-window-*.console.txt
```

## Results
2026-12-05, seeds 1000-1003 (commit 1aacb53, node antemurale; mnat; mean +- SE over 4 seeds):

| Reach | Loss delta per seed | Mean loss | Baseline / candidate s per seed | Mean time | Median time | Verdict |
|---|---|---|---|---|---|---|
| 128 | +0.15, +0.91, -0.36, +0.70 | +0.35 +- 0.28 | 731.6/710.8, 733.5/766.2*, 786.0*/723.5, 730.5/710.5 | -2.27% +- 2.55 | -2.79% | go on the median; 2 arms disturbed |
| 64 | +0.27, +1.61, +1.14, +1.82 | +1.21 +- 0.34 | 708.1/715.3, 721.9/705.4, 710.2/711.1, 714.5/703.0 | -0.69% +- 0.76 | -0.74% | no on these numbers (price 1.75) |

*Disturbed arms: seed 1001's candidate (+33 s over the other 128 candidates) and seed 1002's baseline (+53 s
over the other baselines). The two clean 128 pairs agree: -2.84%, -2.73% (-20 s).
- Loss: as on the #92 port (+0.35 vs +0.32; +1.21 vs +1.53). SSMax with the capped visible-key count costs nothing.
- Time does not add up: REACH=64 removes more work than 128 yet saved 0.7% vs 2.8%. The 128 pairs' baselines
  ran ~731 s, the 64 pairs' (run hours later) ~714 s; the candidates ran 703-723 s in both. The node's speed
  drifted between the two batches, and each pair runs baseline then candidate, so pair-level drift lands in the
  delta. Neither time is trustworthy alone.
NEXT (proposed): rerun both points interleaved by seed (128 then 64 at each seed) so drift hits both alike.

### Interleaved rerun (2026-12-06, labels pr-paired-window-128-r2 / -64-r2; order per seed: 128 pair, then 64 pair)

| Seed | 128: loss / base s / cand s / time | 64: loss / base s / cand s / time |
|---|---|---|
| 1000 | +0.89 / 726.0 / 699.4 / -3.66% | +0.88 / 729.0 / 701.2 / -3.81% |
| 1001 | +0.77 / 700.1 / 695.1 / -0.72% | +1.13 / 719.3 / 691.7 / -3.85% |
| 1002 | -0.29 / 705.5 / 697.5 / -1.13% | -0.00 / 699.5 / 694.5 / -0.73% |
| 1003 | +0.40 / 704.2 / 699.2 / -0.71% | +0.32 / 700.0 / 688.7 / -1.61% |
| mean | +0.44 +- 0.27, -1.56% +- 0.71 (-11.1 s) | +0.58 +- 0.26, -2.50% +- 0.79 (-18.0 s) |

Pooled with the first batch (8 pairs each, mean +- SE):
- REACH=128: +0.40 +- 0.18 mnat, -1.91% +- 1.23 (median -1.93%, -14.4 s); price 0.21; net 1.58%. Go, both batches.
  Without the two disturbed arms (6 pairs): -1.97% +- 0.52.
- REACH=64: +0.90 +- 0.23 mnat, -1.60% +- 0.61 (-11.5 s); price 0.56; net 0.85%. Go, but the batches disagree
  (-0.69% first, -2.50% rerun).
- Noise is in the baseline arms: in the rerun they ran 700-729 s (SD 12 s), the candidates 689-701 s (SD 2-5 s);
  the slow baselines came early in the batch. Within the same hours the 64 candidates ran 3.8 s faster than the 128
  candidates, as expected.
- Versus the #92 port: 128 saves about the same seconds (14 s vs 12.5 s), as forecast; 64 costs less loss here
  (+0.90 vs +1.53 mnat), maybe because SSMax counts the capped window. The first batch's -2.8% for 128 was optimistic.
NEXT (user decides): the 64-then-128 schedule on this port, or an 8xH100 interleaved pool of REACH=128.

## Stage schedule on the #414 port (user 2026-12-06: "build schedule first")
The best #92 point (experiment/paired-window, REACH_STAGES=64,64,64,128,128: +0.27 mnat, -1.80%, net 1.58%) on this base.
- Knob `RTX_PAIRED_REACH_STAGES` (portable/config.py): one paired reach per training stage (5 values; 0 = the record's
  window there), in place of RTX_PAIRED_REACH (not both). The final validation uses the last stage's reach.
- The training manager tracks the stage's reach (training.py `paired_reach`, set in reset / advance_schedule /
  apply_final_ws_ext); the trainer builds the training masks with it and the validation masks with the last
  stage's (portable/attention.py stage_paired_reach / paired_val_reach). The SSMax paired cap follows it too,
  including at the taper start, where the reach changes (64 -> 128) but the record's windows do not.
- #414 stages: 280, 315, 375, 59, 20 steps (1049), so 128 covers the last 79 steps. Paired backward stays exact
  (caps 128/256 doubled positions <= the truncation windows 256/384).
- Proof line: `RTX_PAIRED_REACH_STAGES=64,64,64,128,128 paired_reach stages=64,64,64,128,128 val=128
  record=64,192,320,320,384 layers=paired yarn=record ssmax_cap=capped`.
- CPU tests (tests/test_pr_paired_window.py, 16): resolution, stage lookup by the real schedule, proof line, every
  stage's mask at its reach = reference with exact backward, the manager's SSMax calls on every transition (taper
  included) run from training.py's own source, trainer wiring, bad values, smoke gate keeps the knob. Suite 67/67.

Pre-registered (seeds 1000-1003 pairs, baseline = pr-baseline; same go rule):
- Forecast: loss like REACH=128 (+0.3 to +0.5 mnat); time between REACH=128 and REACH=64, about -1.5 to -2.5%.
- It joins the 8xH100 pool (with REACH=128 and 64) if it passes; the pool, not this batch, decides between them
  (5090 batches here differ by up to ~1% from baseline-arm noise).

```bash
python -u tools/run_pair.py --seeds 1000 1001 1002 1003 --label pr-paired-window-stages --candidate-env RTX_PAIRED_REACH_STAGES=64,64,64,128,128 2>&1 | tee logs/pair-pr-paired-window-stages.console.txt
```

### Stage schedule results (2026-12-06, commit daf1856, node antemurale; 4 smoke gates passed)

| Seed | Loss delta (mnat) | Baseline s | Candidate s | Seconds | Time |
|---|---|---|---|---|---|
| 1000 | +0.93 | 708.0 | 698.4 | -9.7 | -1.36% |
| 1001 | +1.43 | 707.6 | 697.2 | -10.4 | -1.47% |
| 1002 | +1.82 | 709.6 | 694.4 | -15.2 | -2.14% |
| 1003 | +1.00 | 709.3 | 694.8 | -14.4 | -2.04% |
| mean +- SE | +1.30 +- 0.21 | | | -12.4 | -1.75% +- 0.20 |

- Go rule: loss +1.30 <= 2; price 0.74 mnat per 1% <= 1.2; saving 1.75% >= 0.4. **Go**, net 0.67%.
- Loss misses the forecast (+0.3 to +0.5): it lands with REACH=64 (+0.90 +- 0.23), not REACH=128 (+0.40 +- 0.18).
  On this port the late 128 stages do not buy the loss back (on the #92 port they did: +0.27 vs +1.53).
- Time is the cleanest batch on this port: baselines 707.6-709.6 s, candidates 694.4-698.4 s. -1.75% sits between
  the 128 (-1.91%) and 64 (-1.60%) pooled means, as forecast.
- Ranking by net: REACH=128 1.58% > REACH=64 0.85% > schedule 0.67%. The schedule costs 3x the loss of 128 for the
  same saving, so it adds nothing over 128.
NEXT (user decides): 8xH100 interleaved pool of REACH=128 (with or without 64) against pr-baseline; schedule dropped.
