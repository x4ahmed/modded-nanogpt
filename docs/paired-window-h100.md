# Paired-layer window cap on PR #414, 8xH100 (branch experiment/paired-window-h100)

**Status (2026-12-06):** built, CPU-tested (9/9), not yet run on a GPU. Base: PR #414 `5df6c16` (29.8578 s, val
3.27869 +/- 0.00144, n=16). Setting: reach 128 on the paired layers 0, 2, 5 (pool 1 of the plan; user 2026-12-06:
"focus pool of rank 1"). Node kit: `records/track_1_short/2026-12-06_PairedWindow128On414/`.

## Evidence before the node (RTX 5090)
- #414 port (experiment/pr-paired-window, 8 pairs): +0.40 +/- 0.18 mnat, -1.91% (-14.4 s), net 1.58% (best there).
- #92 port (experiment/paired-window, 4 seeds): +0.32 mnat, -1.46% (-12.5 s). Cited in the PR as a second base.
- Window 64 (+0.90 mnat) and the 64-then-128 schedule (+1.30 mnat) are not pooled: on #414 they land at or above
  3.28 on average, so no affordable pool passes rule 2 (pools 2-3 of the plan, 6 + 3 legs each, only if wanted).

## What runs
- `track_1_short/config.py`: `PAIRED_REACH` (environment, default 128 on this branch; 0 = PR #414; multiple of 64),
  `paired_window_tokens(ws_short)` = min(ws_short, 2 * reach) in doubled positions, `paired_reach_proof_line()`.
- `model/gpt.py` forward: the paired layers' FA3 window = paired_window_tokens(ws_short); their backward window =
  min(ws_short_bwd, that) (exact in every stage: 128/256/256/256/256 vs truncation 128/256/384/640/768).
  `update_ssmax_window`: the paired SSMax cap = the same window. Stage changes, CUDA-graph keys and warmup are
  #414's (the window is a function of ws_short).
- `train_gpt.py`: rank 0 prints `PAIRED_REACH=128 paired_reach stages=64,128,128,128,128 val=128
  record=64,192,320,320,384 layers=0,2,5 ssmax_cap=capped`.

## Tests (CPU, `C:/Users/Ahmed/anaconda3/python.exe -m unittest discover -s tests -p 'test_*.py'`)
9 tests: default and windows, proof line, environment values (subprocess), gpt.py's window block run from its own
source on every stage and at validation (knob off = #414's lists, on = capped and exact backward), update_ssmax_window
from source, wiring, pool_statistics regexes vs the printed line and not the source, kit paths and refusal of an
inherited PAIRED_REACH.

## Pool plan (pre-registered)
- `node.sh smoke` (gpu_check + one run, not in the pool), then `node.sh pool 24 12`: 24 candidate + 12 #414 legs,
  interleaved, every leg counts.
- Why 24: #414's loss margin under 3.28 is 1.3 mnat; at +0.4 mnat and SD 1.44 mnat per run, 24 legs give about a
  70% chance of rule 2 (18 legs about 55%).
- Forecast: time -0.3 to -0.6 s (the 5090's -1.9% if the paired layers' attention share is similar on H100; less
  if FA3's attention is a smaller share there); loss +0 to +0.8 mnat.
- Go: rule 2 passes and the candidate is faster (Welch p < 0.01) -> record PR on #414.

## Pool 1 pulse and the FA3 profile (2026-12-06)
- First 6 legs (4 + 2): capped 29.544 s (spread 0.008 s), #414 29.674 s on this node: -0.130 s (-0.44%), loss
  -0.55 mnat (noise). The saving is about a quarter of the 5090's -1.91%: FA3 on H100 is a smaller share of the step.
  The user stopped the pool after these legs to run pool 4 and the profile; resume with `node.sh pool <24-n> <12-m>`
  (every finished log counts).
- `records/.../fa3_profile.py` (`node.sh profile`, one GPU, ~5 min): FA3 forward + backward per attention layer
  and stage at the real shapes, windows (incl. PR #371's truncated backward) and packed batches, times steps per
  stage = FA3 seconds per run; scenarios record, paired128, paired64, p128+short256/128 (layers 1, 8),
  p128+long1024; `--scenario name:paired=R,short=W,long=W` for others. Purpose: the ceiling of each further cut
  before any 5090 test. CPU tests/test_fa3_profile.py 5 (windows equal gpt.py's, shapes, steps 1049, scenarios,
  batches equal the loader's packing); suite 14/14.
