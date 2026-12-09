# Attention diagnostics on PR #414, 8xH100 (branch analysis/attn-diag-414-h100)

**Status (2026-12-06):** built, CPU-tested (22/22 incl. the kit's earlier tests), not yet run on a GPU. Analysis only:
no PR. From experiment/paired-window-h100 a9d5489 (PR #414 + PAIRED_REACH). User 2026-12-06: "open the best PR
against #92 now; get as much info diagnostics as possible against #414 to adapt to it and re-test later".

## What it measures
1. **FA3 time map** (`records/.../2026-12-06_PairedWindow128On414/fa3_profile.py`): FA3 forward and forward+backward
   ms per attention layer and stage at #414's shapes, windows (incl. PR #371's truncated backward) and packed batches,
   times steps per stage. Scenarios: record, paired 128 / 64, the 64-then-128 schedule (`paired=64/64/64/128/128`),
   paired 128 + layers 1/8 at 256 / 128, paired 128 + long layers at 1024. Sweep: every group (paired, layers 1/8, long)
   at every window up to the record's, per stage, so any later cap can be priced offline. `FA3_PROFILE_JSON` line.
2. **Attention map per layer and stage** (`track_1_short/attn_diag.py`, `ATTN_DIAG=1`): validations at the last step
   of stages 1-4 and the final one; before each, one eager forward of the first validation batch records every FA3
   call's exact inputs (q/k after norm, rotary and fused SSMax; v; cu_seqlens; window; scale) and recomputes the
   softmax of 4096 sampled queries per rank (32k per layer). Per layer and head: mass by token distance (0, 1, 2-3,
   4-7, ..., 64-95, 96-127, 128-191, ..., 1664+), mass at distance >= 32/64/96/128/192/256/384/640/1024 (what each cap
   would cut), entropy, effective keys, top-1, mean distance, visible keys, mass on the other copy (paired), write RMS,
   and the recompute error against FA3's output. Table in the log, `ATTN_DIAG_JSON` lines with everything.
3. Two diagnostic runs: PAIRED_REACH=0 (#414's windows: what the layers use) and 128 (how the capped model adapts:
   does mass pile up at the edge?). Their val losses at each stage end come with it.

## Run
`node.sh diag` (inside the #414 image): profile, then the two runs; outputs in the kit's `diag/` folder
(fa3_profile.txt, attn_reach0_<run>.txt, attn_reach128_<run>.txt). About 25-30 min on the node. The diagnostic runs'
times are not comparable (extra validations and the recorder run off the clock but change the machine state).

## Tests
tests/test_attn_diag_414.py 7 (recompute = reference attention on plain and paired layers, window 0, recorder swap and
restore, rank sum, stage-end steps, train_gpt wiring), tests/test_fa3_profile.py 6 (+ per-stage scenarios, sweep).

## Results (Nebius 8xH100, 2026-12-06; logs ../h100-logs/attn-diag-414, complete)

### FA3 time (fa3_profile.txt)
- FA3 is 3.705 s per GPU = 12.5% of #414's 29.66 s. Paired layers 0/2/5: 0.499 s each (1.50 s); short 1/8: 0.424
  each; long 3/10: 0.679 each.
- Predicted saving vs #414 (s per run): paired 128 0.115 (pool 1 measured 0.131, so the profile is ~12% low);
  schedule 64/128 0.227; paired 64 0.240; + short 256 +0.038; + short 128 +0.085; long 1024 +0.046.
- Floor: at the smallest window the paired layers still cost 84% of their #414 time (stage 3: 0.530 vs 0.672 ms
  fwd+bwd). The backward is ~80% of it (stage 3 window 128: fwd 0.110, bwd 0.420 ms) and barely shrinks with the
  window: #414's truncated backward (PR #371: 256 in stage 2, 384 in stage 3) already took the window-dependent part.
  The extension stage costs the same at any window. Most paired-layer FA3 time is per-token work, not window work.
- Ceiling for any paired-window change on #414: ~0.24-0.27 s (0.8-0.9%).

### Where attention lands (#414 windows, final validation; table per stage in the logs)
| Layer | within 64 | >=128 | >=256 | >=640 | write RMS |
| --- | --- | --- | --- | --- | --- |
| 0 paired | 0.82 | 0.10 | 0.03 | 0 | 3.8 |
| 2 paired | 0.92 | 0.04 | 0.02 | 0 | 15.7 |
| 5 paired | 0.88 | 0.06 | 0.02 | 0 | 25.2 |
| 1 short | 0.78 | 0.16 | 0.10 | 0.02 | 12.4 |
| 8 short | 0.73 | 0.18 | 0.09 | 0.02 | 13.5 |
| 3 long | 0.55 | 0.34 | 0.24 | 0.12 | 16.3 |
| 10 long | 0.38 | 0.46 | 0.31 | 0.15 | 14.3 |
- Same picture as the #92 port (paired 85-89% within 64). Layer 0 is the least local paired layer and writes 4-7x
  less than the others; layers 2 and 5 are the most local.
- Paired layers use both copies equally (cross-copy mass 0.51-0.54).
- Stage 1: paired layers already reach only 64 (100% within 64).
- Recompute error 2e-3 relative (bf16) at every point.

### How the model adapts to reach 128 (attn_reach128 vs attn_reach0)
- Paired layers get more local: within 64 rises to 0.89 / 0.96 / 0.94 (layers 0 / 2 / 5); the edge bucket (>= 128 tokens) holds <= 0.1%, so
  nothing piles up at the edge.
- Layers 1 and 8 take over mid-range context: mass >= 128 rises 0.16 -> 0.20 (both). Layer 3 turns more local
  (within 8: 0.32 -> 0.42; >= 64: 0.45 -> 0.37). Layer 10 is unchanged.
- So cutting layers 1/8 together with the paired layers would remove the context they now carry.
- Single diagnostic runs: val 3.2781 (reach 0) / 3.2764 (reach 128); times not comparable (reach 0 ran first, cold).

### Step time and loss by stage (2026-12-09, from the diag and pool-1 logs)
| Stage | Steps | Tokens/rank | ms/step | s per run | share | Val at stage end (reach 128 run) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 280 | 16,384 | 15.2 | 4.3 | 15% | 4.460 |
| 2 | 315 | 32,768 | 25.9 | 8.2 | 28% | 3.693 |
| 3 | 375 | 49,152 | 38.4 | 14.4 | 49% | 3.332 |
| taper | 59 | 40,960 | 36.6-38.3 | 2.3 | 8% | 3.294 |
| extension | 20 | 16,384 | ~21.5 | 0.45 | 2% | 3.276 (final) |
- A line through stages 1-3 gives ~0.65-0.71 us per token plus ~3.6-4.5 ms per step that does not depend on the
  batch (optimizer, unhidden communication, launches): ~4 s of the run, ~14%. Fewer, larger steps amortize it.
- The taper costs as much per step as stage 3 with 17% fewer tokens (~0.94 vs 0.78 us/token, ~0.3 s): not attention
  (FA3 per call is cheaper there); likely its full-vocabulary loss head.
- The copy pointer (CPLM) is worth 87 mnat at the final validation (lm_nll 3.363 vs nll 3.276; copy share 6.3%).
- The last 21 steps (extension) take 17 mnat in 0.45 s; the end of the schedule is very loss-sensitive.
