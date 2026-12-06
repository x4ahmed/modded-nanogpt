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
