# Layer 0 without attention on the PR #414 port (experiment/pr-layer0-attn)

Idea (user, 2026-12-06, from the #414 8xH100 diagnostics, analysis/attn-diag-414-h100): layer 0 is the cheapest
attention layer to lose. It writes 4-7x less into the residual than the other paired layers (write RMS 3.8 vs 15.7 /
25.2) and is local (52% of its attention within 8 tokens, 82% within 64). Window cuts cannot save its time on H100:
FA3 keeps 84% of a paired layer's cost at the smallest window (per-token backward work). Removing the sublayer
removes all of it: FA3 0.499 s per run plus its QKV / output projections, rotary and SSMax work, about 0.6-0.7 s
(2.0-2.4% of #414's 29.66 s) on 8xH100 (estimate; the 5090's time share is FlexAttention's, not FA3's).

Prior evidence: on the #92 port a document-local depthwise conv in place of layer 0's attention cost +4.1 mnat for
-1.0% (seed 999, experiment/paired-window). Removal is untested; the conv may have hurt by itself.

## Change
Knob `RTX_DROP_ATTN_LAYERS` (track_1_short/portable/config.py), a comma list of attention layers; default empty =
pr-baseline bit for bit. A listed layer takes the record's no-attention path (model/gpt.py, the branch of layers 4, 6,
7, 9): residual scaling and the x0 / bigram injections stay, the MLP runs, the attention sublayer does not. Its
weights stay in the attention bank with zero gradient (the optimizer's Frobenius normalization has an eps). Allowed
0, 1, 2, 3, 5, 8 (layer 10 carries the last-layer MUDD mix). Proof line at startup:
`RTX_DROP_ATTN_LAYERS=0 attention removed on layers 0 (record attention layers 0,1,2,3,5,8,10; residual scaling,
x0/bigram injections and MLPs kept)`; the smoke gate (tests/check_rtx5090.py) keeps the knob and fails without it.

Branch from pr-baseline 69b98a8 + the pinned pair runner (12d256b). CPU tests: tests/test_pr_layer0_attn.py 7 (values
and bad values, proof line, gpt.py = pr-baseline except the branch condition, the branch body is the no-attention
path, smoke gate keeps the knob, trainer prints the line, only expected files changed). Suite 58/58.

## Pre-registered test (seeds 1000-1003, tools/run_pair.py, baseline = pr-baseline)
- Point: RTX_DROP_ATTN_LAYERS=0 only.
- Forecast: loss +1 to +4 mnat (the conv result bounds it from above if the conv itself was neutral); 5090 time
  recorded, not judged.
- Go to 8xH100 if the 4-seed mean loss <= +2.4 mnat (1.2 mnat per 1% of the ~2% H100 estimate). #414 sits only
  1.3 mnat under 3.28, so a loss above ~+1 mnat would need a few extra steps back in the H100 build (priced there).
- Stop early (user watching): two seeds both above +5 mnat.
- If it fails narrowly (+2.4 to +5): next is a local-window layer 0 (8 or 32 tokens), the case for a custom
  small-window kernel; not built.

## Result
2026-12-09, seed 1000 (ac98e2b, logs/pairs/20261209T002543Z on Sarmata): baseline 3.296034 / 708.9 s, candidate
3.307695 / 686.5 s = **+11.66 mnat**, -3.16% (-22.4 s). About 10 pair SDs of loss: far over the +2.4 go bar and the
+5 stop line after one seed; price 3.7 mnat per 1% (bar 1.2). Layer 0's attention matters much more than its small
write suggests (the #92-port conv kept part of it: +4.1). Verdict: NO; recommended stopping the remaining seeds.
