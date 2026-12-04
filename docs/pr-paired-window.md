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
Not run yet.
