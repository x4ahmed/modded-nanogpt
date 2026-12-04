# Paired-layer reach cap (experiment/paired-window)

Idea (user, 2026-12-04; Phase 3 P7, option A of the attention-roles line): the attention layers have different
roles, so give them different mechanisms. First and cheapest step: the paired-head layers 0, 2, 5 are local, so
cap their reach and save their attention time.

Evidence (docs/attn-diag.md on analysis/attn-diag, seed-999 model 3fd92749): on layers 0/2/5, 85-89% of the
attention mass is within 64 tokens, ~10% at 64-255 and ~2% beyond 256 (their record reach at the final
validation is 384 tokens). Layers 1 and 8 (also short window) reach further (11-14% beyond 256) and stay as they are.

## Change
Knob `RTX_PAIRED_REACH` (portable/config.py): 0 (default) = the baseline's masks bit for bit; R > 0 (a multiple
of 64) caps the paired layers' mask window at min(ws_short, 2R) doubled positions = R tokens, in every training
stage and the final validation. Masks only (portable/attention.py paired_window / build_window_masks): the
rotary tables (YaRN), attn_scale, bm_size, the window schedule, the other layers' masks, the model and the data
are the baseline's. Proof line at startup, e.g.
`RTX_PAIRED_REACH=128 paired_reach stages=64,128,128,128,128 val=128 record=64,192,320,320,384 layers=paired yarn=record`.

Branch from baseline 5be1ba0 + the pair runner (1ff4085, 49f96ed = 5b90ada, aed729d cherry-picked).
CPU tests: tests/test_paired_window.py (9: reach 0 = baseline bit for bit over every stage window; capped paired
mask = reference "same document, causal, q - k <= min(ws_short, 2R)"; other masks unchanged; no leak; proof line;
bad values fail; smoke gate keeps the knob; model/schedule/data files untouched). Suite 42/42.

## Pre-registered test (seed 999 pairs, tools/run_pair.py)
- Points: R = 128 (lost mass ~5%) and R = 64 (lost mass ~11-15%). Stage reach R=128: 64,128,128,128,128 vs record
  64,192,320,320,384; R=64: 64 everywhere.
- Forecast: loss R=128 0 to +1 mnat, R=64 +1 to +3 mnat. Time: not forecast (the paired layers' share of the
  5090 step is unmeasured; their masked blocks roughly halve at R=128 in stages 2-4); the pair measures it.
- Go to seeds 1000-1003 at a point if: loss <= +2 mnat AND price <= 1.2 mnat per 1% time saved AND time saving
  >= 0.4% (about 2 pair SD). Otherwise report; the user decides.

## Commands (Sarmata 5090; own worktree, own GPU allocation, in tmux; not while another timed run shares the node)
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin
git worktree add --track -b experiment/paired-window ~/speed-run/modded-nanogpt-paired-window origin/experiment/paired-window
cd ~/speed-run/modded-nanogpt-paired-window && ln -s ~/speed-run/modded-nanogpt/data/fineweb10B data/fineweb10B && mkdir -p logs
RTX_PAIRED_REACH=128 python -u tests/check_rtx5090.py --seed 999 2>&1 | tee logs/smoke-paired-window-128.console.txt
grep -E "RTX5090_CHECK|RTX_PAIRED_REACH" logs/smoke-paired-window-128.console.txt
python -u tools/run_pair.py --seeds 999 --label paired-window-128 --candidate-env RTX_PAIRED_REACH=128 2>&1 | tee logs/pair-paired-window-128.console.txt
python -u tools/run_pair.py --seeds 999 --label paired-window-64 --candidate-env RTX_PAIRED_REACH=64 2>&1 | tee logs/pair-paired-window-64.console.txt
grep -h "PAIR_COMPLETE" logs/pair-paired-window-*.console.txt
```
Smoke passes with `RTX5090_CHECK status=pass` and the proof line above.

Overnight, the same in one script (stops at the first failure): `bash tools/paired_window_batch.sh 2>&1 | tee logs/paired-window-batch.console.txt`.

## Results
Not run yet.
