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

## Commands (Sarmata 5090; own clone or worktree, own GPU allocation, in tmux; not while another timed run shares the node)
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

## Convolution variants (user 2026-12-04: variant 2 = the convolution replaces attention, switched per layer:
all three, then two, then one; variant 3 = both)
Knobs (portable/config.py; all default off = the baseline): `RTX_PAIRED_CONV_LAYERS` (comma subset of 0,2,5),
`RTX_PAIRED_CONV_MODE` = replace (default) | add, `RTX_PAIRED_CONV_KERNEL` (default 8 taps = the token and 7 before).
- The convolution (model/attention.py causal_doc_conv): per channel, y_t = sum_{j<k} w_j * v_{t-j} over the layer's
  values (with the value embeddings on layer 2), never across a document start; then the layer's own W_O,
  output scale and residual path. New fp32 Adam parameter `paired_conv` [layers, k, 768] (lr_mul 1, wd 0,
  betas 0.9/0.99, replicated); replace starts at the mean of the last k values (taps 1/k), add starts at 0.
- replace: the layer's attention is not computed (its Q/K rows still come out of the fused QKV projection and
  get zero gradients). add: the record's attention (with RTX_PAIRED_REACH if set) plus the convolution.
- Off path: the module's math is the baseline's bit for bit (tests/test_paired_conv.py runs the baseline module
  from git and this one on the same inputs for every layer type); no new parameter when off.
- Proof line, e.g. `RTX_PAIRED_CONV layers=0,2,5 mode=replace kernel=8 init=mean doc_local=1 paired_reach=0`.
- CPU tests: tests/test_paired_conv.py (9). Suite 51/51.

Pre-registered order (seed-999 pairs, tools/paired_conv_batch.sh): replace 0,2,5 -> replace 0,5 (layer 2 keeps
attention: it carries the value embeddings and the strongest previous-token head) -> replace 0 (smallest writes)
-> add on 0,2,5 with RTX_PAIRED_REACH=128 (variant 3). Same go rule as the window points (loss <= +2 mnat, price
<= 1.2 mnat per 1%, saving >= 0.4%). Forecast: replace saves the paired layers' attention time but risks loss
(attention there is content-based; ~45% of its mass is beyond 8 tokens); add costs a little time and may gain loss.

```bash
bash tools/paired_conv_batch.sh 2>&1 | tee logs/paired-conv-batch.console.txt   # 4 pairs, ~2.5 h
grep -h "^BATCH\|PAIR_COMPLETE" logs/paired-conv-batch.console.txt
```
Never pull new commits into a checkout while a pair runs there (run_pair switches branches between arms).

## More reach knobs (user 2026-12-04: "exploit more" on top of the two candidates)
Masks only, all default off (portable/config.py; portable/attention.py paired_stage_reaches / paired_val_reach /
short_window; train_gpt_rtx.py passes the stage's reach to the training masks and the val reach to every
validation forward):
- `RTX_PAIRED_REACH_VAL`: paired reach at validation (0 = the record's 384); unset = the last stage's. Validation
  forwards are off the clock (train_gpt_rtx.py stops the timer before them), as upstream's long-window extension.
- `RTX_PAIRED_REACH_STAGES`: one paired reach per training stage (5 values), in place of RTX_PAIRED_REACH.
- `RTX_SHORT_REACH`: caps the normal short layers 1 and 8 (min(ws_short, R) tokens), training and validation.
- Proof line, e.g. `RTX_REACH paired=64,64,64,128,128 paired_val=128 short=128,384,640,640,768 short_val=768
  record_paired=64,192,320,320,384 record_short=128,384,640,640,768 yarn=record`.
- CPU tests: tests/test_paired_window.py 13 (short cap = reference mask, others unchanged; stage index follows the
  schedule; val/stage resolution; bad values; trainer wiring; smoke gate keeps the knobs). Suite 55/55.

Pre-registered (seeds 1000-1003 pairs; same go rule; compare with the REACH=64 / 128 rows at the same seeds):
| Label | Knobs | Forecast |
|---|---|---|
| paired-window-64-valwide | REACH=64, REACH_VAL=0 | time = REACH=64 (-2.46%); loss below its +1.53 if the wider val helps (worse if the layers fail to use keys they never saw) |
| paired-window-stages | REACH_STAGES=64,64,64,128,128 | 128 only in the taper and extension (~100 steps): time ~-2.3%; loss between +0.3 and +1.5 |
| short-window-384 | SHORT_REACH=384 (paired layers as the record) | time -0.4 to -1%; loss 0 to +1.5 (layers 1/8 keep 8-11% of their mass beyond 384) |

A point beats both candidates if its net (% time saved - loss/1.2) > ~1.2%.

## Results
- 2026-12-04 overnight batches: no candidate arm ran. Both baseline arms finished (baseline-for-paired-window-128
  3.29459, baseline-for-paired-conv-025 3.29533), then run_pair refused the candidate arm ("Checkout changed
  during the pair"). Cause: the batch script ran from inside the checkout; `git switch baseline` deleted it while
  bash held it open, and on NFS that leaves an untracked `.nfs*` file. Fix: the batch scripts re-run themselves
  from a /tmp copy and stop if the checkout is not clean at start. Not a model or knob failure; rerun both batches.
- 2026-12-04 rerun (commit 5680cba, seed-999 pairs; price = mnat per 1% time saved; go = loss <= +2, price <= 1.2,
  saving >= 0.4%):

  | Variant | Loss delta (mnat) | Time | Price | Verdict |
  |---|---|---|---|---|
  | REACH=128 | +0.41 | -1.40% (-11.7 s) | 0.29 | go |
  | REACH=64 | +0.73 | -2.20% (-18.5 s) | 0.33 | go |
  | conv replace 0,2,5 | +22.43 | -1.98% | 11.3 | no |
  | conv replace 0,5 | +13.67 | -1.38% | 9.9 | no |
  | conv replace 0 | +4.10 | -1.00% | 4.1 | no |
  | conv add 0,2,5 + REACH=128 | -0.38 | +1.91% | slower | no |

  Baseline arms (same seed, same code): 3.294265-3.296305 loss, 838.8-849.9 s, so one pair's loss delta is within
  ~1-2 mnat of noise. Replacing attention with the convolution costs far more loss than it saves time, even on
  layer 0 alone; adding it buys ~0.4 mnat for +1.9% time. The reach cap is the only live branch.
  NEXT (pre-registered): seeds 1000-1003 at REACH=64 and REACH=128.
- 2026-12-04 seeds 1000-1003 (mnat; time on the 5090; mean +- SE over 4 seeds):

  | Reach | Loss delta per seed | Mean loss | Mean time | Price (mnat/%) | Net (% time - loss/1.2) | Verdict |
  |---|---|---|---|---|---|---|
  | 128 | +0.36, -0.12, +0.58, +0.48 | +0.32 +- 0.15 | -1.46% (-12.5 s) | 0.22 | 1.19% | go, confirmed |
  | 64 | +1.09, +1.79, +1.25, +1.99 | +1.53 +- 0.21 | -2.46% (-21.1 s)* | 0.62 | 1.18% | go, confirmed |

  *Seed 1001's REACH=64 baseline arm took 912.9 s (others 856-864 s): a slow baseline arm, not the candidate;
  its -8.37% is left out of the time mean (the 3 other seeds agree within 0.26%). With seed 999 (5 seeds): 128
  +0.34 mnat, -1.44%; 64 +1.37 mnat, -2.39%.
  Both points pass the pre-registered rule. Their net value at the 1.2 mnat-per-1% bar is the same (~1.2%):
  going from 128 to 64 buys 1.0% more time for 1.2 mnat more loss, exactly the bar. 128 is loss-neutral within
  noise (t ~ 2); 64 has a clear loss cost that a record would have to buy back with steps.
  User 2026-12-04: both points kept as 8xH100 candidates; first look for more time on top of them.
- 2026-12-05 exploit knobs, seeds 1000-1003 (commit 6c0cd50, node antemurale; baseline arms 822-839 s, faster than
  the 856-864 s of the REACH rows above, so compare % not seconds; mean +- SE over 4 seeds):

  | Label | Loss delta per seed (mnat) | Mean loss | Mean time | Price (mnat/%) | Net | Verdict |
  |---|---|---|---|---|---|---|
  | paired-window-64-valwide | +132.7, +90.8, +111.2, +96.1 | +107.7 +- 9.4 | -1.80% (-14.9 s) | 60 | - | no |
  | paired-window-stages | +0.77, +0.81, -0.90, +0.38 | +0.27 +- 0.40 | -1.80% +- 0.23 (-15.1 s) | 0.15 | 1.58% | go, best #92 point |
  | short-window-384 | +0.22, +0.22, +1.18, +0.12 | +0.44 +- 0.25 | +0.03% +- 0.09 | - | - | no (saves nothing) |

  - Val wide: the layers trained at 64 tokens cannot use 384 at validation (+108 mnat on every seed): train and
    validation reach must match. Its time is REACH=64's minus noise (validation is off the clock).
  - Stages (64, 64, 64, 128, 128; val 128): REACH=128's loss with more of REACH=64's time; net 1.58% beats both
    candidates (~1.2%), as pre-registered. Time below the -2.3% forecast (another node; SE 0.23).
  - Short 384 on layers 1/8: stage 2 is already 384 and stages 3-5 lose only 256 of 640-768 tokens on two
    one-copy layers, so the work removed is too small to show; no-go (saving < 0.4%).
  NEXT: stages on the PR #414 port (experiment/pr-paired-window) if the user wants it; 8xH100 check of the best point.
