# snapshot-vote: let late snapshots vote with the final model (Phase 3)

**Status (2026-12-01): CLOSED, dropped by the pre-registered rule and confirmed by the user (2026-12-01: "Yes, drop it").** Seed 999's full evaluation (261 variants, status=pass) found a best gain of 0.489 mnat (90% final + 10% final-preavg probability mixture), picked in-sample and under the 0.5 mnat drop line, so seed 1000 is not run. Every routing (f) variant was worse (+14.9 to +43.2 mnat). CPU coverage: tests/test_snapshot_vote.py 33, suite 66/66.
Branch `experiment/snapshot-vote` from `baseline` 5be1ba0, plus the pair runner (bd254c4) and the gate's
allocator fix (dc97aff), as experiment/ws-probe carries them.

## Idea (user, 2026-11-30)
The printed training loss is lowest around steps 900-960. Save weight snapshots there and later, and at
inference let them and the final model vote, or pick per token, instead of the final weights alone.
Caveat the test must face first: the printed `train_loss_per_token` (a 25-step mean) is a sampled softmax
whose candidate count changes over the run, so it is not comparable across these steps:

| steps | candidates |
| --- | --- |
| 680-963 | 14,336 |
| 964-1105 | 24,576 |
| 1106 onward | full 50,304-way softmax |

So every snapshot is first measured on the same full-vocabulary validation (variant `alone`).
Routing variant (f) added by the user the same day: route by the "nature of the sequence" each snapshot
was trained on.

## What is built
**Saving** (`RTX_SNAPSHOT_STEPS`, default empty = off; `track_1_short/portable/snapshots.py`):
- After the optimizer update of each listed step n (the weights a `step:n` validation would read):
  `logs/snapshots/<run_id>/step-<n>.snap`. At the end `final-preavg.snap` (the last iterate, right before the
  tail averages ship) and `final.snap` (the weights that produced `final_val_loss`, with that loss and the
  canonical mask). Each file: the state_dict, the n-gram table (the port's forward cache), the three rotary
  tables' frequencies and attn_scale, the forward windows, the run's settings.
- Copies go on the current CUDA stream into page-locked host buffers (two exact-size sets, cudaHostRegister),
  non_blocking; a writer thread writes the file with plain writes (GIL released). Saving only reads: later
  updates are stream-ordered after the copies. Time is recorded (`copy_ms`, `wait_ms`, `write_s`), not judged.
- Per step snapshot a CRC32 of the training inputs of its key window (steps n-25..n-1), for the key replay.
- Proof line `SNAPSHOT_STEPS run steps=... finals=final-preavg,final dir=logs/snapshots/<run_id> bytes_per_file=..
  buffers=2 key_steps=25`; one `SNAPSHOT saved step=.. bytes=.. copy_ms=.. wait_ms=.. write_s=.. file=..` per
  file; `SNAPSHOT done files=..` at the end. Unknown, duplicate or out-of-range steps fail at startup.
- `.snap` is a raw container (JSON header + aligned tensor bytes), not torch.save: torch.save holds the GIL
  through its CRC and write (seconds per 4.7 GB file, on the clock).
- Size: ~4.68 GB per file (0.62 GB model, 4.06 GB n-gram table). 9 steps + 2 finals = ~51.5 GB (48 GiB) disk,
  checked at startup; ~9.4 GB host RAM page-locked during training.

**Evaluation** (`tools/eval_snapshots.py`, one GPU, no training):
- check: `final.snap` through the record's unmodified compiled validation forward must give the run's
  `final_val_loss` to 1e-5 (0.01 mnat; was 1e-6 until the seed-999 GPU eval showed 2.6e-6 of eval nondeterminism), else the script fails. The vote path must match the record path per model to
  0.1 mnat, else it fails.
- (a) `alone`: each model on the validation (final settings: long-window extension, YaRN, full softmax,
  canonical mask); `alone-own`: with its own last training windows/rotary tables, where they differ;
  `alone-heldout`: 4.2M tokens of the last training shard, only if it starts past 2x the trained tokens
  (else skipped with the reason).
- (b) `prob`: log sum w_k p_k; final + each other model (snapshot weight 0.1-0.5) and final + all (final weight
  uniform, 0.3, 0.5, 0.7). (c) `loglin`: softmax of sum w_k log p_k, same grids. (d) `switch`: the model with
  the highest max-probability per position. (e) `soft`: softmax(beta x max-prob or beta x -entropy) weights,
  beta 1, 3, 10, 30.
- (f) `route`: key per step snapshot = the mean (and 8 spherical k-means centroids) of its final normed hidden
  state over the training tokens of its last 25 steps (the tokens of the `step:n` train-loss line), with its
  own settings, from a replay of the training loader checked against the trainer's CRC (computed offline: the
  compiled training graph is not touched). Per validation position: cosine of the final model's hidden state
  (context only) to each key; mixture softmax(tau x sim) over the step snapshots; fallback to the final model
  when the best similarity is below a threshold or the top two are within eps. Grid: tau 10, 30, 100;
  threshold = the 0 / 25 / 50% quantile of the best similarity; eps = the 0 / 10 / 25% quantile of the
  top-two gap. Reports the fraction routed to each snapshot and the fallback fraction.
- `SNAPRANK`: per step snapshot and matrix type (qk, v, o, mlp_fc, mlp_proj, lm_head, embed, value_embeds,
  ngram_table): |W - W_final| / |W_final| and the share of the difference's Frobenius energy in its top 16 /
  64 / 128 singular values (for the later compression question).
- Output: `SNAPVOTE variant=.. models=.. val_loss=.. delta_vs_final_mnat=..` per variant (mnat, negative =
  better; votes against the vote path's final, `alone` against the record path's), one `SNAPVOTE best` per
  family, `SNAPVOTE summary ...` and `SNAPVOTE status=pass`.
- No variant reads the target to choose. Leakage tests: each combined distribution sums to 1 over the
  vocabulary (a target-reading oracle sums to more), and the tool's choosers get context-only arguments.

## Commands (Sarmata 5090, inside the allocation, in tmux)
Smoke (gate + a short end-to-end eval; ~14 GB disk, delete afterwards):
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/snapshot-vote && git pull --ff-only
RTX_SNAPSHOT_STEPS=1 python -u tests/check_rtx5090.py --seed 999 2>&1 | tee logs/smoke-snapshot-vote.console.txt
SMOKE=$(grep -oP 'SNAPSHOT_STEPS run .* dir=\K\S+' logs/smoke-snapshot-vote.console.txt | tail -1)
python -u tools/eval_snapshots.py "$SMOKE" --heldout-tokens 0 2>&1 | tee logs/eval-snapshots-smoke.console.txt
grep -E "RTX5090_CHECK|SNAPSHOT|final_reproduces|check vote_path|SNAPKEY|SNAPVOTE status" logs/smoke-snapshot-vote.console.txt logs/eval-snapshots-smoke.console.txt
rm -r "$SMOKE"
```
Pass: `RTX5090_CHECK status=pass`, the proof line, `SNAPSHOT done files=3`; `SNAPVOTE check final_reproduces
status=pass`, three `check vote_path` lines, `SNAPKEY ... status=pass`, `SNAPVOTE status=pass`.

Training run (plain single run, seed 999, frozen settings; ~51.5 GB free disk in logs/snapshots):
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git switch experiment/snapshot-vote && git pull --ff-only
TRAIN_SEED=999 RTX_MICROBATCH_TOKENS=16384 RTX_NGRAM_DIVISOR=32 RTX_VAL_SEQ_LEN=65536 RTX_EVAL_CE_SLAB_ROWS=4096 RTX_WARMUP_MICROBATCHES=2 RTX_MIN_HEADROOM_GIB=1.5 RTX_WANDB_UPLOAD=0 RTX_SNAPSHOT_STEPS=900,925,950,960,1000,1050,1100,1150,1180 bash run_rtx.sh 2>&1 | tee logs/snapshot-vote-seed-999.console.txt
```
Evaluation:
```bash
RUN=$(grep -oP 'SNAPSHOT_STEPS run .* dir=\K\S+' logs/snapshot-vote-seed-999.console.txt | tail -1)
python -u tools/eval_snapshots.py "$RUN" 2>&1 | tee logs/eval-snapshots-seed-999.console.txt
grep -E "final_reproduces|variant=alone|SNAPVOTE (best|summary|status)|SNAPKEY|SNAPRANK" logs/eval-snapshots-seed-999.console.txt
```
`--models final,step-900,...` limits the set; `--settings own` runs the votes with each model's own windows.

## Rule (APPROVED by the user 2026-11-30, before any GPU run; loss only, no time)
- Seed 999 picks the variant (one of b-f) and its settings: the best `SNAPVOTE` line by val loss.
- Seed 1000 confirms them fixed: a new training run with the same snapshot steps, then the same variant at
  the same grid point (`delta_vs_final_mnat` of that one line).
- Go to a timed build if the gain is >= 1.0 mnat (delta <= -1.0) on both seeds.
- Drop it if the gain is under 0.5 mnat; anything between, the user decides.
- (f) `route` competes under the same rule as b-e.
- Note: seed 999's pick is in-sample (the grid is chosen on the same tokens); only seed 1000 is a clean test.

## Partial GPU result (2026-11-30, seed 999; superseded by the full result below)

Source: user-pasted, filtered `logs/eval-snapshots-seed-999.console.txt` and
`logs/snapshot-vote-seed-999.console.txt`; not a full raw-log audit. Run
`41067c14-d23b-4fe5-b0f3-eab63419b1fc`; the GPU run commit was not printed (local evaluator HEAD at
review: `5ebac39`). Training completed with final loss 3.295754194 and recorded time 910.195 s.
All 11 snapshots were saved: 51,735,166,976 bytes. No fresh baseline timing pair is supplied, so no
speed comparison is established. Saving reported 3.6541 s copying, 60.6127 s waiting, and 499.3 s
writer time; asynchronous writer time is not additive training overhead.

| Evaluation | Validation loss | Delta vs same-run final (mnat) |
| --- | --- | --- |
| Final, record validation path | 3.295752 | 0.000 |
| Final-preavg alone | 3.315009 | +19.258 |
| Step-1180 alone | 3.314145 | +18.394 |
| 90% final + 10% final-preavg, probability mixture | 3.295265 | -0.489 |
| 90% final + 10% step-1180, probability mixture | 3.295304 | -0.450 |
| 90% final + 10% step-1150, probability mixture | 3.295448 | -0.306 |

Standalone deltas use the record path; mixture deltas use the same run's final vote path
(printed 3.295755). Deltas above are copied from the higher-precision evaluation, not recomputed
from rounded losses. Final reproduction passed (absolute difference 2.623e-6, tolerance 1e-5),
all 11 vote-path checks passed (largest difference 0.0030 mnat), and all nine replay CRCs matched.

- Steps 900-960 alone were worse by 162.946-191.759 mnat on full-vocabulary validation. Their lower
  printed training losses do not establish better checkpoints; sampled candidate counts differ.
- The printed all-model mixtures were worse by 6.073-26.326 mnat. The best completed mixture's
  0.489 mnat gain is below 0.5 and below the 1.0 mnat go threshold; it is a seed-999 grid selection,
  not an independently confirmed gain. No multi-seed SD or SE is available.
- Evaluation stopped with `AssertionError: tensor([0.7000, 0.0300, ...])` at the all-model final-weight
  0.7 setting. The remaining all-model switch/soft votes and all context-routing results were not
  reported; there is no `SNAPVOTE best`, `summary`, or final `status=pass`. The whole-idea decision
  remains pending, including the routing variant.
- Done: the evaluator was fixed (1555b39) and rerun from the same snapshots; see the full result below.

## Full seed-999 result (2026-12-01, seed 999, code 735d459, eval 1555b39)

Question: does any vote or routing of the late snapshots beat the final weights by >= 1.0 mnat?
Run: the Training command above (seed 999, Sarmata 5090), run `41067c14-d23b-4fe5-b0f3-eab63419b1fc`, then the
Evaluation command above rerun at 1555b39 (after 5ebac39: reproduce tolerance 1e-5) into
`logs/eval-snapshots-seed-999-v2.console.txt` (the crashed first pass is the v1 log).

- Training: `final_val_loss` 3.295754; 910 s. Single run, no fresh baseline pair, so time is recorded, not judged.
  Snapshot writes stalled training 60.6 s in total (wait_ms 29.9 s at step 960, 27.6 s at final-preavg).
- Evaluation: 261 variants, `SNAPVOTE status=pass`, 1,910 s. Final reproduced as 3.2957516 (diff 2.6e-6 < 1e-5).

### Result (2026-12-01, seed 999, 735d459 + 1555b39)

Each model alone, validation loss change vs final (mnat; the held-out train slice agrees within ~1 mnat for every one):

| Model | Change vs final (mnat) |
| --- | --- |
| step-900 | +191.8 |
| step-925 | +186.3 |
| step-950 | +162.9 |
| step-960 | +166.9 |
| step-1000 | +105.9 |
| step-1050 | +81.7 |
| step-1100 | +60.7 |
| step-1150 | +24.5 |
| step-1180 | +18.4 |
| final-preavg | +19.3 |

Best variant per family (mnat, negative = better; picked in-sample from 261 variants):

| Family | Best variant | Change vs final (mnat) |
| --- | --- | --- |
| prob | final + final-preavg, w=0.1 | -0.489 |
| loglin | final + final-preavg, w=0.1 | -0.307 |
| switch:maxp | final + step-1180 | +9.67 |
| soft | maxp beta=1, final + step-1180 | +2.73 |
| route (f) | mean keys, tau=10, thr_q=0.5, eps_q=0.25, fallback 63% | +14.9 |

- Verdict by the rule: best gain 0.489 mnat < 0.5 drop line, so DROPPED, confirmed by the user 2026-12-01; seed 1000
  is not run. n=1, no SD; the 0.489 is an in-sample best of 261, so the clean gain is likely smaller. Training noise
  between same-seed runs is ~1 mnat; only a second seed would measure how much of 0.489 survives it.
- Routing (f): all 54 variants worse, +14.9 to +43.2. Loss improves steadily as fallback to final rises (0% fallback
  +42, 63% +15). Routing did spread: with no fallback, step-960 got 23% and step-1180 22% of positions under mean keys;
  k-means keys spread evenly at 4-16%. The fingerprints differ, but they route to weaker models.
- Other pairs: step-1150 w=0.1 -0.31, step-1180 w=0.1 -0.45; every pair with steps 900-1100 is worse at every weight;
  all-model mixes +6.1 to +26.3. The best prob weight is the grid's smallest (0.1).
- SNAPRANK, snapshot - final: rank 64 keeps 17-28% of the energy (qk 60%); rank 128 keeps 31-49% (qk 89%).
- Likely reason: mid-run weights are far worse (LR still high, before the cooldown). The record's tail averaging already
  takes the small ensembling gain late weights offer: final vs final-preavg is that averaging, and mixing them adds
  only 0.49. Confidence and fingerprint choices send tokens to weaker models. The low printed train loss near step 950
  came from the sampled-softmax candidate count (14,336 until step 963, 24,576, then full softmax from 1106), not from
  better weights.
