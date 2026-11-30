# Agent handoff

## Working rules
- Keep replies short and outcome first. Never omit failed checks or material limits.
- Preserve the RTX adaptation and unrelated user changes. Do not restore old v1 plans.
- User permits commits and pushes; push right after every commit, without asking (2026-11-28). Never force-push or move the frozen baseline. This file (main checkout) is the only live AGENTS.md; the copies in experiment worktrees (../modded-nanogpt-<idea>) go stale by design, idea details live in docs/<idea>.md.
- Every experiment branches directly from baseline; never stack or merge experiments.
- PHASE 2 RULE (user, 2026-11-08): every experiment runs as a pair with a fresh baseline run: same
  seed, GPU allocation, environment, data and validation settings. Compare loss AND time only within
  that pair (tools/run_pair.py). Historical results alone are never the control.
- Start with seed 999; expand to paired seeds 1000-1003 only if loss beats its paired baseline by > 0.002.
- Never SSH/scp to the cluster. The user executes cluster commands and shares output.
- CPU checks are not GPU validation. No speed/quality claim without full-run evidence.
- Whether to continue or close an idea is the user's decision; report results, do not declare stops.
- Update this file after every change/result/decision. Replace stale text; keep under 100 lines.
  Put protocols in docs/ and tests/, large results in logs/.

## Repository and goal
- Goal: reduce training time at matched validation quality on RTX 5090, with a plausible transfer
  path to 8xH100. Actual multi-GPU validation remains necessary.
- Frozen baseline: 5be1ba0ca09293a007997cdce51c036bca3e89ae (branch baseline).
- Phase 2 idea 2 (closed): experiment/vocab-prune (portable/vocab_prune.py, RTX_VOCAB_PRUNE_*; tools/token_census.py).
- CURRENT FOCUS (user, 2026-11-30: "we will 100% focus on the new idea"): PHASE 3 snapshot-vote, branch experiment/snapshot-vote from baseline (+ c45d560 pair runner, caa2d7c gate fix), worktree ../modded-nanogpt-snapshot-vote; built 735d459, rule approved, see P4 below. Idea: save weight snapshots at steps 900-1180, each with a fingerprint of the text it trained on; at inference the snapshots and the final model vote, or the snapshot whose fingerprint is closest to the context gets the majority; a tie or a weak match falls back to the final weights. Evaluated offline on the same full-vocab validation.
- mHC LINE DROPPED (user, 2026-11-30: "drop the mHC idea and its subsequent completely"): no more runs or builds on any of it. P1 resid-groups (killed by its rule: seeds 1000-1002 mean -0.41 +/- 1.36 mnat SD / +1.00%); P2 hc-streams n=4 (parked: seeds 999/1000 -6.150 +/- 0.263 mnat / +54.11%; compiled touch floor 8.14% > 2.6%), its ablations hc-streams-2 (-2.576 / +29.08%) and hc-streams-4-l6 (-3.363 / +37.74%), stage 0 / stage A fast P2, the unbuilt low-rank probe hc-streams-4-r64; P2b hc-delta (n=2 layers 0-6 -1.085 / +4.615%; n=4 all -1.166 / +12.325%); P2c mudd-mid (-1.300 / +2.073%; lean round mudd-mid-c3 never run). Seed 999 unless stated. Branches, worktrees, logs and docs kept as they are, nothing deleted; history in docs/resid-groups.md, docs/hc-streams.md, docs/hc-delta.md, docs/mudd-mid.md on each branch.
- PHASE 3 P3 ws-probe, window ceiling probe (CLOSED 2026-11-30; gate for the chunk-summary stream; user approved 2026-11-30): branch experiment/ws-probe from baseline (+ bd254c4 pair runner, dc97aff gate fix), code 67e0598, worktree ../modded-nanogpt-ws-probe, docs/ws-probe.md. Knob RTX_WS_PROBE = off (the baseline's masks bit for bit) | long (short + paired masks reach ws_long) | cap (all 7 attention layers reach 2560, paired 5120 in doubled positions); every stage and the final validation; masks only (YaRN, schedule, data untouched, tested). CPU tests/test_ws_probe.py 16, suite 49/49; smoke passed (user). STAGE P DONE 2026-11-30 (Sarmata 5090, 67e0598, label ws-probe-cap, seed 999, logs/pairs/20261130T185026Z): 3.295146 / 843.819 s -> 3.296769 / 909.274 s = +1.623 mnat (WORSE) / +65.5 s (+7.757%, recorded, not judged); researcher's estimate -1 to -3. CHUNK-SUMMARY IDEA CLOSED BY THE PRE-REGISTERED RULE (gain < 3 mnat or worse closes; AGENTS 3afe095); Stages S and B do not run. n=1, ~1-2 paired SD from 0: "no gain" is robust, "hurts" is weak. Likely reason: long layers 3/10 already reach 1664 in training and 2560 at validation, only 2.2% of tokens sit beyond 2560, the eval sweep found wider windows hurt and upstream tuned them (#71, #131): the record already gets what far context is worth here; long reach on short layers costs locality or bias. Pair-log proof line not pasted (smoke had it).
- PHASE 3 P4 snapshot-vote (user idea 2026-11-30; seed-999 training complete, GPU evaluation PARTIAL): branch experiment/snapshot-vote from baseline (+ bd254c4, dc97aff), code 735d459, worktree ../modded-nanogpt-snapshot-vote, docs/snapshot-vote.md. Knob RTX_SNAPSHOT_STEPS = empty (off; trainer = baseline statement for statement, AST-tested) | comma steps (spec 900,925,950,960,1000,1050,1100,1150,1180): after step n's update saves logs/snapshots/<run_id>/step-<n>.snap, plus final-preavg.snap (before tail averaging) and final.snap (weights of final_val_loss); ~4.68 GB each (n-gram table 4.06), ~51.5 GB per run, ~9.4 GB pinned host RAM; proof line `SNAPSHOT_STEPS run steps=...`, then `SNAPSHOT saved step=.. bytes=..` and `SNAPSHOT done files=..`; the gate keeps the knob. Offline tools/eval_snapshots.py: final.snap must reproduce final_val_loss to 1e-5 (5ebac39; seed-999 GPU eval was off by 2.6e-6 = 0.0026 mnat, failed the old 1e-6); (a) alone / alone-own / alone-heldout, (b) prob, (c) log-linear, (d) max-prob switch, (e) soft max-prob/-entropy vote, (f) route by cosine of the final hidden state to keys (mean + 8 k-means centroids of each snapshot's last-25-step hidden states, loader replay CRC-checked) with final fallback; SNAPRANK low-rank energy r16/64/128 per matrix type. CPU tests/test_snapshot_vote.py 33 (incl. label-leakage), suite 66/66. PARTIAL RESULT (2026-11-30, user-pasted filtered output; run 41067c14-d23b-4fe5-b0f3-eab63419b1fc, GPU commit not shown): final 3.295754194 / 910.195 s; 11 snapshots saved (51,735,166,976 bytes), no paired timing comparison. Reproduction, all 11 vote-path checks and 9 replay CRCs pass. Best printed vote: 90% final + 10% final-preavg probability mixture, 3.295265 (-0.489 mnat vs same-run final vote path); final + 10% step-1180 -0.450. Steps 900-960 alone +162.946 to +191.759 mnat; preavg alone +19.258; printed all-model mixtures +6.073 to +26.326. Evaluation crashed on the all-model 0.7 weight assertion before remaining all-model votes and all routing results; no best/summary/status=pass. Decision pending complete evaluation; correct the evaluator and rerun from existing snapshots, no retraining needed. Rule APPROVED by the user 2026-11-30 before any run: seed 999 picks the variant, seed 1000 confirms it fixed; Go to a timed build if gain >= 1.0 mnat on both, drop if < 0.5. SEED-999 EVAL (2026-11-30, partial: crashed at the all-models w_final=0.7 vote on a float32 weight-sum assert, fixed 1555b39; route (f) not yet reported): alone vs final: step-950 +163 mnat, step-900 +192, step-1180 +18, final-preavg +19 (held-out train slice agrees); best vote prob final+final-preavg w=0.1 -0.49, final+step-1180 w=0.1 -0.45 (in-sample); every switch/soft vote and every mid-run pair is worse; low-rank deltas keep 17-28% energy at r64 (qk 60%). Eval must be rerun for (f).
- 8xH100 CANDIDATE (2026-11-15): branch experiment/vocab-prune-h100 (7b6d63c), from the upstream record 4ea6b93 (= upstream master; LOCAL master ecbb586 is stale, July), worktree ../modded-nanogpt-h100. Row 22 as a chunked loss: steps 965-1106, each rank's 49,152-row loss in 3 chunks of 16,384, sets 6,144 exact + 2,048 weighted tail, host-built (track_1_short/stratified_softmax.py). 13 CPU tests pass. 8xH100 POOL COMPLETE (2026-11-16, Nebius, driver 580.173, 18 candidate + 9 same-node record runs, interleaved, none dropped): candidate 39.702 +/- 0.042 s, val 3.27670 +/- 0.00114; record 40.235 +/- 0.017 s, val 3.27608 +/- 0.00136. Saving 0.533 s (1.32%, Welch p=1e-25), loss +0.62 millinat (SE ~0.5; +0.95 on the first 10+5), rule 2 p=3.5e-10 PASS. Smoke run (3.2757 / 39.748 s) not in the pool. Logs committed in the record folder (branch at c9384a8) and in ../h100-logs. RECORD PR OPEN: KellerJordan/modded-nanogpt#403 (opened 2026-11-16, head 8cc2da9; title "Track 1: Stratified sampled Softmax on the widest steps (-0.53s, -1.32% same hardware, n=18)"); branch with the write-up, diagram (stratified_softmax.png, figure.py) and logs in this_pr/ + baseline/ (upstream's layout); PR title and body in docs/h100-pr-body.md; upstream (GitHub API, 2026-11-16): nothing merged since #92; ~20 Track 1 PRs open on it (#379 -4.57 s, #391 34.86 s, #393 31.29 s, #397 30.67 s; #371 row-sampled lm_head gradient -0.76 s is the nearest idea, not the same); #372 was closed by its author (older base, sampled softmax beat it); ours not tested stacked on any; no gh CLI here, the user opens it on GitHub against KellerJordan/modded-nanogpt master. Node = Nebius 8xH100 VM (preemptible). Everything in-container goes through records/.../node.sh smoke | pool N M (stack+driver check, data, offline kernel cache, gpu_check.py kernel self-check); docker run needs --ipc=host and the PARENT dir mounted. Run guide, pool script, statistics, rules check: records/track_1_short/2026-11-15_StratifiedSoftmaxTail/. Do not push to the PR branch without the user's go. #404 (caraxesml, on open #397) had listed #403 ported onto #397 (-0.29 s, +2.5 mnat); after our comment the author (2026-11-21) said n=2 vs #397's 16, within noise, and removed it; their port skipped #371's sampled-dW path and kernel tests (biased normalizer possible); patch offered, logs gone (docs/vocab-prune.md). UPSTREAM 2026-11-23: newest open #406/#407 (atveit, 29.902 s, n=12) stack on #404; their code has no stratified tail (uniform-stride negatives, unweighted, <copy> forced in); widest P=24576 now on steps 848-973 (126 steps); #371 sampled dW (GROUP=4) included. #403 untested on #407.
- Entry: run_rtx.sh -> train_gpt_rtx.py; shared architecture: track_1_short/. Cluster checkout: ~/speed-run/modded-nanogpt; training venv: ~/venvs/nanogpt.
- Training commands require one allocated RTX 5090; no concurrent training on that GPU. User (2026-11-14): run all experiments in this mode: a tmux session on the allocated GPU node, script started with bash ... | tee <log>. Detach only; closing the terminal that holds the allocation kills the job (16309). Unattended runs: sbatch.
- Local CPU tests: C:/Users/Ahmed/anaconda3/python.exe (torch 2.8 with CUDA, sees a laptop RTX 3050, no triton: eager GPU only, no compile); plain `python` is not on PATH.

## This idea: vocabulary pruning (docs/vocab-prune.md; Notion 2026-11-05: drop unneeded tokens)
- The record already prunes: sampled softmax (record #360) trains steps 0-1106 over 10,240-24,576
  candidates (all microbatch targets + uniform stride negatives), not 50,304 ids; validation masks ids
  the tokenizer cannot emit after the previous token (canonical mask, #350). Validation forward is
  off the clock.
- Out of scope: retokenizing (changes the metric); choosing ids from validation counts (peeking).
  A removed id must keep finite probability: a validation token on it costs ~80 nats under -60 masking.
- CENSUS DONE 2026-11-10 (cluster logs/token-census/20261110T214058Z; tools/token_census.py replays
  the exact 328,663,040 training targets, CPU only): 49,989 of 50,257 ids occur; 268 never (mostly
  invalid-UTF-8 byte and control-char tokens), 1 validation token on them. Train counts < 10 / 100 /
  1000: 587 / 2,337 / 26,841 ids; validation hits 68 / 3,580 / 421,761. 99% coverage: 36,968 ids.
- EXACT MODE (mass 0, default): only never-seen ids leave, on steps 1107-1193. Never run; effect below noise.
- RANKED SWEEP (RTX_VOCAB_PRUNE_MASS=m: microbatch targets + most frequent ids so far, GPU-built, width
  min(record, ids covering 1-m), floor 6,144). RESULT 2026-11-11, seed-999 pairs at 74cf685 (loss / time):
  m=0.15 +0.5885 / -8.46%; 0.10 +0.5973 / -5.36%; 0.05 +0.5498 / -3.34%; 0.01 +0.3577 / -1.70%. Loss wrecked:
  ids outside the set are never negatives. ~10 s of the gain is GPU-side set building (port-only; user: none).
- STRATIFIED FIX (user, 2026-11-11): RTX_VOCAB_PRUNE_TAIL=t with a mass. RESULTS t=1024, seed-999 pairs
  at 2bf3d65 (loss / time): m=0.20 +0.0386 / -7.95%; 0.15 +0.0340 / -6.79%; 0.10 +0.0240 / -5.40%.
  All 12-19x the bar; ~0.005 loss per 1% time. EXACT END (RTX_VOCAB_PRUNE_EXACT_END=1, full softmax on
  1107-1193, 2411e4a): m=0.20 t=1024 +0.0238 / -6.24% (38% of the gap gone; rest is steps 0-1106).
  Exact end + t=2048 (width 8,192): +0.0093 / -4.60% (candidate 795.3 s ~ t=1024's; baseline drifted).
  Tail only m=0.20 t=4096: +0.0123 / +0.94% (one ~54 s spike in steps 926-950; user assumes node
  interference, so ~-5.5%). Exact end + t=4096: +0.0083 / -3.27%, only 0.001 better than t=2048: a
  ~+0.008 floor remains. STAGE GATE (RTX_VOCAB_PRUNE_FROM_STEP / _UNTIL_STEP: prune only from <= step < until,
  the record elsewhere), xe t=2048: 681-1106 +0.0035 / -3.89%; 965-1106 +0.0015 / -1.92%; 681-964 +0.0016 /
  -1.64% (each block alone inside the bar; they add up). Steps 0-680 stay the record (~0.006 for ~6 s).
  PER-STAGE MASS (RTX_VOCAB_PRUNE_SWITCH=step:mass:tail, 146e59f): from 681 + switch 965:0.10:2048 (width 13,184)
  = +0.0033 / -2.99%: no better than 8,192 everywhere, 7.6 s lost; exact-part width is not the lever.
  TAIL POWER (RTX_VOCAB_PRUNE_TAIL_POWER=b: tail weight (rest/t)^b, 5607f34): b=0.5 from 681 = +0.0065 / -3.51%,
  worse than b=1 (+0.0035 = BEST two-block): keep the unbiased weight. TAIL DRAW (RTX_VOCAB_PRUNE_TAIL_DRAW=
  freq|sweep, e14858e; docs "Tail draw"): from 681 freq +0.0040 / -3.71%, sweep +0.0034 / -3.95% = uniform (+0.0035) within noise; the draw is not the lever. FIVE PAIRED SEEDS 999-1003 (2026-11-14, 18adb8d; mean +/- SD of pair deltas): 681-1106 sweep +0.00396 +/- 0.00038 / -3.74 +/- 0.24% (-32.3 s; every seed over the bar); 965-1106 +0.00100 +/- 0.00051 / -2.12 +/- 0.16% (-18.3 s; every seed inside the bar, max +0.0015, but worse on all five). CONTROLS before any H100 test of 965-1106 (docs "Controls"): (1) fewer steps (run_pair --candidate-env NUM_SCHEDULED_ITERATIONS=1096 = 1168 updates, gate FROM_STEP=1194 so nothing is pruned) DONE 2026-11-15, seeds 999/1000: +0.0051 / -2.20%, +0.0035 / -1.49% (mean +0.0043 / -1.85%) = 4-5x more loss per 1% time than pruning 965-1106, which therefore beats cutting steps; (2) GPU-built record-width sets (m=0.01, no tail, from 965) DONE 2026-11-15, seeds 999-1001: time +0.1 s (-2.9 / -0.3 / +3.4), so no port-only builder share; the 18.3 s is the width (its loss +0.0085: ranked fill needs the tail); (3) tools/token_census.py --ranks 8 DONE: distinct targets per 49,152-token rank slice in stage 2 = mean 9,339 / max 10,397, so width 8,192 DOES NOT FIT on 8 GPUs; smallest that fits ~12,544 (10,496 exact + 2,048 tail) = ~73% of the column cut (~1.5% by columns, loss untested). Closest local setting m=0.10 t=2048 xe from 965 (width 13,184) DONE 2026-11-18, seeds 999-1001 (logs/pairs/20261118T161145Z): -0.00119 +/- 0.00097 / -1.58% (-13.4 s); loss better on all three (noise-level), vs 8,192's +0.00100 / -2.12%: wider exact part removes the port's loss cost for ~0.5% of time. Parked: user's pruned ending with an estimated normalizer.

## Commands
- Census: python -u tools/token_census.py (training venv; DATA_PATH if shards are elsewhere). Prints a
  short report and CENSUS_COMPLETE dir=logs/token-census/<UTC> (counts.npz, summary.json).
- Pair per point: python -u tools/run_pair.py --seeds 999 --label <label> --candidate-env RTX_VOCAB_PRUNE_MASS=<m>
  --candidate-env RTX_VOCAB_PRUNE_TAIL=<t> ... (knobs reach the gate + candidate only); full commands in docs/vocab-prune.md.
- GPU smoke: python -u tests/check_rtx5090.py --seed 999. CPU: python -m unittest discover -s tests -p 'test_*.py' -v.

## Frozen local settings
- One RTX 5090 (SM120, 32 GB); PORTABLE=1.
- RTX_MICROBATCH_TOKENS=16384; RTX_NGRAM_DIVISOR=32 (2,643,840 n-gram rows).
- Stage accumulation counts 8/16/24/20/8; retain existing gradient scaling.
- RTX_VAL_SEQ_LEN=65536; RTX_EVAL_CE_SLAB_ROWS=4096.
- RTX_WARMUP_MICROBATCHES=2; RTX_MIN_HEADROOM_GIB=1.5.
- Full schedule: 1194 optimizer updates. Unset RTX_MAX_STEPS, RTX_PREFLIGHT and NUM_SCHEDULED_ITERATIONS. Short tests truncate, never rescale schedules.
- Keep local validation packing fixed; do not claim upstream metric parity.

## Results so far
- Five-seed baseline at 5be1ba0: loss 3.2948572 +/- 0.00104874 SD; time 861.635 +/- 1.608645 s SD.
  Same-seed reruns vary ~0.001 in loss; wall time drifts ~15 s between sessions (hence pairs).
- Phase 1, none promoted. Five seeds, unpaired: block AttnRes (Exp 1, zero init) +0.036 / +10%;
  minimal AttnRes readout +0.010 / +0.6%; bigram prior +0.0025 / +0.85%; Gated DeltaNet +0.0041 / +8.2%.
- Phase 1, seed 999: sampled-softmax taper +0.0064 / -1.7 s; per-head V/O whitening +0.012; whole Q/K
  whitening -0.001 (noise); layer smear -0.0009 / +4%; low-rank parallel MLP +0.0021 / -0.02% (paired).
- Eval-time sweep (temperature/windows): record settings already best. Async uploads -1.7% (local-only,
  kept on its own branch). Gram NS: little total-run potential.
- Phase 2 (paired, seed 999; experiment/attnres-last-init): zero-init block AttnRes +0.0369 / +10.5%;
  last-state init +0.0330 / +11.2%. Init explains at most ~0.004 of the regression.
- PHASE 2 CLOSED (user, 2026-11-20): AttnRes init (done), vocab pruning (PR #403 open), mHC (not started; Phase 3 line dropped 2026-11-30). Phase 3 starts in a new chat, routed by need to the agents researcher / engineer / writer / artist (../.claude/agents, procedures ../.claude/skills/speedrun-*, routing ../CLAUDE.md; artist output in ../Analysis/visuals); generic copies in ~/.claude/agents and ~/.claude/skills.
  Notion (2026-11-18): "Ideas vs Results" Phase 2 = one row per idea (1 AttnRes, 2 stratified 8xH100, green); all vocab rows 3-26 + timeline on Transferred Ideas > Stratified (41c0b758a24e80a0ab8df5673ee7c94f); notes = Setup / Result / Takeaway.
- Canonical-mask warnings and rebuild time remain part of measured training time.

## Logging
- Trainer log: logs/<UUID>.txt; launcher console: logs/run-*.console.txt. W&B i-learn/speedrun, uploaded only after training ends; uploader ~/venvs/wandb-upload/bin/python (WANDB_UPLOAD_PYTHON override).
- Paired names (Phase 2): baseline-for-<label>-1gpu-seed-N and <label>-1gpu-seed-N, set by the runner. Plain baseline-1gpu-seed-N = historical/unpaired baselines only. Names are display-only (IDs = log hash).
- Never expose API keys or upload raw source logs. Upload failure retains local results.
