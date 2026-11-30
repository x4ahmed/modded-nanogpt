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
- PHASE 3 P1 per-group residual decay (mHC 2512.24880 / Frac-Connections 2503.14125; user approved 2026-11-27): branch experiment/resid-groups from baseline, code 5b07221; worktree ../modded-nanogpt-resid-groups. Knob RTX_RESID_GROUPS = 0 (off, the record's path) | G dividing 768 (tested 12): resid_lambdas [11,2] -> [11,2,G], init sqrt(1.1), grouped scale/scale_add in perf/residual_fusion.py; proof line `RTX_RESID_GROUPS=12 resid_lambdas=(11,2,12)`; CPU tests/test_resid_groups.py 18, suite 52/52. Seed-999 pair (2026-11-27, logs/pairs/20261127T225400Z): -0.001402 / +1.095% (failed the first rule on both counts). Re-registered 2026-11-28 (user): Step L = loss only, seeds 1000-1002, label resid-groups-12-loss, Go if mean paired loss delta <= -0.7 mnat, else Kill; Step T (fused backward) only after Go. STEP L DONE 2026-11-29 (Sarmata 5090, code 5b07221; loss / time per pair): seed 1000 +0.000977 / +0.569%; 1001 -0.000483 / +1.223%; 1002 -0.001732 / +1.203% (3.296487 / 829.254 s -> 3.294755 / 839.229 s). Mean -0.41 +/- 1.36 mnat SD (SE 0.78, t -0.53, 95% CI -3.8 to +3.0): misses -0.7, so KILL BY THE RULE; Step T not triggered. Time +1.00 +/- 0.37% SD (SE 0.21) = 2.3 mnat at 0.43%/mnat, net ~+1.9 mnat worse. Follow-up chosen by the user (2026-11-29): the n=4 no-mixing streams probe (P2 below). Details: docs/resid-groups.md on experiment/resid-groups.
- PHASE 3 P2 n residual streams, no mixing (mHC 2512.24880 with H_res = r*I, dynamic H_pre/H_post; user 2026-11-29: ceiling probe, loss only, unfused): branch experiment/hc-streams from baseline, code 85b07c1 (gate fix 0e3f8d5), worktree ../modded-nanogpt-hc-streams. Knob RTX_HC_STREAMS = 0 (off, the record's path, no hc_* params) | 2-8 (probe 4): 17 sublayers (15 read), mean readout, hc_phi/hc_alpha/hc_bias 417,962 params (perf/hyper_streams.py); proof line `RTX_HC_STREAMS=4 hc_sublayers=17 hc_reads=15 hc_params=417962 init=replicate readout=mean h_res=identity`; after the final result one `HC_STREAMS sublayer=..` gate line per sublayer. Smoke 1 failed only headroom (22.01 GiB allocated; the gate lacked expandable segments, fixed in 0e3f8d5, gate only; baseline and other branches keep that gate bug). CPU tests/test_hc_streams.py 29, suite 62/62. Rule: Go if loss delta <= -7 mnat; Kill if worse than -3; between = user; time recorded, not judged. SEED-999 PAIR DONE 2026-11-29 (Sarmata 5090, 85b07c1 + 0e3f8d5, label hc-streams-4): 3.295381 / 837.477 s -> 3.289045 / 1292.178 s = -6.336 mnat / +454.7 s (+54.29%). INCONCLUSIVE BY THE RULE (inside (-7, -3]; 0.5-1.5 paired SD from -7, 2.5-7 SD from -3, 4.7-14 SD from 0): a real gain, n=1; the user decides. Time +54.3% vs the researcher's +10-25% guess (anomaly: unfused 4-stream bf16 ops, a per-sublayer einsum + rstd over n*D, their backward; not profiled). Price: -6.34 mnat pays for +2.7% port time (0.43%/mnat) or 0.76-1.58 s on 8xH100 (120-250 ms/mnat, 1.9-3.9% of 40.2 s); DeepSeek-V4's fused mHC costs 6.7% (needs ~16 mnat on the port, 11-22 on 8xH100). Learned gates (static part only): partial specialisation, not a collapse. Writes differ 1.1-2.05x within layers 0-6 and 1.05x late (10m equal by design); MLP write means 0.73-0.90. Reads are still on the init's 0.7/0.1 rotation. alpha_pre is 3-9x its init, so the per-token path is active (its size is not printed). Not yet seen: the post-fix gate memory, whether tests/check_hc_equivalence.py ran. Commands and result: docs/hc-streams.md on the branch.
- PHASE 3 P2b hc-delta, n static streams in lean form: branch experiment/hc-delta from baseline (+ pair runner, gate allocator fix dc97aff), worktree ../modded-nanogpt-hc-delta, docs/hc-delta.md. ROUND 1 (code da9c457; n=2, layers 0-6, 22 params, rule 1cc402e): seed-999 pair 2026-11-30 (logs/pairs/20261129T223046Z) 3.295129 / 838.819 s -> 3.294044 / 877.534 s = -1.085 mnat / +4.615% (inside the +3.3-4.8% estimate): KILL by its rule (>= -2), noise-level; the split engaged (d -0.55..+1.41, 4 of 5 negative reads flipped; peak 19.99 GiB). ROUND 2 (user 2026-11-30: streams, fixed weights, fast version, then ablate; code c400c37, ablation anchor): RTX_HC_DELTA=1 plus RTX_HC_DELTA_STREAMS = 2 (default = round 1) | 3 | 4, RTX_HC_DELTA_LAST_LAYER = 6 (0-10, 7 = 6), _A_INIT 0.75 (n>2: favourite/other weight (1+a)/(1-a) = hc-streams' 0.7/0.1), _D_INIT 0. C = the record's x untouched; n-1 bf16 D_k (Hadamard basis at n=4); reads norm(C + sum a_k D_k), one scale_add per D_k per write; carried through the layer-7 rows, 8a/10a write-only, 8m + parallel MLP, layer-10 MUDD per-token factors; the mean write gain is the record's post-lambda (exact, no parameter). n=4 all layers: 14 reads, 16 writes, 90 params; proof line `RTX_HC_DELTA=1 streams=4 last_layer=10 reads=14 writes=16 params=90 init=a+-0.75,d0 static` (round 1's line gained streams=2). Fix carried: D's scale after a rescale is fp32 (round 1 used bf16(r4m*r4a) at 4m, <= 2^-9; CPU fp64 outputs moved 6e-6 rel; round 1's result stands); n=2 = 3ea0454 bit for bit except that (golden fixture). CPU tests/test_hc_delta.py 47, suite 80/80; one-off fp64 cross-check vs hc-streams' GPT with phi=0: losses equal to 4e-15. RULE (seed 999, n=4, all layers, label hc-delta-n4-all; loss judged, time recorded): width carries most of P2's gain if <= -4.5 mnat; per-token if >= -2.5; between ambiguous. ROW 4 PAIR DONE 2026-11-30 (Sarmata 5090, c400c37, RTX_HC_DELTA=1 _STREAMS=4 _LAST_LAYER=10): 3.294643 / 839.116 s -> 3.293477 / 942.536 s = -1.166 mnat / +103.4 s (+12.325%, estimate +13-19%): PER-TOKEN WEIGHTS CARRY MOST OF P2'S GAIN by the rule (n=1; 1.0-3.0 paired SD above -2.5, 0.9-2.6 SD from 0: noise-level). Static n=4 all layers kept 18% of P2's -6.336 mnat for 23% of its time; gap 5.17 mnat = 2.7-8.6 cross-pair SD (one seed each). Static n=4 all layers ~= static n=2 layers 0-6 (-1.085; two knobs moved): with static weights, more streams and layers added ~nothing (HC paper at 1B, as cited: static n=2 -12, n=4 -20 mnat). 10.6% time per mnat (break-even 0.43). Not yet seen: proof, gate and HC_DELTA weight lines, peak memory. Researcher's next (user's call): per-token reads from existing snapshots (cache[0], cache[3]) at a few middle-layer inputs (est. -1 to -3 mnat, ~1-2%); per-token MLP write gates on n=1 (0 to -1, 0.2-0.8%); n=2 per-token early (~6%).
- 8xH100 CANDIDATE (2026-11-15): branch experiment/vocab-prune-h100 (7b6d63c), from the upstream record 4ea6b93 (= upstream master; LOCAL master ecbb586 is stale, July), worktree ../modded-nanogpt-h100. Row 22 as a chunked loss: steps 965-1106, each rank's 49,152-row loss in 3 chunks of 16,384, sets 6,144 exact + 2,048 weighted tail, host-built (track_1_short/stratified_softmax.py). 13 CPU tests pass. 8xH100 POOL COMPLETE (2026-11-16, Nebius, driver 580.173, 18 candidate + 9 same-node record runs, interleaved, none dropped): candidate 39.702 +/- 0.042 s, val 3.27670 +/- 0.00114; record 40.235 +/- 0.017 s, val 3.27608 +/- 0.00136. Saving 0.533 s (1.32%, Welch p=1e-25), loss +0.62 millinat (SE ~0.5; +0.95 on the first 10+5), rule 2 p=3.5e-10 PASS. Smoke run (3.2757 / 39.748 s) not in the pool. Logs committed in the record folder (branch at c9384a8) and in ../h100-logs. RECORD PR OPEN: KellerJordan/modded-nanogpt#403 (opened 2026-11-16, head 8cc2da9; title "Track 1: Stratified sampled Softmax on the widest steps (-0.53s, -1.32% same hardware, n=18)"); branch with the write-up, diagram (stratified_softmax.png, figure.py) and logs in this_pr/ + baseline/ (upstream's layout); PR title and body in docs/h100-pr-body.md; upstream (GitHub API, 2026-11-16): nothing merged since #92; ~20 Track 1 PRs open on it (#379 -4.57 s, #391 34.86 s, #393 31.29 s, #397 30.67 s; #371 row-sampled lm_head gradient -0.76 s is the nearest idea, not the same); #372 was closed by its author (older base, sampled softmax beat it); ours not tested stacked on any; no gh CLI here, the user opens it on GitHub against KellerJordan/modded-nanogpt master. Node = Nebius 8xH100 VM (preemptible). Everything in-container goes through records/.../node.sh smoke | pool N M (stack+driver check, data, offline kernel cache, gpu_check.py kernel self-check); docker run needs --ipc=host and the PARENT dir mounted. Run guide, pool script, statistics, rules check: records/track_1_short/2026-11-15_StratifiedSoftmaxTail/. Do not push to the PR branch without the user's go. #404 (caraxesml, on open #397) had listed #403 ported onto #397 (-0.29 s, +2.5 mnat); after our comment the author (2026-11-21) said n=2 vs #397's 16, within noise, and removed it; their port skipped #371's sampled-dW path and kernel tests (biased normalizer possible); patch offered, logs gone (docs/vocab-prune.md). UPSTREAM 2026-11-23: newest open #406/#407 (atveit, 29.902 s, n=12) stack on #404; their code has no stratified tail (uniform-stride negatives, unweighted, <copy> forced in); widest P=24576 now on steps 848-973 (126 steps); #371 sampled dW (GROUP=4) included. #403 untested on #407.
- Entry: run_rtx.sh -> train_gpt_rtx.py; shared architecture: track_1_short/. Cluster checkout: ~/speed-run/modded-nanogpt; training venv: ~/venvs/nanogpt.
- Training commands require one allocated RTX 5090; no concurrent training on that GPU. User (2026-11-14): run all experiments in this mode: a tmux session on the allocated GPU node, script started with bash ... | tee <log>. Detach only; closing the terminal that holds the allocation kills the job (16309). Unattended runs: sbatch.
- Local CPU tests: C:/Users/Ahmed/anaconda3/python.exe (torch 2.8, CPU); plain `python` is not on PATH.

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
- Full schedule: 1194 optimizer updates. Unset RTX_MAX_STEPS, RTX_PREFLIGHT and
  NUM_SCHEDULED_ITERATIONS. Short tests truncate, never rescale schedules.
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
- PHASE 2 CLOSED (user, 2026-11-20): AttnRes init (done), vocab pruning (PR #403 open), mHC (not started). Phase 3 starts in a new chat, routed by need to the agents researcher / engineer / writer / artist (../.claude/agents, procedures ../.claude/skills/speedrun-*, routing ../CLAUDE.md; artist output in ../Analysis/visuals); generic copies in ~/.claude/agents and ~/.claude/skills.
  Notion (2026-11-18): "Ideas vs Results" Phase 2 = one row per idea (1 AttnRes, 2 stratified 8xH100, green); all vocab rows 3-26 + timeline on Transferred Ideas > Stratified (41c0b758a24e80a0ab8df5673ee7c94f); notes = Setup / Result / Takeaway.
- Canonical-mask warnings and rebuild time remain part of measured training time.

## Logging
- Trainer log: logs/<UUID>.txt; launcher console: logs/run-*.console.txt. W&B i-learn/speedrun, uploaded only after training ends.
- Uploader: ~/venvs/wandb-upload/bin/python (WANDB_UPLOAD_PYTHON override).
- Paired names (Phase 2): baseline-for-<label>-1gpu-seed-N and <label>-1gpu-seed-N, set by the runner. Plain baseline-1gpu-seed-N = historical/unpaired baselines only. Names are display-only (IDs = log hash).
- Never expose API keys or upload raw source logs. Upload failure retains local results.
