# experiment/vocab-prune commit hashes rewritten on 2026-12-01

The user asked to remove Claude co-author trailers from their commits. On 2026-12-01 the 128
commits unique to `experiment/vocab-prune` were rewritten (messages only; trees, authors and dates
unchanged) and force-pushed. Commits shared with `baseline`, `rtx-local-v2` and the other experiment
branches, upstream commits, and PR #403 (`experiment/vocab-prune-h100`) were not touched. Older
hashes of this branch in docs, Notion and logs refer to the old commits; this table maps them.
`pr-baseline` and `pr-vocab-prune` have their own map in `docs/commit-rewrite-2026-12-01.md` on
`pr-vocab-prune`.

| old | new | date | subject |
|---|---|---|---|
| `7e08fd5` | `6f90464` | 2026-11-10T22:39 | Add token census for the vocabulary-pruning idea |
| `d333095` | `67f43b2` | 2026-11-10T22:43 | Record the token census result for vocabulary pruning |
| `3da6e15` | `2785923` | 2026-11-10T22:46 | Note the expanded Phase 2 idea notes in Notion |
| `3d42ae3` | `6717e95` | 2026-11-10T22:54 | Add dynamic vocabulary pruning of the full-softmax steps |
| `8513681` | `79505b4` | 2026-11-10T23:05 | Census: distinct targets per microbatch by stage, 70-98% coverage |
| `7c4a693` | `a058181` | 2026-11-10T23:06 | Trim AGENTS.md under 100 lines |
| `74cf685` | `26b97c7` | 2026-11-10T23:13 | Add ranked vocabulary pruning over all steps (RTX_VOCAB_PRUNE_MASS) |
| `4ec67a6` | `2423639` | 2026-11-11T01:49 | Record the ranked vocabulary-pruning sweep results |
| `07f0474` | `2845854` | 2026-11-11T01:49 | Trim AGENTS.md under 100 lines |
| `96a991f` | `3e1fa6a` | 2026-11-11T02:00 | Add stratified vocabulary pruning: exact top ids plus a reweighted tail |
| `2bf3d65` | `d5f9cb5` | 2026-11-11T02:00 | Trim AGENTS.md under 100 lines |
| `91cc5e4` | `c33409d` | 2026-11-11T02:42 | Record stratified pruning m=0.20 t=1024: +0.0386 loss, -7.95% time |
| `f0b43b2` | `a9b2e7d` | 2026-11-11T02:42 | Trim AGENTS.md under 100 lines |
| `44c4732` | `a492c97` | 2026-11-11T02:44 | Note the paused m=0.15 / 0.10 stratified pairs |
| `081a373` | `70a21c6` | 2026-11-11T23:04 | vocab-prune: record stratified sweep results (m=0.20/0.15/0.10, t=1024) |
| `2411e4a` | `8044d86` | 2026-11-11T23:10 | vocab-prune: RTX_VOCAB_PRUNE_EXACT_END keeps full softmax on steps 1107-1193 |
| `423ef0a` | `bfd2a4e` | 2026-11-11T23:11 | AGENTS: trim to under 100 lines |
| `4bacc87` | `d9b90cd` | 2026-11-11T23:48 | vocab-prune: record exact-ending pair (m=0.20 t=1024 xe) |
| `5fcf67a` | `b65e3fb` | 2026-11-12T00:12 | AGENTS: next pair exact end + tail 2048 |
| `9ed4061` | `939d5fa` | 2026-11-12T00:13 | AGENTS: trim to under 100 lines |
| `d919e56` | `d5bd862` | 2026-11-12T00:19 | AGENTS: Notion scoreboard rows 7-10 |
| `7bb4256` | `3d72167` | 2026-11-12T00:51 | vocab-prune: record exact end + tail 2048 pair |
| `bb41da4` | `e0f9326` | 2026-11-12T00:53 | AGENTS: next pair tail 4096 without exact end |
| `9d3f78f` | `8b9b586` | 2026-11-12T00:53 | AGENTS: trim to under 100 lines |
| `69068cb` | `dcaacb2` | 2026-11-12T01:31 | vocab-prune: record tail-only t=4096 pair |
| `ed2188c` | `44e09d0` | 2026-11-12T01:31 | AGENTS: trim to under 100 lines |
| `9c908cb` | `2134026` | 2026-11-12T09:27 | vocab-prune: t=4096 slowdown is one spike in steps 900-1000, not builder overhead |
| `a6102a0` | `6cfd28d` | 2026-11-12T09:29 | vocab-prune docs: t=4096 stall narrowed to steps 926-950 |
| `8616f74` | `772a30d` | 2026-11-12T09:34 | AGENTS: t=4096 stall assumed interference; next xe + t=4096 |
| `42e579b` | `cba21bc` | 2026-11-13T23:20 | Record vocab-prune exact end + tail 4096 pair result |
| `9e2cbb8` | `e921984` | 2026-11-13T23:20 | Keep AGENTS.md under 100 lines |
| `9d31393` | `0a72785` | 2026-11-13T23:36 | Add vocab-prune stage gate (prune only a step range) |
| `eb0c1f6` | `b257bc4` | 2026-11-14T00:13 | Record vocab-prune stage-gate pair result (late only: +0.0035 / -3.89%) |
| `918bdd5` | `4d5ed9e` | 2026-11-14T00:52 | Record vocab-prune stage gate from 965 (+0.0015 / -1.92%) |
| `658c5a7` | `a52168c` | 2026-11-14T01:19 | Note pruned-ending candidate (estimated normalizer) for after per-stage mass |
| `146e59f` | `4ea0df7` | 2026-11-14T01:31 | Add per-stage mass switch; record stage gate 681-964 (+0.0016 / -1.64%) |
| `f714505` | `ce73c0d` | 2026-11-14T02:09 | Record vocab-prune per-stage mass result (+0.0033 / -2.99%) |
| `5607f34` | `d82ebc2` | 2026-11-14T02:19 | Add vocab-prune tail weight power (RTX_VOCAB_PRUNE_TAIL_POWER) |
| `6d40655` | `c0f34b9` | 2026-11-14T03:03 | Record vocab-prune tail power 0.5 result (+0.0065 / -3.51%) |
| `e14858e` | `7c55d92` | 2026-11-14T03:14 | Add vocab-prune tail draws: freq (systematic PPS) and sweep |
| `d7486ab` | `f4d485a` | 2026-11-14T03:50 | Record vocab-prune freq tail draw result (+0.0040 / -3.71%) |
| `18adb8d` | `5d0ec2d` | 2026-11-14T13:52 | Record vocab-prune sweep tail draw result (+0.0034 / -3.95%) |
| `bb11643` | `2aae96d` | 2026-11-14T23:34 | Record five paired seeds: sweep 681-1106 and 965-1106 |
| `3e3155a` | `9d6583d` | 2026-11-14T23:43 | AGENTS: run all experiments on tujestpolin inside tmux |
| `454233d` | `d8ecab2` | 2026-11-14T23:43 | AGENTS: experiments run in tmux mode on the allocated node |
| `da5813b` | `4c40f44` | 2026-11-14T23:55 | Pair runner: fewer-steps control; document both H100 controls |
| `507ab5a` | `89d00be` | 2026-11-14T23:58 | Census: --ranks replays the record's 8-GPU slicing |
| `329d920` | `7abee4f` | 2026-11-15T01:33 | Record fewer-steps control: pruning 965-1106 beats cutting steps |
| `fdecbc4` | `fa7b627` | 2026-11-15T12:05 | Record GPU-build control and 8-rank census: width 8,192 does not fit on 8 GPUs |
| `d66209d` | `bba6ee8` | 2026-11-15T13:30 | Document the 8xH100 candidate branch (chunked stratified loss) |
| `e93c60a` | `2856b33` | 2026-11-15T16:03 | Docs: h100 branch at 79c33cb, Docker notes |
| `49edf0e` | `9e16874` | 2026-11-16T14:30 | Docs: h100 branch at 79c8f24, node procedure |
| `ae6ee5b` | `1d6f2ad` | 2026-11-16T14:40 | Docs: h100 branch at 7b6d63c |
| `17bad7e` | `cd334bb` | 2026-11-16T15:06 | First 8xH100 runs: smoke and one pair (preliminary) |
| `2bd4f7f` | `ba79591` | 2026-11-16T16:02 | 8xH100 pool: 10 + 5 runs, -0.526 s (1.31%) at +0.95 millinat |
| `0bc939b` | `92bc2e3` | 2026-11-16T16:55 | 8xH100 pool complete: 18 + 9 runs, -0.533 s (1.32%) at +0.62 millinat |
| `f677044` | `e94b0f8` | 2026-11-16T16:55 | AGENTS: drop an unverified note |
| `15eb999` | `1397b47` | 2026-11-16T17:03 | Record PR prepared: PR text, docs |
| `707cad9` | `bd7fac3` | 2026-11-16T17:05 | Docs: cold-leg timing gap disclosed |
| `1ded7fb` | `b8d6f22` | 2026-11-16T17:18 | Docs: upstream PR queue, PR title in upstream's style |
| `e541090` | `228d47f` | 2026-11-16T17:26 | Docs: upstream PR queue from the API, PR text aligned with merged PRs |
| `a55196e` | `ef683ae` | 2026-11-16T17:27 | Shorter PR text |
| `48f82e2` | `1782d75` | 2026-11-16T17:28 | PR text: section titles |
| `b28416e` | `98702c1` | 2026-11-16T17:33 | PR text: idea paragraph in the summary |
| `d9e67f9` | `a8bef72` | 2026-11-16T17:33 | PR text: shorter idea paragraph |
| `bff33a0` | `290843e` | 2026-11-16T17:35 | PR text: one-sentence lead-in to the result table |
| `3e9b9c8` | `329d269` | 2026-11-16T17:36 | PR text: reference section, drop the generated-by line |
| `c0d36e9` | `0b2d70d` | 2026-11-16T17:37 | PR text: loss-buffer table |
| `036bb9a` | `2f481b1` | 2026-11-16T17:38 | PR text: supervision wording |
| `e805d42` | `4ad14b9` | 2026-11-17T18:50 | PR text: reference with mention and thanks |
| `973eacd` | `46d4c05` | 2026-11-18T19:35 | Port result: m=0.10 t=2048 from 965 (13,184 wide), seeds 999-1001 |
| `a36a863` | `ceb213e` | 2026-11-18T19:41 | AGENTS: Notion reorganized (stratified rows moved to Transferred Ideas) |
| `a762659` | `ba8a24f` | 2026-11-18T19:44 | Record PR open: KellerJordan/modded-nanogpt#403 |
| `856d5fe` | `e12632f` | 2026-11-19T10:32 | Note #404's port of #403 onto #397 |
| `c9228c0` | `bd0310b` | 2026-11-20T02:48 | AGENTS: Phase 2 closed; Phase 3 routes work to project agents |
| `678a949` | `67f565d` | 2026-11-20T03:00 | AGENTS: add the artist agent to the Phase 3 roster |
| `c5a98b5` | `5fc9b29` | 2026-11-21T02:23 | Record the #404 author's reply: port was n=2, within noise, withdrawn |
| `9363c00` | `5ee518e` | 2026-11-27T23:46 | AGENTS: Phase 3 P1 resid-groups status and upstream #406/#407 note |
| `4b4ee3b` | `140c309` | 2026-11-28T00:32 | AGENTS: P1 resid-groups seed-999 pair result |
| `e46a403` | `47ae8cd` | 2026-11-28T00:52 | AGENTS: P1 re-registered Step L rule (3 seeds, mean <= -0.7 mnat) |
| `f8324ae` | `3d62b29` | 2026-11-28T00:55 | AGENTS: one live handoff file; push after every commit |
| `d0c4981` | `6fb63cc` | 2026-11-29T20:04 | AGENTS: P1 resid-groups Step L done, mean -0.41 mnat, Kill by the rule |
| `2b3f34a` | `f06cfc0` | 2026-11-29T20:41 | AGENTS: Phase 3 P2 hc-streams implementation status |
| `e841d27` | `1c3cc03` | 2026-11-29T21:04 | AGENTS: hc-streams smoke failure traced to the gate's allocator setting |
| `53cdba6` | `c863283` | 2026-11-29T22:00 | AGENTS: P2 hc-streams seed-999 pair, -6.34 mnat / +54.3%, inconclusive by the rule |
| `a08ec7b` | `d1dac6f` | 2026-11-29T22:03 | AGENTS: P2 hc-streams learned gates |
| `0ada65a` | `0560dda` | 2026-11-29T23:19 | AGENTS: record the hc-delta implementation status |
| `5313d41` | `97f3d26` | 2026-11-29T23:36 | Record the loosened hc-delta Kill line |
| `6ccb1b9` | `9b9cfbe` | 2026-11-30T00:06 | Record the hc-delta seed-999 pair: -1.085 mnat / +4.6%, Kill by the rule |
| `8bb607f` | `26f5e11` | 2026-11-30T00:09 | Record the hc-delta learned weights: the static split engaged |
| `4172292` | `5bb8045` | 2026-11-30T01:13 | Record hc-delta round 2: n static streams through all layers, built |
| `175196b` | `1495287` | 2026-11-30T02:02 | AGENTS: record hc-delta n=4 all-layers static pair (-1.166 mnat / +12.3%) |
| `a4079c9` | `8d04408` | 2026-11-30T02:33 | AGENTS: record the mudd-mid build (design B, 7bf7786) |
| `af83191` | `c6dc40a` | 2026-11-30T03:19 | Record mudd-mid row 5 seed-999 pair: -1.30 mnat / +2.07%, between Kill and Go |
| `a85518b` | `fafe574` | 2026-11-30T03:22 | mudd-mid: record row 5 diagnostics (fair test) and pre-register the lean round mudd-mid-c3 |
| `fd9cd47` | `46c8cb5` | 2026-11-30T16:23 | AGENTS: hc-streams-4 seed 1000 (-5.96 mnat / +53.9%), two-seed mean -6.15 mnat, P2 confirmed, next ablation hc-streams-2 |
| `e4e5135` | `d6c391e` | 2026-11-30T16:41 | AGENTS: hc-streams layer-range knob RTX_HC_STREAMS_LAST_LAYER built (b19391f) |
| `304e777` | `2cc8862` | 2026-11-30T16:52 | AGENTS.md: register ablation rule for hc-streams-2 and -4-l6 |
| `ab64631` | `23a04ee` | 2026-11-30T17:20 | AGENTS: hc-streams-2 seed 999 -2.58 mnat / +29.1%, between by the rule, second seed next |
| `2530613` | `1b08a99` | 2026-11-30T18:34 | AGENTS: hc-streams-4-l6 seed 999 -3.36 mnat / +37.7%, between by the rule; cost and gain flat per stream x sublayer |
| `eeabff1` | `f13660e` | 2026-11-30T18:50 | AGENTS: register hc-streams stage-0 bandwidth-floor rule (PARK if compiled touch floor > 2.6%) |
| `d7fc63c` | `32af2f3` | 2026-11-30T18:54 | AGENTS: P2 parked by the stage-0 rule (compiled touch floor 8.14% > 2.6%) |
| `3afe095` | `a245893` | 2026-11-30T19:36 | AGENTS: ws-probe built (RTX_WS_PROBE off/long/cap, 67e0598), rules pre-registered |
| `1d7ab2b` | `7684956` | 2026-11-30T20:26 | AGENTS: ws-probe Stage P +1.62 mnat / +7.76% (seed 999); chunk-summary idea closed by its rule (docs fab81cb) |
| `1edc8e3` | `70de722` | 2026-11-30T20:30 | Record the user's decision: drop the mHC line, focus on snapshot-vote |
| `6f59f33` | `7392257` | 2026-11-30T20:41 | Record the snapshot-vote build in AGENTS.md |
| `7407625` | `d8ee6d9` | 2026-11-30T20:46 | AGENTS.md: snapshot-vote rule approved by the user |
| `c143d5d` | `d8471b0` | 2026-11-30T21:20 | AGENTS.md: snapshot-vote reproduce tolerance 1e-5 |
| `3d01b73` | `e628d7b` | 2026-11-30T22:10 | docs: record partial seed-999 snapshot evaluation |
| `f0be70e` | `ebc8712` | 2026-11-30T23:31 | AGENTS.md: snapshot-vote seed-999 partial eval, crash fix 1555b39 |
| `a2bfb11` | `ad4cdd9` | 2026-12-01T00:07 | AGENTS.md: snapshot-vote seed-999 full eval, dropped by the rule (pending user ack) |
| `a92f31a` | `0181d2e` | 2026-12-01T00:08 | AGENTS.md: snapshot-vote dropped, confirmed by the user |
| `1a66157` | `ef25386` | 2026-12-01T00:36 | AGENTS.md: PR #414 port (pr-baseline) and #403 on it (pr-vocab-prune), GPU smoke pending |
| `8833443` | `da07702` | 2026-12-01T00:39 | AGENTS.md: pr-baseline 86e6f01 (Flex truncation check), pr-vocab-prune 8463a25 |
| `aaa7533` | `f459b25` | 2026-12-01T00:47 | AGENTS.md: smoke 1 failure fixed (pr-baseline 48b9c66, pr-vocab-prune 7457fec) |
| `e2109eb` | `a847952` | 2026-12-01T09:46 | AGENTS.md: smoke 2 non-finite sink grad; diagnose_pr414 (pr-baseline b19998f, pr-vocab-prune a2f1c15) |
| `b819d79` | `ccaf453` | 2026-12-01T10:02 | AGENTS.md: diag found MoE dx NaN; MoE kernel check + cuBLAS fallback (pr-baseline 669e5d4, pr-vocab-prune 36d02a7) |
| `0531cbc` | `22f3ee7` | 2026-12-01T10:32 | AGENTS.md: lrs_backward fix (pr-baseline 4059ed7, pr-vocab-prune c7d646d) |
| `a44f84b` | `ba3c14a` | 2026-12-01T11:21 | AGENTS.md: pr414-stratified seed 999 +0.381 mnat / -0.607% (gray zone, window breakdown pending) |
| `ea9deeb` | `1761dc4` | 2026-12-01T14:32 | AGENTS.md: option-1 microbenchmark (pr-vocab-prune 9a0a1e7) |
| `539fe12` | `2717086` | 2026-12-01T14:47 | AGENTS.md: pr414-stratified five seeds +1.23 mnat / -1.14% (time mean noise-driven) |
| `373c4bc` | `a54dcce` | 2026-12-01T14:48 | AGENTS.md: option-1 microbenchmark result (no LUT gain on the 5090; host build eats half the window saving) |
| `e37fc8b` | `fea654a` | 2026-12-01T14:59 | AGENTS.md: RTX_STRATIFIED_FAST_ORDER built (pr-vocab-prune a4d4b6a) |
| `aeae1cd` | `6111f19` | 2026-12-01T15:03 | AGENTS.md: fast-order bench 0.72x (gate failed, pairs not run); user stops the build-time line, next 13,184-wide exact part |
| `d7627bf` | `1aaff5f` | 2026-12-01T15:20 | AGENTS.md: RTX_STRATIFIED_EXACT_IDS built (pr-vocab-prune), 3-seed screen pending |
| `8f28463` | `c4d0096` | 2026-12-01T17:13 | AGENTS: pr414-stratified-x11136 3-seed screen (window -4.20 s, loss -0.05 mnat, GO; seeds 1002-1003 running) |
| `691a225` | `e0f9b33` | 2026-12-01T19:34 | AGENTS: pr414-stratified-x11136 five seeds (window -4.10 s SE 0.27, loss +0.03 mnat SE 0.25; H100 five-seed gate passes; no H100 code yet) |
| `df7d636` | `33c482e` | 2026-12-01T19:59 | AGENTS: 8xH100 build of X11136 stratified softmax on #414 (experiment/stratified-414-h100 3248aac) |
