# Commit hashes rewritten on 2026-12-01

The user asked to remove Claude co-author trailers from their commits. On 2026-12-01 the
branches `pr-baseline` and `pr-vocab-prune` were rewritten (messages only; trees, authors and dates
unchanged; upstream commits untouched) and force-pushed. Older hashes in AGENTS.md, docs, Notion and
`logs/pairs/*.json` refer to the old commits; this table maps them.

| old | new | date | subject |
|---|---|---|---|
| `1b3fa5e` | `deeb9ca` | 2026-12-01T00:27 | Port PR #414 to one RTX 5090 (pr-baseline) |
| `956779a` | `0b607e8` | 2026-12-01T00:29 | Add the pair runner, pointed at pr-baseline (1049 updates) |
| `06d1c72` | `bc107da` | 2026-12-01T00:35 | Add PR #403's stratified softmax on the PR #414 port behind RTX_STRATIFIED_SOFTMAX |
| `86e6f01` | `8664e8d` | 2026-12-01T00:38 | Check at start-up that compiled FlexAttention takes the truncated backward |
| `cc6d048` | `b466e73` | 2026-12-01T00:38 | Merge pr-baseline 86e6f01 (start-up check of the truncated backward) |
| `8463a25` | `506bffe` | 2026-12-01T00:39 | Pin the pair runner to pr-baseline 86e6f01 |
| `48b9c66` | `2d505d6` | 2026-12-01T00:45 | Fix: in-place gradient check compared tensors elementwise |
| `9206f6f` | `da3c9c2` | 2026-12-01T00:46 | Merge pr-baseline 48b9c66 (in-place gradient membership fix) |
| `7457fec` | `076c30f` | 2026-12-01T00:47 | Pin the pair runner to pr-baseline 48b9c66 |
| `b19998f` | `8eef9c4` | 2026-12-01T09:45 | Add a one-run non-finite bisection for the 5090 (tests/diagnose_pr414.py) and a CPLM LUT start-up check |
| `cfc3e0a` | `03dcee0` | 2026-12-01T09:45 | Merge pr-baseline b19998f (non-finite bisection, CPLM LUT check) |
| `a2f1c15` | `b15835e` | 2026-12-01T09:46 | Pin the pair runner to pr-baseline b19998f |
| `669e5d4` | `be1d76f` | 2026-12-01T10:02 | Fix: check every MoE kernel on the card, move a failing grouped GEMM to cuBLAS |
| `95f5412` | `562c7ab` | 2026-12-01T10:02 | Merge pr-baseline 669e5d4 (MoE kernel check and cuBLAS fallback) |
| `36d02a7` | `8b06ce1` | 2026-12-01T10:02 | Pin the pair runner to pr-baseline 669e5d4 |
| `4059ed7` | `69b98a8` | 2026-12-01T10:31 | Fix: grouped LRS backward on SM120 via pointer I/O, with a torch fallback |
| `1db6482` | `e169465` | 2026-12-01T10:31 | Merge pr-baseline 4059ed7 (grouped LRS backward fix) |
| `c7d646d` | `66985dc` | 2026-12-01T10:32 | Pin the pair runner to pr-baseline 4059ed7 |
| `6807cde` | `ff0dbf3` | 2026-12-01T11:21 | docs: pr414-stratified seed-999 pair (+0.381 mnat / -0.607%, gray zone) and window-breakdown command |
| `9a0a1e7` | `21956e2` | 2026-12-01T11:31 | Add a GPU microbenchmark of the window's lm_head work (tools/bench_stratified_ce.py) |
| `6c31327` | `e98564f` | 2026-12-01T14:49 | docs: pr414-stratified five seeds (+1.23 mnat / -1.14%, time noise-driven), all-pair window command, microbenchmark (option 1 dropped) |
| `a4d4b6a` | `7de5129` | 2026-12-01T14:59 | Add RTX_STRATIFIED_FAST_ORDER: exact top-WIDTH prefix of the class order in the set build |
| `c551c5a` | `0a928ed` | 2026-12-01T15:03 | docs: fast-order bench (host build 0.72x, gate < 0.7x failed, pairs not run; build-time line stopped by the user) |
| `b5585bf` | `b0798f3` | 2026-12-01T15:20 | Add RTX_STRATIFIED_EXACT_IDS: a wider exact part for the stratified sets (13,184 at 11136) |
| `7af69ed` | `e2ee93d` | 2026-12-01T17:14 | docs: pr414-stratified-x11136 bench and 3-seed screen (window -4.20 s, loss -0.05 mnat, GO; seeds 1002-1003 running) |
| `ea40a70` | `aaf663a` | 2026-12-01T19:35 | docs: pr414-stratified-x11136 five seeds (window -4.10 s SE 0.27, loss +0.03 mnat SE 0.25; H100 gate passes), H100 outlook, x10240 command |
