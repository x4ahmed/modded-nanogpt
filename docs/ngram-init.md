# ngram-init: start the n-gram table from counts (Phase 3, user idea 2026-12-02)

Branch `experiment/ngram-init` from `baseline` (5be1ba0) + the pair runner (5b90ada) and the gate fix
(aed729d). Worktree `../modded-nanogpt-ngram-init`. Code: `track_1_short/portable/ngram_init.py`.
If it wins on the port, the user's plan is to test it on `pr-baseline` (#414) next.

## Idea
The 4-stream run (hc-streams, -6.15 mnat at +54% time) suggested extra streams of information help. The
baseline already re-injects two fixed-from-input streams into every layer: x0 (token embedding) and
x0_bigram (the hashed bigram + trigram table, record #360). That table starts at **zero**, so early
training spends steps learning what follows each bigram / trigram. Here it starts from counts instead:

    row[r] = scale * sum_{t -> r} sign_t * (E_hat[y_t] - E_bar) / (c_r + shrink)

Every position t whose bigram (t >= 1) or trigram (t >= 2) hashes to row r adds the unit-RMS initial
embedding of its next token y_t, times the +-1 sign row the forward multiplies that row by. The forward's
row * sign then gives, for a context that owns its row, `scale * c / (c + k) *` (mean next-token embedding,
centred). Since embed is tied to lm_head at step 0, x0_bigram already points at the likely next tokens.
Rows stay trainable (same Adam); only the starting point changes.

## Rules kept
- On the clock: tokens read, hashed and summed after t0, before step 0 (`NGRAM_INIT built ... build_ms=`).
- Training data only: the first RTX_NGRAM_INIT_TOKENS tokens of the shards, in the loader's order (the
  stream the run then trains on). Validation is never read.
- Knob off (default) = the baseline: the trainer only gains two guarded blocks (tested).
- Memory: fp32 sums one 256 MiB block of rows at a time; nothing table-sized (an fp32 copy is 7.55 GiB).

## Knobs
| Env | Default | Meaning |
| --- | --- | --- |
| RTX_NGRAM_INIT_SCALE | 0 (off) | RMS of a row whose context always has one continuation |
| RTX_NGRAM_INIT_TOKENS | 50,000,000 | training tokens counted |
| RTX_NGRAM_INIT_SHRINK | 4 | pseudo-count k: a row seen c times keeps c / (c + k) |

Log lines: `NGRAM_INIT run scale=... tokens=... shrink=...` (proof, the gate checks it),
`NGRAM_INIT built tokens=... rows_touched=... rows=... row_rms=... build_ms=...`,
`NGRAM_INIT end row_rms=... rows_nonzero=...` (after training, off the clock: the trained table's scale).

## Risk (read before running)
Phase 1's bigram **output** prior (counts from the first 100M tokens, added to the logits) cost +2.5 mnat /
+0.85% (branch experiment/bigram-prior). This differs (input side, trainable rows, trigrams too), but the
same risk holds: the model learns n-gram statistics fast, and the table's Adam moves rows by ~0.56 per
element per event (lr 0.008 x 70), so a small init is overwritten within a few touches of a row.
Hence the scale sweep below.

## Pre-registered test
- **Stage S (smoke):** `RTX_NGRAM_INIT_SCALE=1` gate passes (proof line, memory headroom PASS); note build_ms.
  If build_ms > 5000, halve RTX_NGRAM_INIT_TOKENS before Stage A.
- **Stage A (seed 999 pairs):** scale 1 (`ngram-init-s1`) and scale 4 (`ngram-init-s4`), tokens 50M, shrink 4.
- **Rule:** a point goes to paired seeds 1000-1003 only if dloss <= -0.002 (the project's 2 mnat bar). One
  extra seed-999 point is allowed at scale = the `NGRAM_INIT end row_rms` of the s4 run, if that differs
  from 1 and 4 by more than 2x. Otherwise the user decides whether the idea closes.
- **If it wins on five seeds:** port to pr-baseline (#414) and pair there (user plan, 2026-12-03).

## Commands (Sarmata 5090, inside the user's allocation, tmux)
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/ngram-init && git pull --ff-only
RTX_NGRAM_INIT_SCALE=1 python -u tests/check_rtx5090.py --seed 999 2>&1 | tee logs/smoke-ngram-init.console.txt
python -u tools/run_pair.py --seeds 999 --label ngram-init-s1 --candidate-env RTX_NGRAM_INIT_SCALE=1 2>&1 | tee logs/pair-ngram-init-s1.console.txt
python -u tools/run_pair.py --seeds 999 --label ngram-init-s4 --candidate-env RTX_NGRAM_INIT_SCALE=4 2>&1 | tee logs/pair-ngram-init-s4.console.txt
```

## Status
- 2026-12-03: built; CPU tests `tests/test_ngram_init.py` 15 (fp64 reference, blocked = unblocked, hashes =
  the record's, CUDA hashes = host on the laptop 3050), suite 48/48. GPU smoke not run yet.
- 2026-12-04: first 5090 smoke ran out of memory after the fill: the stats line copied every filled row to
  fp32 (7.55 GiB). Fixed: stats and `table_rms` are blockwise copies, 256 MiB sum blocks, 32k-entry
  gathers, cache emptied after the build; `NGRAM_INIT built` now also prints alloc_before_gib /
  alloc_after_gib. New CUDA test caps the build's extra peak under half an fp32 table copy. Suite 51/51.
  Rerun the smoke.
- 2026-12-04: smoke PASS at scale 1: build 2,103 ms on the clock (under 5 s: tokens stay 50M; ~0.24% of a run),
  2,638,566 of 2,643,840 rows filled, init row_rms 0.234, allocated 13.66 -> 13.84 GiB, peak 19.99 GiB
  (baseline smoke 20.01), headroom 6.22 GiB. Next: Stage A pairs (s1, s4).
