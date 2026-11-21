# Vocabulary pruning (Phase 2, idea 2)

Branch: `experiment/vocab-prune`, directly from frozen `baseline` (`5be1ba0`). Idea (Notion, 2026-11-05):
check how often each token appears in the training data and drop the tokens that are not needed.
Status: ranked sweep run 2026-11-11: every mass wrecks the loss (results at the end of "Ranked pruning
sweep"). Its fix, stratified pruning (last section), ran at m = 0.20 / 0.15 / 0.10 (t = 1,024): loss
+0.024 to +0.039, time -5.4% to -8.0%; none meets the 0.002 bar. Best so far (2026-11-14), exact end +
t = 2,048 with the stage gate: steps 681-1106 +0.0035 / -3.89%; steps 965-1106 alone +0.0015 / -1.92%
and steps 681-964 alone +0.0016 / -1.64% (each inside the 0.002 bar on one seed). Exact pruning (mass 0) was never run.

## Where the vocabulary still costs time

The record already prunes the vocabulary twice:

- Sampled softmax (record #360, `track_1_short/sampled_softmax.py`): steps 0-1106 normalize the training
  loss over P = 10,240 / 14,336 / 24,576 candidates (every target of the microbatch plus uniform stride
  negatives), not over 50,304 ids. The width is P, so a smaller vocabulary does not change these steps.
- Canonical mask (record #350, `track_1_short/canonical_mask.py`): validation drops ids the GPT-2
  tokenizer can never emit after the previous token.

| Vocabulary-sized work | When | Gain from a smaller vocabulary |
| --- | --- | --- |
| lm_head GEMMs and CE, full softmax | steps 1107-1193 (87 steps, 24.6M of 328.7M training tokens, 7.5%) | proportional to the ids removed |
| lm_head GEMMs and CE, sampled | steps 0-1106 | none (width P) |
| embed / value-embedding lookups | every step | none (gathers) |
| Adam on lm_head, embed, 4 value-embedding planes (6 x V x 768) | update steps | small (memory-bound) |
| validation forward | after training | none: off the clock |

Size of the remaining lever, from our own measurement: `record_late` (2026-10-28, same allocation as its
control) trained the 67 taper steps at P = 24,576 instead of 50,304 and saved 1.7 s, about 1 ms per
1,000 output ids per batch-20 step. Over the 87 full-softmax steps that is ~0.1 s per 1,000 ids removed;
a FLOP bound (24.6M tokens x 768 x 1,000 ids x 6) gives at most ~0.4 s. Same-allocation pair noise in
time is ~1-2 s, so pruning must remove several thousand ids before a pair can see it.

Out of scope: retokenizing with a smaller BPE (changes the token stream and the loss-per-GPT-2-token
metric) and choosing ids from validation counts (peeking). Any id removed from the output must keep a
finite probability: under the -60 mask a validation token on it costs ~80 nats.

## Step 1: census

`tools/token_census.py` replays exactly the token stream the one-GPU run trains on (the loader's
BOS-aligned slicing, per-stage document cuts, 16,384-token microbatches, 1194 steps, 328,663,040 target
tokens) and counts every id as a target and as an input; it also counts the 10,485,760 validation
targets, only to measure the risk of a train-derived choice. CPU only, no training, no GPU needed.

```bash
source ~/venvs/nanogpt/bin/activate
cd ~/speed-run/modded-nanogpt
git fetch origin
git switch experiment/vocab-prune
git pull --ff-only origin experiment/vocab-prune
python -u tools/token_census.py
```

It prints a short report (ids that occur, ids needed for 99-99.999% coverage, and for train counts
below 1 / 10 / 100 / 1000: how many ids, their share of training targets, and how many validation
tokens fall on them), then `CENSUS_COMPLETE dir=logs/token-census/<UTC>`. The folder keeps
`counts.npz` (per-id counts) and `summary.json`. CPU tests: `tests/test_token_census.py` (slicing
identical to the record's `Shard` on synthetic shards, counts against brute force, schedule totals).

## Census result (2026-11-10)

Cluster folder `logs/token-census/20261110T214058Z`: 328,663,040 training targets, 1194 steps, 5 shards.

| Ids dropped (train count) | Ids | Kept | Share of training targets | Validation tokens on them | Time saved (anchor - FLOP bound) |
| --- | --- | --- | --- | --- | --- |
| 0 (never seen) | 268 | 49,989 | 0 | 1 (` oun`, id 16103) | 0.02 - 0.10 s |
| < 10 | 587 | 49,670 | 4.5e-6 | 68 (43 ids) | 0.04 - 0.22 s |
| < 100 | 2,337 | 47,920 | 2.9e-4 | 3,580 (1,188 ids) | 0.17 - 0.88 s |
| < 1000 | 26,841 | 23,416 | 3.8% | 421,761 (25,537 ids) | 1.9 - 9.7 s, only as a two-level softmax |

36,968 ids cover 99% of the training targets, 46,223 cover 99.9%, 48,696 99.99%, 49,530 99.999%;
49,510 ids occur even within the 24.6M tokens of the full-softmax steps. The 268 never-seen ids (the
same 268 never occur as inputs) are mostly byte tokens that cannot occur in valid UTF-8 (0xC0, 0xC1,
0xF5-0xFF) and control characters (0x00-0x0C), plus a few such as `{` (id 90).

- Exact pruning removes 315 never-target columns (with the 47 padding ids): the full-softmax width
  drops from 50,304 to 50,048 at 128-column alignment (through the sampled path's 2048 alignment it
  would grow to 51,200). At most ~0.1 s, far below pair noise.
- Dropping seen-but-rare ids needs a fallback probability: hard-masking the < 10 set alone would add
  ~5e-4 loss through its 68 validation tokens. Up to count < 100 it still saves under 1 s.
- Only a two-level output (a frequent head of ~23.4K ids plus a rare-token cluster scored on the 3.8%
  of tokens that need it) cuts enough width: 1.9 s (measured anchor) to 9.7 s (FLOP bound), 0.2-1.1%.
  It replaces the flat softmax for the whole run (the sampled steps train no rare cluster), needs new
  fused fp8 CE kernels and canonical-mask handling, and usually costs some loss, which extra steps
  would have to buy back.
- Option B below (eval-time mask of the 268 ids) would remove only floor-level mass and put one
  validation token at ~80 nats.

No measurable time lever was found; no pair has been run. Closing or continuing is the user's call.

## Dynamic pruning run (verifies the prediction)

User request (2026-11-10): implement pruning in the run and measure it. `track_1_short/portable/vocab_prune.py`,
wired into `portable/sampled.py` (one GPU only; the 8-GPU path is untouched):

- Every microbatch marks its targets as seen on the GPU (one `index_fill_`), from step 0. No offline
  counts are used: the set is the run's own targets so far.
- The record's full-softmax steps 1107-1193 instead run the sampled-softmax kernels over a fixed-width
  set C of PRUNED_WIDTH = 50,048 ids: every id seen as a target so far, filled with never-seen ids
  (lowest first, so the 47 padding ids and the highest never-seen ids are left out). Every target of
  the microbatch is in C, so its loss term is exact; only never-seen ids leave the normalizer and get
  no lm_head gradient on those steps. If a target outside C appears, C is rebuilt around it (one sync).
  If the seen ids ever exceed 50,048, that microbatch uses the full softmax (logged; not expected:
  the census found 49,989 for the whole run).
- 50,048 is the largest exact cut (the next 128-column step, 49,920, is below 49,989). The CE kernel is
  compiled at that width; like 50,304 it relies on the kernel's tail guard (P % 2048 != 0).
- Per step: one lm_head row gather and transpose (the fp8 cache changes only between steps); per
  microbatch: a host membership check and a device lookup of target positions. The sampled path also
  densifies the lm_head gradient (a 77 MB pass) that the full path does not need.
- Validation is unchanged (all 50,304 ids, canonical mask). Logs: `VOCAB_PRUNE width=...` at start,
  `VOCAB_PRUNE warmup ...` after warmup, `VOCAB_PRUNE run builds=... seen_total=... left_out=...`
  before `final_val_loss`.

Prediction: time change within about -0.1 to +0.2 s (256 fewer columns on 87 steps, minus the gather
and densify overheads) and loss change within same-seed noise (~0.001). One pair cannot resolve
effects below its ~1-2 s time noise, so "no detectable change" is the expected, confirming outcome.

```bash
source ~/venvs/nanogpt/bin/activate
cd ~/speed-run/modded-nanogpt
git fetch origin
git switch experiment/vocab-prune
git pull --ff-only origin experiment/vocab-prune
git show-ref --verify --quiet refs/heads/baseline || git branch baseline origin/baseline
python -u tools/run_pair.py --seeds 999
```

`tools/run_pair.py` is copied unchanged from `experiment/attnres-last-init` (GPU smoke gate, which
also compiles and runs the pruned steps during warmup; then baseline, then candidate; W&B names
`baseline-for-vocab-prune-1gpu-seed-999` and `vocab-prune-1gpu-seed-999`). CPU tests:
`tests/test_vocab_prune.py` (set exactness, rebuilds, fallback, warmup interleaving, schedule).

## Ranked pruning sweep (all steps)

User plan (2026-11-10). Knob `RTX_VOCAB_PRUNE_MASS=m`: the share of training text whose tokens may
leave the softmax. On every step the candidate set is the microbatch's targets (exact loss, no fallback
needed) plus the most frequent ids seen so far in this run, at width min(record width, W(m)), where W(m)
= the ids covering 1 - m of the training text (census, 2026-11-10 rerun), rounded up to 128, at least
6,144 (the census max is 5,292 distinct targets per 16,384-token microbatch; the loader is deterministic,
so this holds for every run). Built on the GPU (`RankedCandidates`: per-step argsort of the run's target
counts, per-microbatch selection; no host builder, no upload, no sync). Validation untouched.

| m | Widths used (record capped at W) | Output-layer time saved: measured rate - FLOP bound |
| --- | --- | --- |
| 0.001 | 10,240 / 14,336 / 24,576 / 46,336 | 0.3 - 1.5 s |
| 0.01 | 10,240 / 14,336 / 24,576 / 36,992 | 1.0 - 5.0 s |
| 0.05 | 10,240 / 14,336 / 20,096 | 3.0 - 15.3 s |
| 0.10 | 10,240 / 11,136 | 6.2 - 31.9 s |
| 0.15 | 6,656 | 10.3 - 52.7 s |
| 0.20, 0.30 | 6,144 (floor; identical runs) | 10.8 - 55.3 s |

The whole output layer costs 16.8 s (measured rate) to 86.4 s (FLOP bound) over the run. Even where the
width equals the record's, the fill changes from uniform stride negatives to frequency-ranked ids (and
the host builder to the device one), so low-m points also measure that change. Main risk: ids below the
cut are never negatives unless they are targets, so their logits may drift up and cost validation loss;
the sweep measures where that starts. Part of any gain may be port-specific: the record's 8-GPU
microbatches are 3x larger, so its candidate sets need more room.

Each point is its own pair (`--candidate-env` sets the knob for the gate and candidate only):

```bash
source ~/venvs/nanogpt/bin/activate
cd ~/speed-run/modded-nanogpt
git fetch origin
git switch experiment/vocab-prune
git pull --ff-only origin experiment/vocab-prune
git show-ref --verify --quiet refs/heads/baseline || git branch baseline origin/baseline
for m in 0.15 0.10 0.05 0.01; do
  python -u tools/run_pair.py --seeds 999 --label vocab-prune-m$m --candidate-env RTX_VOCAB_PRUNE_MASS=$m
done
```

Logs: `VOCAB_PRUNE mode=ranked mass=... width=... (widths by stage)` at start and
`VOCAB_PRUNE run overflow_microbatches=0 distinct_seen=...` before `final_val_loss`. CPU tests:
`tests/test_vocab_prune.py` (widths, ranking and selection, target/prefix mapping, config validation).

### Sweep results (2026-11-11, seed 999, commit 74cf685, one pair per mass)

| m | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| 0.15 | 3.294583 / 863.586 | 3.883074 / 790.490 | +0.5885 | -73.1 s (-8.46%) |
| 0.10 | 3.295893 / 863.220 | 3.893151 / 816.955 | +0.5973 | -46.3 s (-5.36%) |
| 0.05 | 3.295336 / 865.803 | 3.845152 / 836.872 | +0.5498 | -28.9 s (-3.34%) |
| 0.01 | 3.295875 / 862.363 | 3.653614 / 847.660 | +0.3577 | -14.7 s (-1.70%) |

All four runs: 1194 updates, no overflow (every target was a candidate), 49,989 ids seen. The four
baselines agree (3.2946-3.2959, 862.4-865.8 s).

- Loss: 180-300x the 0.002 bar, at every mass. Even m = 0.01, whose widths equal the record's on steps
  0-1106, loses 0.36, so the cause is the fill, not the width. With frequency-ranked fill, an id outside
  the set is a negative only when it happens to be a target elsewhere in the microbatch; tens of
  thousands of ids are almost never pushed down, their logits stay near their high initial softcap value
  (~15 of 23), and at validation, which scores all 50,304 ids, they absorb probability. The record's
  uniform stride negatives exist to visit every class (sampled_softmax.py); this sweep shows why.
- Time: real but partly not from the width. m = 0.01 saved 14.7 s against a 1-5 s width ceiling, and
  m = 0.15 saved 73 s against a 10-53 s ceiling: about 10-20 s comes from building candidate sets on the
  GPU (no per-microbatch host build and synchronous uploads), which the port does on the CPU.
- Follow-ups this suggests, not run: (1) the device-side builder with the record's uniform stride
  negatives (expected: same loss as the baseline, ~1% faster; a port-only gain, since the 8-GPU record
  already overlaps its host build); (2) ranked fill mixed with uniform negatives, so every id is still
  visited. Continuing or closing is the user's call.

## Stratified pruning: the fix (2026-11-11; results at the end)

User request: keep the time saving, keep the loss, and only in a form that transfers to the 8-GPU
record (no port-only gains). `RTX_VOCAB_PRUNE_TAIL=t` together with a mass m:

- Exact part: the microbatch's targets plus the best-ranked ids, at width ranked_width(m) (as in the
  ranked sweep). Every target stays exact.
- Tail: t ids drawn uniformly at random from ALL remaining ids (own torch.Generator, seed 20011, reset
  after warmup; the global RNG streams are untouched). Each carries weight w = (remaining ids) / t.
- Loss: normalizes over Z_hat = sum_exact exp(z) + w * sum_tail exp(z), an unbiased estimate of the full
  softmax's Z (CPU test: mean within 2% over 400 draws; without weights the same sets miss over half the
  mass). Every id is drawn now and then, so every id is still pushed down with the right average
  strength: this removes the ranked sweep's failure. log Z_hat is slightly biased low (Jensen); the
  tail size sets that noise.
- Kernel: `portable/weighted_ce.py` compiles the record's CE kernel source with four text substitutions
  that add col_logw[c] = log w_c to every exp() (forward sum, dense gradient, target correction); a CPU
  test checks that removing them gives back the record's source exactly. Record kernels are untouched.
  First GPU check is the pair's smoke gate.
- Prefix targets (stages 0-1) are kept only on exact columns, as the record drops prefix targets outside
  its set.
- Widths: min(record width, ranked_width(m) + t). With t = 1,024:

| m | Widths | Width-based time ceiling (measured rate - FLOP bound) |
| --- | --- | --- |
| 0.20 (and above: floor) | 7,168 | 9.8 - 50.1 s |
| 0.15 | 7,680 | 9.3 - 47.5 s |
| 0.10 | 10,240 / 12,160 | 5.6 - 28.9 s |

Transfer: the estimator is the transferable part. On 8xH100 each rank's microbatch has ~11k distinct
targets (sampled_softmax.py), so the record's floor is ~12-13k plus the tail; there it would let the
14,336 / 24,576 stages and the 87 full-softmax steps narrow. The local gain from building sets on the
GPU is port-only and is not claimed.

```bash
source ~/venvs/nanogpt/bin/activate
cd ~/speed-run/modded-nanogpt
git fetch origin
git switch experiment/vocab-prune
git pull --ff-only origin experiment/vocab-prune
git show-ref --verify --quiet refs/heads/baseline || git branch baseline origin/baseline
for m in 0.20 0.15 0.10; do
  python -u tools/run_pair.py --seeds 999 --label vocab-prune-m$m-t1024 \
    --candidate-env RTX_VOCAB_PRUNE_MASS=$m --candidate-env RTX_VOCAB_PRUNE_TAIL=1024
done
```

Logs: `VOCAB_PRUNE mode=stratified mass=... tail=1024 width=...` at start; `VOCAB_PRUNE run
overflow_microbatches=0 ...` before `final_val_loss`.

### Stratified results (seed 999, commit 2bf3d65)

| m, t | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| 0.20, 1024 (width 7,168 on every step) | 3.294050 / 862.441 | 3.332638 / 793.914 | +0.0386 | -68.5 s (-7.95%) |
| 0.15, 1024 (width 7,680 on every step) | 3.295977 / 843.1 | 3.329950 / 785.8 | +0.0340 | -57.3 s (-6.79%) |
| 0.10, 1024 (widths 10,240 / 12,160) | 3.294737 / 850.9 | 3.318744 / 805.0 | +0.0240 | -45.9 s (-5.40%) |

No overflow; 49,989 ids seen. Against the ranked sweep (+0.59 at m = 0.15) the reweighted tail recovers
~94% of the lost loss at almost the same speed, but every point is 12-19x the 0.002 bar. The trade is
nearly linear: ~0.0044-0.0050 loss per 1% time at all three masses, so no mass is a sweet spot.
m = 0.10 keeps the record's width in stage 1 and still loses +0.024, so narrowing alone does not explain
the damage. Suspects: the last 87 steps are no longer exact (record_late: even P = 24,576 there cost
+0.0064), and the estimator's noise and low bias of log Z (1,024 draws at weight ~42).
Candidate next tests: an exact ending (full softmax on steps 1107-1193 in stratified mode), or a larger
tail (2,048). The user chose the exact ending (2026-11-11).

## Exact ending (2026-11-11; result at the end)

`RTX_VOCAB_PRUNE_EXACT_END=1` (needs a mass): the record's full-softmax steps 1107-1193 (87 steps, 24.6M
tokens) keep the record's full softmax (`prepare` returns None, the record's own path); the sampled steps
stay stratified. Tests whether the inexact ending causes the loss gap. Estimated cost against plain
m = 0.20: 43,136 extra columns x 24.6M tokens = 3-16 s, so roughly -6.1% to -7.6% instead of -7.95%.

```bash
source ~/venvs/nanogpt/bin/activate
cd ~/speed-run/modded-nanogpt
git fetch origin
git switch experiment/vocab-prune
git pull --ff-only origin experiment/vocab-prune
python -u tools/run_pair.py --seeds 999 --label vocab-prune-m0.20-t1024-xe \
  --candidate-env RTX_VOCAB_PRUNE_MASS=0.20 --candidate-env RTX_VOCAB_PRUNE_TAIL=1024 \
  --candidate-env RTX_VOCAB_PRUNE_EXACT_END=1
```

Log: `VOCAB_PRUNE mode=stratified ... exact_end=1: full softmax on steps 1107-1193 (87 steps)`.

### Exact-ending result (seed 999, commit 2411e4a)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| m 0.20, t 1024, exact end | 3.295625 / 847.191 | 3.319397 / 794.359 | +0.0238 | -52.8 s (-6.24%) |
| m 0.20, t 2048, exact end (2026-11-12) | 3.295598 / 833.623 | 3.304879 / 795.297 | +0.0093 | -38.3 s (-4.60%) |

Tail 2,048 (width 8,192) cuts the gap by 61% (+0.0238 -> +0.0093): sampling noise on steps 0-1106 is the
main cause. The candidate itself costs only ~1 s more (795.3 vs 794.4 s); most of the smaller % saving is
this pair's faster baseline (833.6 vs 847.2 s, session drift). ~0.0020 loss per 1% time; still 4.6x the
0.002 bar. If the gap scales ~1/t, t = 4,096 (width 10,240 = the record's stage-1 width) lands near
+0.005; stages 2-4 (14,336 / 24,576) are then the only narrowing.

### Tail only, t = 4,096 (2026-11-12; isolates the tail, compare with t = 1,024 at m = 0.20)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| m 0.20, t 4096, no exact end (width 10,240) | 3.294255 / 833.459 | 3.306522 / 841.328 | +0.0123 | +7.9 s (+0.94%) |

- Loss: the tail alone cuts the gap from +0.0386 (t = 1,024) to +0.0123 (-68%). Exact end + t = 2,048
  (+0.0093) is still better, so both parts help.
- Time: NOT a builder overhead. Per-window step times (ms/step, from the console logs) show the t = 4,096
  candidate as fast as or faster than the t = 1,024 candidate in 11 of 12 windows; only steps 900-1000
  jump to 1,489.6 ms/step (neighbours ~950), ~54 s in one window, which is the whole regression. Its own
  baseline shows no jump there. The log narrows it to steps 926-950: 76.4 s for 25 steps (~24 s
  normally), a ~52 s stall with no warning lines. Cause unknown: node interference or a one-off stall. Without that window
  the candidate is ~787 s, about -5.5% against its baseline (estimate, not a measurement).

### Exact end + t = 4,096 (2026-11-13, seed 999, cluster HEAD 9d3f78f = same code as 2411e4a+)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| m 0.20, t 4096, exact end (width 10,240) | 3.294733 / 850.280 | 3.303053 / 822.519 | +0.0083 | -27.8 s (-3.27%) |

- Loss: only 0.001 better than exact end + t = 2,048 (+0.0093), about same-seed noise. The ~1/t
  scaling stopped: a floor near +0.008 remains that a wider uniform tail does not remove. Likely
  sources: the 10,240 cap on stages 2-4 (the record uses 14,336 / 24,576 there) or the Z estimate itself.
- Time: candidate 822.5 s vs 795.3 s for t = 2,048 (+27 s), but this pair's baseline is also +17 s
  slower (850.3 vs 833.6 s), so the tail itself costs ~10 s. ~0.0025 loss per 1% time, worse than
  t = 2,048 (~0.0020). Still 4x the 0.002 bar.

## Stage gate (2026-11-13; built, not yet run)

Where the 38 s of exact end + t = 2,048 comes from (estimate: set width x microbatches, not measured):
steps 0-680 (record 10,240) ~6 s; 681-964 (record 14,336) ~14 s; 965-1106 (record 24,576) ~19 s. The
record's own note says its count "has to reach full-softmax resolution before the batch taper"; pruning
removes that ramp, and the floor does not depend on the tail size. So the late steps are the first suspect.

`RTX_VOCAB_PRUNE_FROM_STEP=a` / `RTX_VOCAB_PRUNE_UNTIL_STEP=b` (with a mass) prune only steps
a <= step < b. Every other step runs the record's own set and kernel (or its full softmax); the ranking
still counts their targets. A width shared by both kinds of step runs the record's set with zero weights.

```bash
python -u tools/run_pair.py --seeds 999 --label vocab-prune-m0.20-t2048-xe-from681 \
  --candidate-env RTX_VOCAB_PRUNE_MASS=0.20 --candidate-env RTX_VOCAB_PRUNE_TAIL=2048 \
  --candidate-env RTX_VOCAB_PRUNE_EXACT_END=1 --candidate-env RTX_VOCAB_PRUNE_FROM_STEP=681
```

Late only (from 681) keeps ~32 of the 38 s. If its gap is ~+0.008, the damage is late; if ~0, it is the
early pruning, and late-only is already a win. The mirror run is `RTX_VOCAB_PRUNE_UNTIL_STEP=681`.

### Stage-gate result (2026-11-13, seed 999, commit 9d31393)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| m 0.20, t 2048, exact end, pruned only on steps 681-1106 | 3.295245 / 836.518 | 3.298714 / 804.023 | +0.0035 | -32.5 s (-3.89%) |
| same, pruned only on steps 965-1106 (2026-11-14) | 3.294930 / 833.502 | 3.296453 / 817.536 | +0.0015 | -16.0 s (-1.92%) |
| same, pruned only on steps 681-964 (2026-11-14) | 3.294941 / 832.581 | 3.296579 / 818.928 | +0.0016 | -13.7 s (-1.64%) |

- Against pruning all sampled steps (+0.0093 / -38.3 s): the gap falls 63% and the run keeps 85% of
  the time, as estimated. Pruning steps 0-680 cost ~0.006 loss for ~6 s; it is the worst trade and is dropped.
- The late steps, where most of the time is, cost only +0.0035: ~0.0009 loss per 1% time (was ~0.0020).
  Best trade so far; still 1.7x the 0.002 bar, with same-seed noise ~0.001.
- Steps 965-1106 alone (record width 24,576 -> 8,192): +0.0015 / -16.0 s, the first run inside the
  0.002 bar (one seed; noise ~0.001). It saves ~16 s, a little under the ~19 s estimate.
- Steps 681-964 alone (record width 14,336 -> 8,192): +0.0016 / -13.7 s, also inside the bar alone.
- The two blocks add up: +0.0015 + 0.0016 = +0.0031 and 16.0 + 13.7 = 29.7 s, against +0.0035 and
  32.5 s measured together. Loss per second saved is about the same in both (~0.0001), slightly better
  in 965-1106. Each block costs ~0.0015 whatever the number of columns it removes (6,144 vs 16,384).
- Why early pruning hurts (not tested): the ranking starts from zero counts, and stages 0-1 carry the
  multi-token and prefix targets, whose coverage our sets change.

## Per-stage mass (2026-11-14; result at the end)

`RTX_VOCAB_PRUNE_SWITCH="step:mass:tail[,step:mass:tail...]"` (stratified mode): from each step on, that
mass and tail replace the run's. Steps 0-680 stay the record (stage gate from 681). First pair: keep
8,192 on steps 681-964 and widen the exact part on 965-1106 to mass 0.10 (11,136 exact + 2,048 tail =
13,184; the exact part then covers 90% of the text instead of ~85%).

```bash
python -u tools/run_pair.py --seeds 999 --label vocab-prune-m0.20-t2048-xe-from681-sw965-m0.10 \
  --candidate-env RTX_VOCAB_PRUNE_MASS=0.20 --candidate-env RTX_VOCAB_PRUNE_TAIL=2048 \
  --candidate-env RTX_VOCAB_PRUNE_EXACT_END=1 --candidate-env RTX_VOCAB_PRUNE_FROM_STEP=681 \
  --candidate-env RTX_VOCAB_PRUNE_SWITCH=965:0.10:2048
```

Estimate: ~13.7 s (681-964, measured) + ~11 s (965-1106 at 13,184 instead of 8,192) = ~25 s (-3.0%).
It tests whether a wider exact part lowers the ~0.0015 that the 965-1106 block costs at 8,192. Compare
with both blocks at 8,192: +0.0035 / -32.5 s. Differences near 0.001 need more seeds to trust.

### Per-stage mass result (2026-11-14, seed 999, commit 146e59f)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| 681-964 at m 0.20 (8,192); 965-1106 at m 0.10 (13,184); t 2048, exact end | 3.295579 / 832.621 | 3.298912 / 807.741 | +0.0033 | -24.9 s (-2.99%) |

- Time as estimated (~25 s). Loss +0.0033 is the same as both blocks at 8,192 (+0.0035) within noise:
  the wider exact part bought nothing and gave back 7.6 s. The exact part's width is not the lever.
- Consistent with the gate runs: a block costs ~0.0015 whatever its width. What did not change here is the
  tail: 2,048 draws at weight ~19-21x in every pruned set. So the remaining suspects are the tail's
  weight spikes (Adam on the tied lm_head) and its random draws, not the set size.
- Both blocks at 8,192 (+0.0035 / -3.89%) stays the best two-block setting.

## Tail weight power (2026-11-14; result at the end)

`RTX_VOCAB_PRUNE_TAIL_POWER=b` (0 to 1, default 1): a tail id weighs (rest / t) ** b. At b = 0.5 the
weight is ~4.6x instead of ~21x. Trade: smaller gradient spikes (less noise into the network; Adam's
scaling of the tied lm_head / embedding rows is less dominated by spikes) against bias (on pruned steps
the tail is pushed down ~4.6x too weakly). The record's own negatives have weight 1, and the exact
ending corrects what is left. It costs no time. It can also come out worse.

```bash
python -u tools/run_pair.py --seeds 999 --label vocab-prune-m0.20-t2048-xe-from681-p0.5 \
  --candidate-env RTX_VOCAB_PRUNE_MASS=0.20 --candidate-env RTX_VOCAB_PRUNE_TAIL=2048 \
  --candidate-env RTX_VOCAB_PRUNE_EXACT_END=1 --candidate-env RTX_VOCAB_PRUNE_FROM_STEP=681 \
  --candidate-env RTX_VOCAB_PRUNE_TAIL_POWER=0.5
```

Compare with the same run at b = 1: +0.0035 / -3.89%. Parked alternative (user, 2026-11-14): draw the
less rare tail ids more often with matching weights (unbiased, same GPU cost as today's draw).

### Tail power result (2026-11-14, seed 999, commit 5607f34)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| m 0.20, t 2048, exact end, steps 681-1106, b = 0.5 | 3.294924 / 830.995 | 3.301438 / 801.840 | +0.0065 | -29.2 s (-3.51%) |

- Worse than b = 1 (+0.0035) by 0.003, three times the noise: the bias costs more than the smaller
  spikes save. The unbiased weight is needed; the weight spikes are not the main cause of the gap.
- Time -29.2 s against -32.5 s at b = 1: the code path is the same, so this is session drift.
- What is left to try on the tail must stay unbiased: a stride sweep or a frequency-weighted draw.

## Tail draw (2026-11-14; results at the end)

`RTX_VOCAB_PRUNE_TAIL_DRAW` chooses how the t tail ids are drawn (default `uniform`, as before):

- `freq` (user's idea): less rare ids are drawn more often, with matching weights. Systematic sampling
  proportional to size along the frequency ranking: t equally spaced points with one random start on
  the cumulative sizes; an id is drawn with probability p = t * size / total and weighs 1 / p, so the
  normalizer stays unbiased. Size = half the id's share of the tail's target counts so far + half
  uniform, so no weight exceeds ~2x the uniform one. Less rare ids get weights of a few x instead of ~21x.
  (Priority sampling was tried first in a CPU test and dropped: its total is no less noisy than uniform.)
- `sweep`: the next t tail ids along a fixed stride permutation (stride 20011, the record's way for its
  negatives). Every tail id is visited once per pass, no RNG; uniform weight rest / t.

Both run on the device with no sync and cost about what the uniform draw costs. The log line
`VOCAB_PRUNE run ... short_tails=N` counts sets whose tail came out short (an id hit twice); expect 0.

```bash
python -u tools/run_pair.py --seeds 999 --label vocab-prune-m0.20-t2048-xe-from681-freq \
  --candidate-env RTX_VOCAB_PRUNE_MASS=0.20 --candidate-env RTX_VOCAB_PRUNE_TAIL=2048 \
  --candidate-env RTX_VOCAB_PRUNE_EXACT_END=1 --candidate-env RTX_VOCAB_PRUNE_FROM_STEP=681 \
  --candidate-env RTX_VOCAB_PRUNE_TAIL_DRAW=freq
```

Then the same with `RTX_VOCAB_PRUNE_TAIL_DRAW=sweep` (label `...-sweep`). Compare both with the
uniform draw: +0.0035 / -3.89%.

### Tail draw results (seed 999, commit e14858e)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| m 0.20, t 2048, exact end, steps 681-1106, draw = freq (2026-11-14) | 3.294017 / 834.336 | 3.297982 / 803.366 | +0.0040 | -31.0 s (-3.71%) |

| same, draw = sweep (2026-11-14) | 3.295506 / 863.698 | 3.298892 / 829.570 | +0.0034 | -34.1 s (-3.95%) |

- freq: the same as the uniform draw (+0.0035 / -32.5 s) within noise, in loss and in time. Drawing
  the less rare ids more often at smaller weights does not move the gap: which tail ids are drawn, and
  their weight sizes, are not what costs the ~0.0035.
- sweep: also the same (+0.0034 / -34.1 s; this session's baseline was ~30 s slower, the % is unchanged).
  Visiting every tail id once per pass does not help either.
- Three draws, one result: uniform +0.0035, freq +0.0040, sweep +0.0034. The remaining gap does not come
  from how the tail is drawn. With the exact-part width (per-stage mass) and the weight size (power 0.5)
  also ruled out, ~0.0015 per late block looks like the cost of the stratified loss itself at these widths.

### Five paired seeds (2026-11-14, seeds 999-1003, commit 18adb8d)

m 0.20, t 2048, exact end. Each seed has its own fresh baseline; deltas are within the pair.

| Seed | 681-1106, sweep draw: loss delta | time | 965-1106, uniform draw: loss delta | time |
| --- | --- | --- | --- | --- |
| 999 | +0.003838 | -29.1 s (-3.38%) | +0.000561 | -17.7 s (-2.04%) |
| 1000 | +0.004222 | -32.0 s (-3.70%) | +0.001529 | -19.2 s (-2.22%) |
| 1001 | +0.004046 | -35.1 s (-4.06%) | +0.001500 | -20.0 s (-2.32%) |
| 1002 | +0.004338 | -33.0 s (-3.82%) | +0.000960 | -16.5 s (-1.91%) |
| 1003 | +0.003377 | -32.4 s (-3.74%) | +0.000450 | -18.1 s (-2.09%) |
| Mean +/- SD | +0.00396 +/- 0.00038 | -32.3 s (-3.74 +/- 0.24%) | +0.00100 +/- 0.00051 | -18.3 s (-2.12 +/- 0.16%) |

Mean loss / time, baseline -> candidate: 681-1106 sweep 3.29452 / 864.6 s -> 3.29849 / 832.3 s;
965-1106 3.29476 / 865.4 s -> 3.29576 / 847.1 s.

- 681-1106 (sweep): the single-seed result holds. Every seed is 0.0034-0.0043 worse, about twice the
  0.002 bar, for a steady 3.7% saving.
- 965-1106: every seed is inside the bar (largest +0.0015), mean +0.0010, for a steady 2.1% saving.
  The loss is still worse on all five seeds, so it is a small real cost, not noise.

### Controls before an 8xH100 test of 965-1106 (2026-11-14; built, not yet run)

Two things could erase a 2.1% gain there; both are measured on the 5090 first.

1. Fewer steps. The record could buy time by training less. Control: the record's own schedule, rescaled
   by its knob NUM_SCHEDULED_ITERATIONS=1096 (default 1122; total 1168 updates instead of 1194, about
   2% less time), no pruning. The pruning code is switched off with a gate that never fires
   (FROM_STEP=1194), so every step runs the record's loss. If this loses clearly more than +0.0010 for
   the same time, pruning 965-1106 beats cutting steps. `tools/run_pair.py` now accepts
   NUM_SCHEDULED_ITERATIONS in `--candidate-env` and expects 1194 + n - 1122 updates from that arm.
2. Set building. Pruned steps build their sets on the GPU; the record's sets are built on the CPU and
   uploaded, a cost of this port. Control: steps 965-1106 at the record's own width (24,576) and kernel,
   but built on the GPU (ranked mode, m = 0.01, no tail). Its time saving is the builder's share G;
   the transferable saving of 965-1106 is about 18.3 s - G. Ignore this control's loss (ranked fill).

3. Room in the set (CPU only, no training). On 8 GPUs each rank's slice in steps 681-1106 is 49,152
   tokens, 3x the port's 16,384-token microbatch, so it holds more distinct targets, and every target
   must be a candidate. The port's maximum is 5,292 per microbatch; the 8,192-wide set has 6,144 exact
   slots. `python -u tools/token_census.py --ranks 8` replays the record's slicing and prints the
   distinct targets per rank slice by stage. Stage 2's maximum must stay under 6,144 for the same width
   to fit on 8 GPUs; otherwise the set must be wider there and the saving shrinks.

Control 1 result (2026-11-15, commit da5813b; seed 1001 and control 2 were lost when the allocation
ended, job 16309 killed after the terminal closed):

| Seed | Baseline loss / s | 1,168 updates: loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| 999 | 3.294912 / 858.441 | 3.300036 / 839.535 | +0.005124 | -18.9 s (-2.20%) |
| 1000 | 3.295813 / 857.257 | 3.299295 / 844.462 | +0.003482 | -12.8 s (-1.49%) |
| Mean | 3.295363 / 857.8 | 3.299666 / 842.0 | +0.0043 | -15.9 s (-1.85%) |

Cutting 26 steps costs about +0.0043 for 1.85% time; pruning 965-1106 costs +0.0010 for 2.12%. Per 1% of
time: ~0.0023 loss for fewer steps against ~0.0005 for pruning, about 4-5x cheaper. Both seeds are far
above every 965-1106 seed (max +0.0015), so two seeds are enough to say pruning beats cutting steps.

Control 2 result (2026-11-15, commit 329d920, seeds 999-1001; loss is not the point here):

| Seed | Baseline s | GPU-built 24,576 sets on 965-1106: s | Time delta | Loss delta |
| --- | --- | --- | --- | --- |
| 999 | 814.554 | 811.693 | -2.9 s (-0.35%) | +0.0087 |
| 1000 | 813.633 | 813.380 | -0.3 s (-0.03%) | +0.0077 |
| 1001 | 826.051 | 829.497 | +3.4 s (+0.42%) | +0.0090 |
| Mean | 818.1 | 818.2 | +0.1 s (+0.01%), SD 3.2 s | +0.0085 |

Building the sets on the GPU saves nothing measurable on these steps (0.1 +/- 1.8 s standard error).
The 18.3 s of 965-1106 comes from the narrower set, not from the port's host builder. (Ranked fill
without a tail on 142 steps alone costs +0.0085: the tail is needed even on a short block.)

Control 3 result (census --ranks 8, 2026-11-15): distinct targets per rank slice, mean / p99 / max:
stage 0 4,550 / 4,904 / 5,041; stage 1 7,211 / 7,785 / 7,996; stage 2 (steps 681-1106) 9,339 / 10,018 /
10,397; stage 3 8,312 / 8,976 / 9,096; stage 4 4,377 / 4,839 / 4,848. On 8 GPUs a slice of steps
965-1106 holds up to 10,397 distinct targets: more than the 6,144 exact slots and more than the whole
8,192-wide set. The tested setting does not fit there. The smallest set that does is ~10,496 exact +
2,048 tail = 12,544 (the record uses 24,576), so about 73% of the port's column cut: by columns, ~1.5%
instead of 2.1%, and its loss is untested. The closest existing setting is m = 0.10, t = 2,048 from 965
(11,136 exact + 2,048 = 13,184 wide), which can be measured on the 5090.

### 8xH100 candidate (2026-11-15; built, never run on a GPU)

Branch `experiment/vocab-prune-h100` (7b6d63c), from the upstream record commit 4ea6b93 (record #92,
39.9 s; upstream master is still there; the local `master` branch is stale). It is the 965-1106 setting
as a chunked loss: the model runs each rank's 49,152-row microbatch once, and only the loss is split
into 3 chunks of 16,384 rows, each with its own 8,192-wide set (6,144 exact + 2,048 weighted tail).
That is the port's 24 microbatches per step (8 ranks x 3 chunks), so the loss is the one measured
above, and the full column cut is kept. Sets are built on the host (the record's prep thread), each
rank ranking by its own targets. 13 CPU tests pass (builder, schedule, upload/gather bookkeeping, the
chunked loss's plumbing against a direct reference). The captured step graphs, the compiled model and
the CUDA kernels cannot run locally: the first 8xH100 run is the first execution. Run guide, pool
script, statistics and the rules check: `records/track_1_short/2026-11-15_StratifiedSoftmaxTail/` on
that branch. Record pool for scale: 39.914 +/- 0.120 s, val 3.27731 +/- 0.00099 (n = 18).

Controls 1 and 2, three paired seeds each (pair time deltas vary ~1.4 s SD between seeds):

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git pull --ff-only origin experiment/vocab-prune
python -u tools/run_pair.py --seeds 999 1000 1001 --label vocab-prune-control-steps1096 \
  --candidate-env NUM_SCHEDULED_ITERATIONS=1096 --candidate-env RTX_VOCAB_PRUNE_MASS=0.20 \
  --candidate-env RTX_VOCAB_PRUNE_TAIL=2048 --candidate-env RTX_VOCAB_PRUNE_EXACT_END=1 \
  --candidate-env RTX_VOCAB_PRUNE_FROM_STEP=1194
python -u tools/run_pair.py --seeds 999 1000 1001 --label vocab-prune-control-gpubuild-from965 \
  --candidate-env RTX_VOCAB_PRUNE_MASS=0.01 --candidate-env RTX_VOCAB_PRUNE_EXACT_END=1 \
  --candidate-env RTX_VOCAB_PRUNE_FROM_STEP=965
```

Other proposals from the same brainstorm (none built): widths ramping 8,192 -> 10,240 -> 14,336 with a
larger exact part late; a stride sweep through the tail instead of random draws; tail weight
(rest/t)^0.5 (smaller spikes for Adam on the tied lm_head); exact ids chosen by the model's predicted
mass instead of frequency; full softmax on 1/32 of the rows plus the exact set on all rows; a pruned
ending (top 36,968 ids + 1,024 tail) to buy ~5 s back.

Candidate kept for after the per-stage mass (user, 2026-11-14): prune the ending (steps 1107-1193, still
50,304 columns on every step) with an estimated normalizer on top of the stratified set. Idea: a running
average of each left-out id's contribution is added to the normalizer, and the sampled tail only corrects
the difference (a control variate; stays unbiased, the tail still pushes left-out ids down). It removes
the noise of which ids were drawn, not the context-dependent noise. Needs one extra kernel input (the
correction) and one extra output (per-column contributions). Risk: the ending is where the loss must be exact.

Against plain m = 0.20 (+0.0386 / -7.95%), the exact ending removes 0.0148 of the loss gap (38%) for
1.7% of time (~15 s, the high end of the 3-16 s estimate). It matches m = 0.10's loss (+0.0240) while
saving more time (-6.24% vs -5.40%): ~0.0038 loss per 1% time, against ~0.005 before. Still 12x the
0.002 bar. The remaining +0.024 comes from the sampled steps 0-1106 (estimator noise / low log Z bias,
narrow width).

## Options considered before the census

- Fewer than ~5,000 removable ids (train count 0, validation hits ~0): the time gain is below pair noise.
  This is the measured case (268 ids, one validation hit).
- More: two candidates, each its own paired run (`tools/run_pair.py` from `experiment/attnres-last-init`):
  - A. Pruned output in the full-softmax steps: run steps 1107-1193 through the sampled-softmax path
    with a fixed candidate set = ids seen as training targets so far (every target is in it by
    construction); negatives only from seen ids. Validation keeps all 50,304 ids (metric unchanged).
  - B. Eval-time mask of never-seen ids, an extension of the canonical mask, counted on the fly from
    the run's own targets. No training cost; measured exactly inside one run by computing the
    validation loss with and without the extra mask from the same forward. Expected gain is tiny:
    those ids already sit near the softcap floor.

### First 8xH100 runs (2026-11-16, preliminary)

Nebius 8x H100 NVLink VM, driver 580.173.02, the record's Docker image, branch at 7b6d63c. The GPU
kernel self-check passed and the first run compiled, captured its graphs and trained cleanly.

| Run | Val loss | Train time | Steps 950-1100 |
| --- | --- | --- | --- |
| Smoke, candidate (not in the pool) | 3.2757 | 39.748 s | 6.708 s |
| Pool leg 1, candidate | 3.2745 | 39.809 s | 6.697 s |
| Pool leg 2, record 4ea6b93 on the same node | 3.2759 | 40.235 s | 7.202 s |

One pair only: -0.43 s (-1.1%) overall, -0.505 s on steps 950-1100 (about 3.7 ms per pruned step),
no visible loss cost (run-to-run std is about 0.001). Smaller than the 0.8 s the port's -2.1% suggested.
Not a result until the pool is in.

### 8xH100 pool: 10 candidate + 5 record runs (2026-11-16)

Same node and session as above, legs interleaved (C B C C B C C B C C B C C after the first pair),
every run counted, the smoke run excluded beforehand.

| Pool | Runs | Val loss | Train time |
| --- | --- | --- | --- |
| Candidate (7b6d63c) | 10 | 3.27615 +/- 0.00100 | 39.704 +/- 0.049 s |
| Record 4ea6b93, same node | 5 | 3.27520 +/- 0.00052 | 40.231 +/- 0.020 s |

- Time: 0.526 s faster (1.31%), one-sided Welch p = 2.1e-13. Every candidate run (39.659-39.809 s) is
  faster than every baseline run (40.200-40.248 s).
- Loss: +0.95 millinats (standard error about 0.39), the port's +1.0 again. Rule 2 (mean <= 3.28):
  t = -12.2, one-sided p = 3.3e-7, pass.
- Price: 554 ms per millinat; the record's write-up prices a millinat at 120-250 ms, so this beats
  spending the same loss on fewer steps.
- The node's baseline (40.231 s) is slower than the record's published 39.914 s; the candidate is
  below both.
- The saving is 1.31%, not the port's 2.12%: on 8 GPUs the lm_head loss is a smaller share of a step.
- "Stratified chunks with a grown exact part: 0" in the logs checked: the 6,144 + 2,048 split held.

### 8xH100 pool topped up to 18 + 9 runs (2026-11-16)

Same node and session; 8 more candidate and 4 more record runs, interleaved, every run counted.

| Pool | Runs | Val loss | Train time |
| --- | --- | --- | --- |
| Candidate | 18 | 3.27670 +/- 0.00114 | 39.702 +/- 0.042 s |
| Record 4ea6b93, same node | 9 | 3.27608 +/- 0.00136 | 40.235 +/- 0.017 s |

- Time: 0.533 s faster (1.32%), one-sided Welch p = 1.3e-25; candidate runs 39.659-39.809 s, record
  runs 40.200-40.257 s, no overlap.
- Loss: +0.62 millinats (standard error about 0.5), so the cost is between about zero and one
  millinat. Rule 2: t = -12.3, one-sided p = 3.5e-10, pass.
- The later runs of both pools read higher in loss than the first ones (two record runs at 3.2776 and
  3.2788), which is why both means moved up and the baseline's std grew; the difference stayed small.
- All 27 logs are in the record folder on the branch and reproduce these numbers with
  `pool_statistics.py`. The pool is the size the current record was certified with (18 + 9).

### Record PR prepared (2026-11-16)

Branch `experiment/vocab-prune-h100` at c9384a8: the record folder's README is now the write-up (result,
diagram, rules, disclosures), the candidate logs moved to `this_pr/` (upstream's layout), and
`figure.py` draws `stratified_softmax.png` from the schedule constants and the 27 logs. The PR title
and description are in `docs/h100-pr-body.md`. Not opened: upstream master is still 4ea6b93, so the
branch applies cleanly; opening the PR against KellerJordan/modded-nanogpt is the user's step.

Cold against warm legs (same day): the pool did not wipe compile caches between legs, unlike record
#92's. This tree's three first-in-container legs took 39.809 / 39.776 / 39.764 s (mean 39.783 s), its
15 later legs 39.686 s; the baseline shows no gap (40.231 against 40.237 s), though its first legs
were never fully cold. On cold legs only the win is 0.45 s instead of 0.53 s. Disclosed in the record
README and the PR text. A fully cold pool (caches wiped per leg, both versions) was NOT run.

Upstream PR queue (GitHub API, 2026-11-16; this replaces an earlier unverified note). Nothing has been
merged since record #92 (#360, merged 2026-09-28, plus the maintainer's refactor #373/#374). About 20
Track 1 PRs are open on it or on each other: #371 sampled lm_head gradients + truncated attention
backward (-0.76 s), #375 (-0.42 s), #379 CPLM (-4.57 s), #382 (-3.63 s), #391 = #379 + #375 (34.856 s),
#393 (31.29 s), #397 (30.67 s), #380 and #367 (far larger claims). #372 adaptive softmax was closed by
its author: it was built on the 65 s record and the record's sampled softmax beat it (the user's
correction). #371 is the nearest idea to ours but samples token rows for the weight gradient, where we
sample loss columns; not tested together. Ours is on master alone.

What merged small Track 1 PRs looked like (#337, #342, #350): a short description with one result
table (N, time, loss, p), logs in the record folder with a statistics.md per pool, only trainer files
changed besides logs. The maintainer retimes on main and merges at his own number; in #337 he moved a
precomputed table inside the timed window. Ours: same layout, statistics.md files added, title in the
"Track 1: <what> (<gain>, <% same hardware>)" style. Extra compared with them: tests/, the node
scripts, figure.py and the diagram.

### Port: 13,184-wide sets from step 965 (2026-11-18, seeds 999-1001)

The closest local setting to the width that would fit an unchunked 8-GPU rank (control 3):
`--label vocab-prune-m0.10-t2048-xe-from965` (m=0.10 exact part, t=2,048 tail, exact end, prune only
from step 965). Run after the 8xH100 result; it does not change the PR, which chunks the loss instead.
Folder `logs/pairs/20261118T161145Z`.

| Seed | Baseline loss / s | Candidate loss / s | Loss delta | Time |
| --- | --- | --- | --- | --- |
| 999 | 3.295238 / 858.088 | 3.295091 / 841.788 | -0.000147 | -1.900% |
| 1000 | 3.295800 / 850.486 | 3.294452 / 837.704 | -0.001348 | -1.503% |
| 1001 | 3.296003 / 849.607 | 3.293940 / 838.360 | -0.002063 | -1.324% |
| Mean +/- SD | | | -0.00119 +/- 0.00097 | -1.58 +/- 0.29% (-13.4 s) |

Against the 8,192-wide sets on the same steps (five seeds: +0.00100 / -2.12%, -18.3 s): the wider exact
part removes the loss cost entirely on the port (all three seeds slightly better than their baseline,
within run-to-run noise) and gives back about a quarter of the time saving.

### Record PR open (2026-11-16)

[KellerJordan/modded-nanogpt#403](https://github.com/KellerJordan/modded-nanogpt/pull/403), "Track 1:
Stratified sampled Softmax on the widest steps (-0.53s, -1.32% same hardware, n=18)", from
x4ahmed:experiment/vocab-prune-h100 at 8cc2da9. Waiting for the maintainer's review and retiming. The
Notion write-up (all rows and the timeline) is on Transferred Ideas under the same title.

### Mentioned in #404 (2026-11-19)

[KellerJordan/modded-nanogpt#404](https://github.com/KellerJordan/modded-nanogpt/pull/404) (caraxesml, built on
the open #397, 30.245 s) lists "#403's stratified sampled softmax, ported onto #397" among changes tried and
not included: -0.29 s, +2.5 millinats, dropped for loss. Run count not given and its logs are not in the PR.
Not a comment on #403 against master (-0.533 s, +0.62 millinats, n=18). If #397 merges first, #403 has to be
re-measured on it; at +2.5 millinats it would cost about 116 ms per millinat, under #360's 120-250 ms price.

Update (2026-11-21, the author's reply to our comment): the port had n=2 (val 3.2817 / 3.2809, 30.462 /
30.485 s) against #397's n=16 on the same node, within noise; the line was removed from #404. Their port put
the weight into #397's CPLM LUT CE kernel ([exact ids][sampled tail], w = rest/2048 per 16K-row chunk) but
left #371's sampled-dW path as is and never ran the kernel tests, so a biased normalizer is possible. Logs are
gone; they offered the patch. Implied #397 mean on that node ~3.2788: little loss buffer under 3.28 there.
