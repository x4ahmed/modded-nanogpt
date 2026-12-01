# PR #403 (stratified sampled softmax) on the PR #414 port (branch pr-vocab-prune)

**Status (2026-12-01):** X11136 (P=13184 = 11136 exact + 2048 tail, b5585bf), five paired seeds (999-1003): in-window -4.10 +/- 0.60 s SD (SE 0.27; -0.575%), loss +0.03 +/- 0.56 mnat SD (SE 0.25, noise-level; mean + 2 SE +0.53). The pre-registered 8xH100 five-seed gate passes. vs the 8192 set: loss -1.20 mnat (SE 0.36) for 1.85 s less window. No 8xH100 port of the knob exists yet. Open: the CE partial-load anomaly at 13184 (~0.7 s/run) and EXACT_IDS=10240 (P=12288). Earlier: the 8192 set (five seeds) cost +1.23 +/- 0.58 mnat SD for -5.95 s in-window; option 1 (LUT) dropped; fast order missed its gate and the user stopped the build-time line. See "X11136".

Base: `pr-baseline` (PR #414 on one RTX 5090, docs/pr414-port.md). Knob: `RTX_STRATIFIED_SOFTMAX` = 0 (default,
#414's own candidate sets, same computation as pr-baseline) | 1 (this idea). Code: `track_1_short/portable/
stratified_softmax.py` (host builder, PR #403's plus `<copy>`), `portable/stratified_ce.py` (weighted CPLM CE),
wiring in `portable/sampled.py`, `perf/kernels/cplm.py` (one dispatch), `train_gpt_rtx.py`.

## Mapping (#92 -> #414)
| | #403 on #92 | here, on #414 |
|---|---|---|
| widest sampled stage (record P = 24576) | steps 965-1106 (142) | steps 845-969 (125), stage 2's last third |
| rows per rank on those steps | 49152 = 3 chunks of 16384 | same; the port's 24 microbatches = 8 virtual ranks x 3 |
| set per chunk | 8192 = 6144 exact + 2048 tail x (rest/2048) | same; `<copy>` forced into the exact part |
| exact fill | most frequent targets seen by this rank | same, per virtual rank (own counts, own tail RNG seeded by rank) |
| CE kernel | #92 CE + column log weights | #414 plain CPLM CE + the same column log weights |

Each virtual rank builds its 3 chunks in one call from its 3 microbatches' targets (lazily, at its first microbatch)
and counts them after the build; every sampled step is counted, as in #403. A microbatch is one chunk, so the loss
needs no chunking. Start-up GPU check: weights 0 == #414's plain CPLM kernel byte for byte; a weighted tail matches an
fp64 reference.

## Overlap with #414 and how it is resolved
- Sampled lm_head dW (#371/#382, kept by #414 on these steps: 49152 rows per rank >= 32768). Both cut lm_head work on
  the same steps: #403 cuts the columns of every lm_head GEMM and the CE kernel 3x, the sampled dW cuts the rows of the
  dW GEMM 4x. They compose (column sampling of the normalizer, row sampling of the dW's positive part; both unbiased;
  the target, `<copy>` and negative parts stay exact). Kept both: the dW decision is the step's (record rows per rank),
  not #403's 16384-row chunk's, which would have switched #414's sampled dW off on these steps. The overlap means
  #403's saving on the dW GEMM is smaller than on #92.
- CPLM `<copy>` gate: must be a column of every set (its logit is the mixture's alpha). Forced into the exact part at
  weight 1, so the mixture's closed forms read only exact columns.
- LUT CE kernels (#397): their 256-entry tables are per e4m3 byte and cannot carry a per-column weight, so these steps
  run #414's plain CPLM kernel (8192 wide) with the weights; #414's other steps keep the LUT kernels.

## Run
`run_pair.py --candidate-env RTX_STRATIFIED_SOFTMAX=1` pairs pr-baseline (4059ed7) with this branch, 1049 updates.
Proof lines: `STRATIFIED_SOFTMAX on: steps 845-969 (125) ...`, `STRATIFIED_SOFTMAX warmup served=8 ...`,
`STRATIFIED_SOFTMAX run served=3000 ...` (125 steps x 24 microbatches).

## Seed-999 pair (2026-12-01)
Question: does #403's stratified tail still save time on #414 at matched loss? Pre-registered (researcher, before the
result): time -10 s (-6 to -13), about -1.4% (-0.8 to -1.8%), each stratified step ~80-90 ms faster; loss +0.9 mnat
(single seed -0.3 to +2.0). Seed 999 go (expand to 1000-1003): dloss <= +2.0 mnat AND time <= -0.7%. Kill: time worse
than -0.5% or dloss > +2.0 mnat. Five-seed bar: mean dloss <= +2 mnat and <= 1.2 mnat per 1% time saved.
Command (label and knob as in the pair output):
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git switch pr-vocab-prune && python -u tools/run_pair.py --seeds 999 --label pr414-stratified --candidate-env RTX_STRATIFIED_SOFTMAX=1
```

### Result (2026-12-01, seed 999, baseline pr-baseline 4059ed7, candidate c7d646d)
| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| RTX_STRATIFIED_SOFTMAX=1, seed 999 | 3.297411 / 711.015 | 3.297792 / 706.701 | +0.000381 | -4.314 s (-0.607%) |

Cluster: `logs/pairs/20261201T094857Z/seed-999.json`; W&B baseline-for-pr414-stratified-1gpu-seed-999,
pr414-stratified-1gpu-seed-999. Baseline arm: no torch fallback in use (lrs_torch=[] mm_cublas=[]).
- Gray zone: the loss passes (+0.38 mnat, inside same-seed noise ~1 mnat, n=1); the time is between the go line (-0.7%)
  and the kill line (-0.5%). Neither rule fires.
- Short of the forecast: -4.3 s vs -10 s (-0.61% vs -1.4%). Spread over the 125 stratified steps that is 34.5 ms per
  step, against 80-90 ms modelled; 5.7 s is missing.
- Price: 0.63 mnat per 1% saved on this seed (bar 1.2). At the forecast loss (+0.9 mnat) the saving would have to be
  >= 0.75% to pass. On #92 (965-1106, five seeds) #403 gave +1.00 mnat / -2.12%; here the saving is ~3.5x smaller.
- 8xH100 guess by the one transfer point (0.62): ~-0.38%, ~-0.11 s on #414's 29.858 s; #414's loss margin under 3.28 is
  only ~1.3 mnat.
- Proof line: `STRATIFIED_SOFTMAX run served=3000` (from the logs, 2026-12-01).

### Window breakdown, seed 999 (2026-12-01)
From the two console logs (timing printed every 25 steps; no step-0 line). Steps 850-949 (all stratified): baseline
1016.8 vs candidate 979.1 ms/step = -37.7 ms/step. Edge blocks: 825-849 -9.6 ms/step, 950-974 -34.2 ms/step. In-window
total ~-4.9 s (-0.69%). Outside the window only noise: +0.66 s net, though 25-step blocks drift -18 ms/step (steps
25-249) and +5 to +20 ms/step (300-824) where the code is identical. 0 recompiles; `STRATIFIED_SOFTMAX run served=3000`.
The node (tujestpolin) is shared: other users' jobs run on its other three 5090s.

## Seeds 1000-1003 (2026-12-01)
Same pre-registration. Candidate at 9a0a1e7 (= c7d646d training code + docs + the benchmark tool); baseline pr-baseline
4059ed7 throughout.
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git switch pr-vocab-prune && git pull --ff-only && python -u tools/run_pair.py --seeds 1000 1001 1002 1003 --label pr414-stratified --candidate-env RTX_STRATIFIED_SOFTMAX=1
```

### Result (2026-12-01, seeds 999-1003)
| Seed | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| 999 (c7d646d) | 3.297411 / 711.0 | 3.297792 / 706.7 | +0.000381 | -0.607% |
| 1000 | 3.295802 / 722.2 | 3.297597 / 702.0 | +0.001795 | -2.794% |
| 1001 | 3.294651 / 711.4 | 3.296233 / 707.5 | +0.001582 | -0.543% |
| 1002 | 3.298659 / 703.3 | 3.299545 / 703.5 | +0.000886 | +0.038% |
| 1003 | 3.295324 / 716.8 | 3.296830 / 703.9 | +0.001506 | -1.800% |
| Mean +/- SD | | | +0.00123 +/- 0.00058 (SE 0.00026) | -1.141 +/- 1.140% (SE 0.51; -8.2 s) |

Cluster folder of seeds 1000-1003 not pasted yet (seed 999: `logs/pairs/20261201T094857Z`).
- Loss: +1.23 mnat, t 4.7 (p 0.009): a real cost, worse on all five seeds. Above the +0.9 forecast, inside its five-seed
  range (+0.5 to +1.5) and inside the +2 mnat bar. #403 on the #92 port gave +1.00 +/- 0.51 mnat.
- Time: the mean is not trustworthy. The pair SD is 1.14%, ~5x the 0.2% assumed and the 0.16-0.24% of the #92 port's
  five-seed pairs. Candidates sit tight (702.0-707.5 s, SD 2.3 s), baselines spread (703.3-722.2 s, SD 7.1 s), and the
  time change follows the baseline's time (r = -0.97): two slow baselines (seeds 1000, 1003) make the mean. Median
  -0.61%, t -2.2 (p 0.09), Wilcoxon one-sided p 0.06; without 1000 and 1003 -0.37%. Likely cause: contention from other
  jobs on the shared node (run_pair always runs the baseline first, so a slow phase can hit one arm only).
- Price per 1% saved: 1.08 mnat on the mean (bar 1.2: passes narrowly), 2.0 on the median, 1.8 on seed 999's in-window
  saving (-0.69%). The in-window figure is the honest one until all five pairs are broken down; on it the bar fails.
- 8xH100 by the one transfer point (0.62 for time and loss): ~-0.43% (~-0.13 s on #414's 29.858 s), loss ~+0.76 mnat.
  That leaves ~0.5 of #414's ~1.3 mnat margin under 3.28: rule 2 at n=18 would give p ~0.03-0.06 (per-run SD 1.14-1.36
  mnat from #403's pool; needs p < 0.01), so ~25-35 runs. The full port loss (+1.23) would leave almost no margin.

### Window breakdown, all five pairs (command)
In-window delta (snapped to 825-974) = the low-noise estimate of the real saving; outside = total - in-window. Runs on
any node with the checkout (antemurale or tujestpolin), reads logs only:
```bash
cd ~/speed-run/modded-nanogpt && python3 - pr414-stratified <<'PY'
import glob, json, re, statistics as st, sys
step_re = re.compile(r"^step:(\d+)/\d+ (?:train_loss_per_token|val_loss):\S+ train_time:(\d+)ms")
fin_re = re.compile(r"final_val_loss=\S+ training_time_ms=(\d+)")
flag_re = re.compile(r"recompil|graph.?break|cache_size_limit|recompile_limit", re.I)
def read(path):
    t, fin, flags, served = {}, [], 0, "?"
    for line in open(path, errors="replace"):
        m = step_re.match(line)
        if m:
            t[int(m.group(1))] = int(m.group(2))
        fin += [int(x) for x in fin_re.findall(line)]
        flags += bool(flag_re.search(line))
        s = re.search(r"STRATIFIED_SOFTMAX run served=(\d+)", line)
        if s:
            served = s.group(1)
    if fin:
        t[max(t)] = fin[-1]
    return t, flags, served
rows = []
for p in sorted(glob.glob("logs/pairs/*/seed-*.json")):
    r = json.load(open(p))
    if r.get("label") != sys.argv[1] or r.get("status") != "complete":
        continue
    (tb, fb, _), (tc, fc, served) = read(r["baseline"]["console_log"]), read(r["candidate"]["console_log"])
    pts = sorted(set(tb) & set(tc))
    snap = lambda s: max(q for q in pts if q <= s)
    a, b, end = snap(825), snap(975), pts[-1]
    assert max(tb) == max(tc) == end, (p, max(tb), max(tc))
    d_in = (tc[b] - tc[a]) - (tb[b] - tb[a])
    d_tot = tc[end] - tb[end]
    base_s = r["baseline"]["training_seconds"]
    rows.append((r["seed"], d_in, d_tot - d_in, d_tot, 100 * d_in / 1000 / base_s))
    print(f"seed {r['seed']} ({p.split('/')[-2]}, cand {r['candidate']['commit'][:7]}): window {a}-{b - 1} "
          f"base {(tb[b] - tb[a]) / (b - a):7.2f} cand {(tc[b] - tc[a]) / (b - a):7.2f} ms/step | "
          f"in {d_in:+6d} ms ({d_in / (b - a):+6.2f} ms/step, {rows[-1][4]:+.3f}%) | out {d_tot - d_in:+6d} ms | "
          f"total {d_tot:+6d} ms (json {1000 * r['seconds_delta']:+.0f}) | flags b/c {fb}/{fc} served={served}")
if len(rows) > 1:
    for i, name in ((1, "in-window ms"), (4, "in-window % "), (2, "outside ms  "), (3, "total ms    ")):
        x = [row[i] for row in rows]
        print(f"n={len(x)} {name} mean {st.mean(x):+9.2f} SD {st.stdev(x):8.2f} SE {st.stdev(x) / len(x) ** 0.5:8.2f}")
PY
```
(The seed-999-only version of this breakdown is in commit 6807cde.)

## Microbenchmark: option 1 and where the window time goes (2026-12-01)
`tools/bench_stratified_ce.py` (9a0a1e7), RTX 5090, iters=30, real fineweb targets (~4224 distinct per microbatch). ms
per 16384-row microbatch; per step = x24.

| Config | GPU | + host | per step |
| --- | --- | --- | --- |
| A P=24576 LUT (#414) | 5.021 | 5.320 | 127.7 |
| E P=24576 plain | 5.007 | 5.307 | 127.4 |
| B P=8192 plain weighted (candidate) | 1.930 | 2.863 | 68.7 |
| C P=8192 LUT unweighted (ceiling) | 1.946 | 2.876 | 69.0 |
| D 6144 LUT + 2048 weighted (estimate) | | | 69.0 |

A parts: gather 0.067, upload 0.058, logit GEMM 1.886, CE 0.589, dX 1.706, dW 0.772, host 0.241. B parts: GEMM 0.647,
CE 0.254, dX 0.586, dW 0.377, host 0.872.
- The LUT gives no speed-up on the 5090 (CE 0.576 plain vs 0.589 LUT at 24576). Option 1 (LUT on the 6144 exact part)
  saves -0.3 ms/step = -0.04 s over 125 steps: dropped (coordinator, 2026-12-01).
- A-B: GPU only 74.2 ms/step (1.97x the measured 37.7), with upload + host 59.0 ms/step (1.56x). The kernels deliver the
  modelled GPU saving; the stratified host builder (0.872 vs 0.241 ms per microbatch, +15 ms/step) and ~21 ms/step more
  lost in the real step (likely the GPU waiting on the per-microbatch host build, upload and sync) eat about half.
- If the build left the critical path, the window would give ~59-74 ms/step = ~-7.4 to -9.3 s (~-1.0 to -1.3%), about
  0.95-1.2 mnat per 1% at +1.23 mnat. Next lever: async/prefetched or GPU-side set building (not agreed yet).

## Fast order: cheaper host set build (2026-12-01)
Question: does ranking only the top-8192 classes (an exact prefix of the stable class order) instead of a full stable
argsort make the host set build fast enough to matter? Knob `RTX_STRATIFIED_FAST_ORDER=1` (a4d4b6a; only with
`RTX_STRATIFIED_SOFTMAX=1`; sets byte-identical). Pre-set gate before the five pairs (label pr414-stratified-fastorder):
fast order < 0.7x of the full-sort build time.
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git switch pr-vocab-prune && git pull --ff-only && python -u tools/bench_stratified_ce.py --iters 30
```

### Result (2026-12-01, RTX 5090 tujestpolin, a4d4b6a, iters 30)
| Host set build per microbatch | ms | vs full sort |
| --- | --- | --- |
| record (#414) | 0.239 | |
| stratified, full stable sort | 0.886 | 1.00x |
| stratified, fast order | 0.641 | 0.72x |

Sets identical: True. Per step (24 microbatches): F (B with fast-order host) 63.3 ms vs B 69.2 vs A 127.7; GPU A-B
74.1 ms/step, unchanged; LUT no faster than plain (0.579 vs 0.589 ms).
- Gate failed narrowly (0.72x vs < 0.7x), so the five pairs were not run.
- Saving if the host is on the critical path: 5.9 ms/step = 0.74 s over 125 steps. The researcher had predicted ~13 ms/step
  from laptop timing; the node CPU sorts faster, so less was there to win.
- Projection: in-window -5.95 s -> about -6.7 s at best: below the go line (-7.0 s), at the kill line (-6.6 s), short of
  the price bar (-7.34 s).
- Decision (user, 2026-12-01): stop the build-time line; next test the 13,184-wide exact-part variant (researcher planning).

## X11136: a wider exact part, P=13184 (2026-12-01)
Question: the five pr414-stratified pairs cost +1.23 mnat; on #92 a 13,184-wide set (wider exact part) removed the loss
cost. Does the same hold on #414, and how much window saving is left? Knob `RTX_STRATIFIED_EXACT_IDS=11136` (b5585bf;
only with `RTX_STRATIFIED_SOFTMAX=1`): P=13184 = 11136 exact (incl `<copy>`) + 2048 weighted tail, w=19.12, steps
845-969, fast order off. Pre-registered (researcher): window -3.0 to -3.6 s (-0.42 to -0.50%), loss +0.3 mnat central
(-0.8 to +1.2). Bench gate: G GPU 2.6-3.2 ms/microbatch, A-G GPU >= 45 ms/step. 3-seed GO: loss <= +0.9 mnat AND
in-window <= -2.5 s; KILL: loss > +0.9 OR in-window > -1.5 s. 8xH100 five-seed gate: loss <= +0.5 mnat, in-window
<= -2.5 s, <= 1.2 mnat per 1% saved.
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git switch pr-vocab-prune && git pull --ff-only && python -u tools/run_pair.py --seeds 999 1000 1001 --label pr414-stratified-x11136 --candidate-env RTX_STRATIFIED_SOFTMAX=1 --candidate-env RTX_STRATIFIED_EXACT_IDS=11136
```

### Bench (2026-12-01, RTX 5090, b5585bf)
| Config | GPU ms/microbatch | + host | per step |
| --- | --- | --- | --- |
| A P=24576 LUT (#414) | | | 127.6 |
| G P=13184 weighted (11136 exact + 2048 tail) | 3.072 | 4.082 | 98.0 |

A-G: GPU only 46.7 ms/step (5.83 s over 125 steps; gate >= 45: passed), with host (full sort) 29.6 ms/step (3.70 s),
with fast order 34.1. Host build at 13184: full sort 0.945 ms, fast order 0.755 ms per microbatch.
- Anomaly: G's CE kernel takes 0.639 ms vs B (8192) 0.254 and A (24576 LUT) 0.588, ~0.23 ms above linear. Likely the
  partial last 2048-column load (13184 is not a multiple of 2048): ~5.5 ms/step, ~0.7 s/run. A multiple of 2048 (12288 =
  EXACT 10240; allowed, not a record width) would avoid it: a follow-up only if the loss holds.

### Result (2026-12-01, seeds 999-1003, baseline pr-baseline 4059ed7, candidate b5585bf)
Cluster: `logs/pairs/20261201T144453Z` (seeds 999, 1000, 1001), `logs/pairs/20261201T161541Z` (1002, 1003). Seeds
1002-1003 ran with the same command, `--seeds 1002 1003`.

| Seed | Baseline loss / s | Candidate loss / s | Loss delta | In-window (825-974) | Total | Recompiles |
| --- | --- | --- | --- | --- | --- | --- |
| 999 | 3.296633 / 715.6 | 3.297265 / 709.2 | +0.632 mnat | -4.716 s (-0.659%) | -6.4 s | 0/0 |
| 1000 | 3.296021 / 711.8 | 3.295310 / 710.2 | -0.711 mnat | -3.687 s (-0.518%) | -1.6 s | 0/0 |
| 1001 | 3.294419 / 714.8 | 3.294344 / 710.8 | -0.075 mnat | -4.185 s (-0.585%) | -4.0 s | 0/0 |
| 1002 | 3.297953 / 707.5 | 3.297726 / 704.6 | -0.227 mnat | -3.307 s (-0.467%) | -2.9 s | 0/0 |
| 1003 | 3.294304 / 712.2 | 3.294848 / 713.9 | +0.544 mnat | -4.599 s (-0.646%) | +1.7 s | 0/0 |
| Mean +/- SD | | | +0.033 +/- 0.560 mnat (SE 0.250) | -4.099 +/- 0.599 s (SE 0.268; -0.575 +/- 0.082%) | -2.64 +/- 3.00 s (SE 1.34) | |

Proof lines OK on seeds 999-1001 (`P=13184 (11136 exact + 2048 tail, w=19.12)`, `fast_order=off`, `served=3000`, grown
0); for 1002-1003 the user reported recompiles only.
- Loss: +0.03 mnat, t 0.13: no measurable cost. 95% CI -0.66 to +0.73 mnat; mean + 2 SE +0.53. The forecast (+0.3
  central, -0.8 to +1.2) holds.
- Window: -4.10 s, t -15, every seed between -3.3 and -4.7 s; beats the forecast (-3.0 to -3.6 s). Total time is noisy
  (outside the window +1.46 +/- 3.02 s; seed 1003 +6.3 s outside, where the code is the same): judge on the window.
- Price: 0.06 mnat per 1% saved; 0.93 at mean + 2 SE loss; 1.06 with the window also 2 SE smaller. Bar 1.2: passes.
- Pre-registered 8xH100 five-seed gate (loss <= +0.5 mnat, in-window <= -2.5 s, <= 1.2 mnat per 1%): PASSES. The loss
  line passes on the mean; at 2 SE (+0.53) it would sit just over +0.5 (one-sided chance the true loss exceeds +0.5:
  ~7%).
- vs 8192 (five seeds, in-window -5.95 s, loss +1.23 +/- 0.26 SE): loss -1.20 mnat (SE 0.36, t -3.3, Welch p 0.011) for
  1.85 s (~0.26%) less window. 8192's extra cut costs ~4.6 mnat per 1%, four times the bar: the narrow exact part was
  the loss source. Same pattern as the #92 port (13184 there: -1.19 mnat / -1.58% over 3 seeds).
- Real vs bench: -4.10 s over 125 steps = 32.8 ms/step, between the bench's host-included (29.6) and GPU-only (46.7)
  figures.

### What it means for 8xH100 (2026-12-01)
- Time: -0.575% x 0.62 (the one transfer point, #403 on #92) = -0.36%, ~-0.11 s on #414's 29.858 s. The researcher's
  model gives -0.17 to -0.28 s. Either way small: about a third of #403's -0.53 s on #92.
- Loss: x 0.62 gives ~+0.02 mnat, ~+0.33 at 2 SE. #414's margin under 3.28 is 1.31 mnat (val 3.27869 +/- 0.00144,
  n=16), so 0.98-1.29 mnat stays.
- Rule 2 (one-sided t-test that the mean is < 3.28, p < 0.01, every run counts), with per-run SD 1.14-1.44 mnat (#403's
  pool and #414's runs): the expected p reaches 0.01 at ~8-10 runs if the loss change is +0, ~11-15 at +0.3, ~14-21 at
  +0.5. 18 candidate runs cover up to ~+0.45. Rule 4 (Welch, faster than same-node #414 runs) is easy: at -0.11 s with
  #403's pool SDs (0.042 / 0.017 s) 18 + 9 runs give t ~9.
- Price on 8xH100: -0.11 s for +0.33 mnat at 2 SE = ~320 ms per mnat (bar 120-250: passes); un-scaled port loss +0.53:
  ~200 ms per mnat (inside the band).
- No 8xH100 code exists for this: the knob is port-only (`portable/`, `train_gpt_rtx.py`). The H100 tree
  (experiment/vocab-prune-h100) is #403 on #92, not #414.

### Open items (2026-12-01)
- CE partial-load anomaly at 13184 (~0.23 ms per microbatch, ~0.7 s/run on the port; see "Bench" above). 13184 is not a
  multiple of 2048.
- EXACT_IDS=10240 -> P=12288 (a multiple of 2048, not a record width): `width_of(10240)` = 12288 is accepted (checked on
  CPU, 2026-12-01). `tools/bench_stratified_ce.py` hard-codes config G at 13184 (`exact_ids=11136`), so benching 12288
  needs a small engineer change (an `--exact-ids` flag); the pair runs without one.
- Two possible next steps, the user's choice: (a) an 8xH100 pool of X11136 on #414 (engineer build first); (b) a 5090
  3-seed screen of EXACT_IDS=10240:
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch pr-vocab-prune && git pull --ff-only && python -u tools/run_pair.py --seeds 999 1000 1001 --label pr414-stratified-x10240 --candidate-env RTX_STRATIFIED_SOFTMAX=1 --candidate-env RTX_STRATIFIED_EXACT_IDS=10240 2>&1 | tee logs/pair-pr414-stratified-x10240.console.txt
```
