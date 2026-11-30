# n residual streams without mixing: ceiling probe (Phase 3)

Branch: `experiment/hc-streams`, directly from frozen `baseline` (`5be1ba0`). User decision 2026-11-29:
"build the full mHC with 4 real streams with no mixing, loss only, unfused. One pair (about 30 min)
tells us the real ceiling". Spec: the researcher's (AGENTS.md handoff, 2026-11-29). Sources: mHC
(arXiv 2512.24880, eq. 7-8, Table 1), Hyper-Connections (arXiv 2409.19606). cmHC's no-mixing variant is
assumed to be mHC with H_res = I and dynamic H_pre / H_post (only its abstract was readable).

**Status (2026-11-30): PARKED** by the stage-0 rule the user registered before the run (docs 8c49007,
AGENTS.md eeabff1). The compiled bandwidth floor of 4 streams is 8.14% port time, above the 2.6% that P2's
-6.15 mnat can pay for, so no implementation of P2 can pay on the port; stage A is not built. See "Stage 0
result" at the end. History below.

P2 (n = 4, per-token weights, all layers) is confirmed over seeds 999 and 1000:
-6.150 +/- 0.263 mnat SD (SE 0.19), time +54.11 +/- 0.26% SD; the gain is real, as built it is far too slow.
Ablation (user, 2026-11-30: subtract pieces from P2, keep the per-token weights), both seed 999 and both
BETWEEN by the pre-registered rule (KEEPS <= -4.5, LOSES >= -2 mnat), so the rule calls for a second seed of
each: n = 2 all layers -2.576 mnat / +29.08%; n = 4 layers 0-6 only -3.363 mnat / +37.74%. Neither found a
cheap piece that holds most of the gain: cost and gain both scale with streams x streamed sublayers, so every
config costs 9-11% port time per mnat (break-even 0.43%). Continuing, and how, is the user's decision. Not
yet seen: proof lines and gate memory of the ablation pairs, and whether `tests/check_hc_equivalence.py` was
run. See "Seed-999 pair", "Seed 1000", "Learned gates", "n = 2" and "Layers 0-6" below. Next (user
2026-11-30, make P2 fast): stage 0, a bandwidth-floor microbenchmark with a registered PARK / BUILD_STAGE_A
rule, see "Stage 0" at the end.

First smoke (85b07c1, 2026-11-29) failed the headroom check: peak allocated 22.01 GiB (under the 29.5
stop), reserved 26.23, outside 4.80, headroom 0.32 GiB. Cause: the gate initialized CUDA before the trainer
set `PYTORCH_ALLOC_CONF=expandable_segments:True`, so the gate (not the training run) ran without
expandable segments: ~4.2-4.5 GiB of slack on every gate run, the knob off too (AttnRes smoke 2026-10-22:
20.01 / 24.48 / 4.79 -> 2.08 GiB; full runs: 19.99 / 20.76 / 4.79 -> 5.81 GiB). Fixed in the gate
(`configure()` sets it, 0e3f8d5); the user then ran the pair.

## Pre-registered rule (2026-11-29, before any GPU run)

One same-allocation pair, seed 999, loss only (`tools/run_pair.py`, label `hc-streams-4`,
`RTX_HC_STREAMS=4`). Loss delta = candidate - baseline final validation loss.
- Go if loss delta <= -7 mnat (-0.007).
- Kill if loss delta is worse than -3 mnat (> -0.003).
- Between (-7, -3] mnat: inconclusive, to the user.
- Time is recorded, not judged (unfused probe; researcher's guess +10-25%).
- Memory stop: if the smoke run's peak allocated memory is > 29.5 GiB, stop and report; do not change the
  microbatch, add checkpointing or improvise.

## What the knob does

`RTX_HC_STREAMS=n` (0 = off, the record's path; 2-8 allowed, 1 rejected; the probe uses 4).
`track_1_short/portable/config.py`, helpers in `track_1_short/perf/hyper_streams.py`, wiring in
`track_1_short/model/gpt.py` (every forward change under `if self.hc_n:`), optimizer table entries in
`track_1_short/training.py` (only when the model has hc_* parameters).

- State X: (n, B, T, D) bf16, n materialised copies of the residual after the layer-0 bigram injection
  (cache[0] unchanged). Readout R(X) = mean over streams, fp32 accumulation.
- 17 compute sublayers: 0a 0m 1a 1m 2a 2m 3a 3m 4m 5a 5m 6m 8a 8m 9m 10a 10m (8m = MLP + parallel MLP,
  one output). 15 read the streams; 8a and 10a keep reading norm(cache[7]) and only write.
- Per sublayer s, from its input state X (before the resid scaling): rstd = rsqrt(mean_{n,D} X^2 + eps),
  h = rstd * einsum('nbtd,ndk->btk', X, phi_s); H_pre = sigmoid(alpha_s[0] h[:n] + b_pre),
  H_post = 2 sigmoid(alpha_s[1] h[n:] + b_post).
- Read u = sum_j H_pre_j X_j, then the record's code (norm, rms_norm_with_head, fp8 quantize, parallel-MLP
  input sharing). Write X <- r X + H_post y, r = the record's resid lambda on every stream (H_res = r I),
  y = the record's added term (attn_out with o_gain; mlp_out with fold_p in fp8; p * mlp_out in bf16; 8m
  plus the parallel output; mu[9] attn_out and mu[13] mlp_out on layer 10).
- Every other site broadcasts over the streams (x0 / n-gram injections, layer-7 rescale, scale-only rows
  4a 7a 7m 9a, layer-6 skip, layer-10 MUDD recombination, mu[11] n-gram); every value use of the residual
  reads R(X) (cache[3], cache[7], cache[9], the layer-4 post gate, forward_mudd and mu[2] x at layer 10,
  the post-loop MUDD x).
- Parameters (n = 4: 417,962): hc_phi [17, n, 768, 2n] bf16 zeros; hc_alpha [17, 2] fp32 0.01; hc_bias
  [17, 2n] fp32, pre half logit(0.7) on stream (s mod n) and logit(0.1) elsewhere, post half 0. Adam,
  replicated: hc_bias as post_lambdas (0.9/0.95, lr_mul 1, wd 0), hc_phi as mudd_w2 (0.9/0.99, lr_mul
  0.25, default wd), hc_alpha as _mudd_gate_scale (0.9/0.99, lr_mul 0.1, wd 0); next to post_lambdas in
  scatter_order and work_order.
- Proof line at startup: `RTX_HC_STREAMS=4 hc_last_layer=10 hc_sublayers=17 hc_reads=15 hc_params=417962
  init=replicate readout=mean h_res=identity` (`hc_last_layer=` added with the layer-range knob; runs before
  it printed the same line without it). After the final validation (off the clock): one `HC_STREAMS
  sublayer=.. pre=.. post=.. alpha=..` line per active sublayer (sigmoid(b_pre), 2 sigmoid(b_post), alpha).

Accepted judgment calls (researcher, accepted by the user as the default): mean readout instead of HC's
sum (the n = 1 equivalence at init); rotating 0.7 / 0.1 H_pre biases to break the stream symmetry.
Engineer's reading of one detail: 10a's H_post comes from X after the layer-10 MUDD recombination (the
state right before its mu[8] scaling); 8a's from the layer input (no change in between).

Facts the tests pinned down (not decisions):
- At init phi = 0, so h = 0: alpha gets no gradient until phi moves; H_pre gets ~0 gradient while the
  streams are identical (norm() is scale-invariant). H_post gets real, stream-dependent gradients.
- The last write (10m) has no later read, and the mean readout weighs every stream alike, so its b_post
  gradients are equal across streams at init. Late sublayers (10a) differ only partly (one later read).

## Tests

CPU (`tests/test_hc_streams.py`, 29 tests; 50 with the layer-range classes, suite 83/83): knob parsing; knob off builds no hc_* parameters and the
record's optimizer table; coefficients vs flatten -> RMSNorm -> matmul (fp64, 1e-12); read / write /
readout vs hand loops, gradcheck; a toy net with gpt.py's wiring reproduces the n = 1 net to 1e-12 for
any positive H_pre (and H_post = 1/n does not); symmetry break after one backward; aot_eager fullgraph
trace equals eager; GPT.forward itself in fp64 with plain-torch kernel stand-ins (training and validation
paths) reproduces the knob-off forward to 1e-12; every forward change sits under `if self.hc_n`; the gate
keeps RTX_HC_STREAMS through its RTX_* wipe and sets the trainer's PYTORCH_ALLOC_CONF before CUDA starts.

GPU (the user runs these, in order, inside tmux on the 5090 allocation; never on the laptop):

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/hc-streams && git pull --ff-only && (git show-ref --verify --quiet refs/heads/baseline || git branch baseline origin/baseline)
# 1. Smoke gate (warmup of every graph, 2 updates, validation). Pass: proof line, CHECK HC_STREAMS, RTX5090_CHECK status=pass.
RTX_HC_STREAMS=4 python -u tests/check_rtx5090.py --seed 999 2>&1 | tee logs/smoke-hc-streams-4.console.txt
grep -E "RTX_HC_STREAMS=4 hc_sublayers|CHECK HC_STREAMS|peak memory|RTX5090_CHECK" logs/smoke-hc-streams-4.console.txt
# 2. One-off equivalence at init (knob off vs on, same weights, compiled training forward). Pass: HC_EQUIVALENCE status=pass.
python -u tests/check_hc_equivalence.py --seed 999 --streams 4 2>&1 | tee logs/hc-equivalence-4.console.txt
# 3. The pair (runs the gate again, then baseline and candidate, seed 999).
python -u tools/run_pair.py --seeds 999 --label hc-streams-4 --candidate-env RTX_HC_STREAMS=4 2>&1 | tee logs/pair-hc-streams-4.console.txt
```

Stop after step 1 if `peak memory allocated` is above 29.5 GiB (30,208 MiB) and report it.

## Layer range: RTX_HC_STREAMS_LAST_LAYER (built 2026-11-30)

Ablation step 2 (user, 2026-11-30): keep the per-token read / write weights, but only in the early layers.
`RTX_HC_STREAMS_LAST_LAYER=L` (default 10 = all layers, bit-identical to the code before the knob; 0-10;
needs `RTX_HC_STREAMS`; 7 = 6 as `RTX_HC_DELTA_LAST_LAYER`, since layer 7 only rescales and injects, which
commute with the mean). Target config: n = 4, L = 6.
- Layers 0..L run the n-stream code unchanged (coefficients, read, write per sublayer; cache[3] and the
  layer-4 post gate read R(X); the layer-6 skip broadcasts cache[3]). Right after layer L (after its MLP
  write and cache snapshot) X collapses to R(X) = the mean, the existing readout.
- Layers L+1..10 run the record's single-stream code: `scale` / `scale_add` residual fusions, fp8 fold_p,
  the parallel MLP's own add, the layer-7 rescale, cache[7] / cache[9], layer-10 MUDD and the post-loop
  mix on x itself. In forward() every stream branch tests `hc_live = bool(self.hc_n) and i <= hc_last_layer`.
- Only the active sublayers get parameters: L = 6 has 12 (0a..6m, the first 12 rows of the default, same
  init), all reading; n = 4: 295,032 params. 8a / 10a stay write-only when L reaches them (L 8: 14 / 13
  reads; 9: 15 / 14; 10: 17 / 15).
- The last live write (6m at L = 6) still writes per stream; after the mean it acts as a per-token gain
  mean(H_post) on 6m's output, and its b_post gradients are equal across streams (as 10m's at L = 10).
- Proof line: `RTX_HC_STREAMS=4 hc_last_layer=6 hc_sublayers=12 hc_reads=12 hc_params=295032 init=replicate
  readout=mean h_res=identity`; the gate (`tests/check_rtx5090.py`) keeps the knob through its RTX_* wipe,
  expects this line and prints `CHECK HC_STREAMS grad hc_bias=(12,8) ...`. Report lines: 12 (0a..6m).

Tests (CPU, `tests/test_hc_streams.py`): the default and an explicit 10 are bit-identical (also checked
one-off against 06da396: fp64 GPT.forward outputs and every gradient, train and eval, knob off and on with
random hc parameters, 82 tensors, 0 bitwise differences); L = 6 runs coefficients / read / write 12 times and
readout 3 times (cache[3], post gate, collapse), then no stream op, and layer 7 sees one (B, T, D) stream;
with only 6m live, the L = 6 output equals the knob-off model run from the same collapsed x at layer 7
(1e-12, train and eval); at init L = 6 reproduces the record forward; 7 = 6; knob range and the gate.

Run (done 2026-11-30, result in "Layers 0-6" below). Rule (user 2026-11-30, before either result, same for hc-streams-2): seed 999; KEEPS the gain if loss delta <= -4.5 mnat; LOSES it if >= -2 mnat; between = second seed; time recorded, not judged.

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/hc-streams && git pull --ff-only
# Smoke. Pass: the proof line above, CHECK HC_STREAMS grad hc_bias=(12,8), RTX5090_CHECK status=pass.
RTX_HC_STREAMS=4 RTX_HC_STREAMS_LAST_LAYER=6 python -u tests/check_rtx5090.py --seed 999 2>&1 | tee logs/smoke-hc-streams-4-l6.console.txt
# Pair (runs the gate again first).
python -u tools/run_pair.py --seeds 999 --label hc-streams-4-l6 --candidate-env RTX_HC_STREAMS=4 --candidate-env RTX_HC_STREAMS_LAST_LAYER=6 2>&1 | tee logs/pair-hc-streams-4-l6-seed-999.console.txt
```

## Seed-999 pair (2026-11-29)

Question: with 4 streams and no mixing, how much loss does the record leave on the table (the ceiling)?

```bash
python -u tools/run_pair.py --seeds 999 --label hc-streams-4 --candidate-env RTX_HC_STREAMS=4 2>&1 | tee logs/pair-hc-streams-4.console.txt
```

### Result (2026-11-29, seed 999, 85b07c1 + gate fix 0e3f8d5, Sarmata RTX 5090, same allocation)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| RTX_HC_STREAMS=4 | 3.295381 / 837.477 | 3.289045 / 1292.178 | -0.006336 | +454.7 s (+54.29%) |

W&B: `baseline-for-hc-streams-4-1gpu-seed-999`, `hc-streams-4-1gpu-seed-999`.

- Rule: inconclusive (-6.34 mnat is inside (-7, -3]); the user decides. Against the port's paired-delta
  SD of 0.45-1.36 mnat, the gain is 4.7-14 SD from zero (real), but -7 is only 0.5-1.5 SD away. A second
  seed is what could move it across -7 or back toward -3.
- Compared with: P1 per-group decay (resid-groups) -0.41 +/- 1.36 mnat over 3 seeds, Kill; this is about
  15x more loss gain. The cmHC paper's 124M no-mixing gain was -73.2 mnat against a plain 1-stream nanoGPT;
  the record keeps about 9% of that headroom (it already has MUDD, skips, resid lambdas and injections).
- Time: +54.3% against the researcher's +10-25%. Not profiled; likely sources are the unfused 4-D bf16
  state (every read, write and broadcast touches n = 4 copies of the residual), the per-sublayer einsum
  plus rstd over n * D on 17 sublayers, and their backward. Treat it as the cost of this implementation,
  not of the idea.
- Price: -6.34 mnat is worth +2.7% port time at 0.43%/mnat, or 0.76-1.58 s on 8xH100 at 120-250 ms/mnat
  (1.9-3.9% of the 40.2 s same-node record). DeepSeek-V4's fused mHC overhead of 6.7% (arXiv 2606.19348)
  would need about 16 mnat on the port, or 11-22 mnat on 8xH100, at this pricing. The measured +54.3% is
  about 8x that fused overhead and about 20x the break-even.
- Not checked yet: the post-fix gate's peak memory, and whether `tests/check_hc_equivalence.py` was run.

## Seed 1000 (2026-11-30)

Question: does the -6.3 mnat of seed 999 reproduce on a second seed? Same setup (85b07c1 + 0e3f8d5,
`RTX_HC_STREAMS=4`, per-token read and write weights, all layers, h_res = identity, unfused).

```bash
python -u tools/run_pair.py --seeds 1000 --label hc-streams-4 --candidate-env RTX_HC_STREAMS=4
```

### Result (2026-11-30, seeds 999-1000, 85b07c1 + gate fix 0e3f8d5, Sarmata RTX 5090, same allocation per pair)

| Seed | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| 999 | 3.295381 / 837.477 | 3.289045 / 1292.178 | -0.006336 | +454.7 s (+54.29%) |
| 1000 | 3.295132 / 843.205 | 3.289168 / 1297.909 | -0.005964 | +454.7 s (+53.93%) |
| Mean +/- SD | | | -0.006150 +/- 0.000263 | +54.11 +/- 0.26% |

Seed 1000: `logs/pairs/20261130T143647Z/seed-1000.json` (cluster; console log name not reported). W&B:
`baseline-for-hc-streams-4-1gpu-seed-1000`, `hc-streams-4-1gpu-seed-1000`.

- Reproduced: seed 1000 is 0.37 mnat from seed 999. SE of the mean 0.19 mnat (n = 2, so the SD itself is
  rough); the mean is 33 SE from zero and about 4.5 SE short of -7. By the rule still inconclusive; the user
  confirmed P2 (2026-11-30).
- Time is just as stable: +454.7 s in both pairs. The baselines differ by 5.7 s (837.5 vs 843.2), inside
  the ~15 s session drift; pair-internal comparison removes it.
- Compared with: static n = 4 all layers (hc-delta row 4, seed 999) -1.166 mnat for +12.3%; the
  per-token weights carry most of P2's gain. Price at -6.15 mnat: +2.6% port time, or 0.74-1.54 s on
  8xH100 (120-250 ms/mnat); the measured +54% is about 20x the break-even.
- Next (user, 2026-11-30): ablate from P2, keeping the per-token weights. First n = 2 all layers
  (`--candidate-env RTX_HC_STREAMS=2`, label `hc-streams-2`, seed 999, no build); then layers 0-6 only
  (needs a layer-range knob).

### Learned gates (seed 999, end of training)

Source: the 17 `HC_STREAMS sublayer=..` lines after the final result in
`logs/pair-hc-streams-4.console.txt` (the first 17 such lines in that file are the smoke gate, near init).
They show only the static parts: pre = sigmoid(b_pre), post = 2 sigmoid(b_post), and alpha. The per-token
part alpha * h (h from phi, which started at zero) comes on top and is not printed.

| Sublayer | Read favourite (init) | Favourite / next read | Write mean | Write max / min | alpha pre / post |
| --- | --- | --- | --- | --- | --- |
| 0a | 1 (1) | 0.757 / 0.148 | 1.059 | 1.35 | 0.0635 / 0.0342 |
| 0m | 2 (2) | 0.685 / 0.097 | 0.769 | 1.79 | 0.0488 / 0.0509 |
| 1a | 3 (3) | 0.614 / 0.132 | 0.976 | 1.29 | 0.0682 / 0.0474 |
| 1m | 4 (4) | 0.720 / 0.087 | 0.817 | 1.31 | 0.0483 / 0.0476 |
| 2a | 1 (1) | 0.665 / 0.136 | 0.994 | 1.36 | 0.0895 / -0.0425 |
| 2m | 2 (2) | 0.667 / 0.137 | 0.818 | 1.12 | 0.0562 / 0.0418 |
| 3a | 3 (3) | 0.689 / 0.123 | 1.028 | 1.26 | 0.0712 / 0.0526 |
| 3m | 4 (4) | 0.738 / 0.102 | 0.797 | 1.37 | 0.0642 / 0.0411 |
| 4m | 1 (1) | 0.616 / 0.122 | 0.733 | 2.05 | 0.0854 / 0.0499 |
| 5a | 2 (2) | 0.693 / 0.108 | 1.091 | 1.24 | 0.0746 / 0.0621 |
| 5m | 3 (3) | 0.656 / 0.112 | 0.833 | 1.25 | 0.0525 / 0.0464 |
| 6m | 4 (4) | 0.669 / 0.113 | 0.878 | 1.12 | 0.0882 / 0.0402 |
| 8a | write only | 0.700 / 0.100 (unused) | 1.012 | 1.05 | 0.0100 / -0.0613 |
| 8m | 2 (2) | 0.683 / 0.101 | 0.852 | 1.05 | 0.0525 / 0.0385 |
| 9m | 3 (3) | 0.676 / 0.101 | 0.822 | 1.07 | 0.0942 / 0.0390 |
| 10a | write only | 0.700 / 0.100 (unused) | 1.023 | 1.18 | 0.0100 / -0.0246 |
| 10m | 1 (1) | 0.667 / 0.113 | 0.899 | 1.00 | 0.0340 / 0.0384 |

Init: read 0.7 on stream (s mod 4) and 0.1 elsewhere (favourite / next = 7.0), write 1.0, alpha 0.01.

- Partial specialisation, not a collapse. Write weights differ within a sublayer by 1.12-2.05x in layers
  0-6 (4m stream 3 = 0.45 vs 0.92; 0m stream 4 = 0.51 vs 0.92; 0a 1.24 vs 0.92), and only 1.05-1.07x in
  8m and 9m. 10m is exactly equal, as expected: it is the last write and the mean readout weighs every
  stream alike, so its gradients are equal across streams.
- Static read routing stayed where the init put it. The favourite is still the init's favourite on all 15
  read sublayers, at 0.61-0.76 against 0.07-0.15 for the others (favourite / next 4.6-8.3, init 7.0). Only
  the ratios matter where a norm follows the read (it is scale-invariant). 8a and 10a keep exactly
  0.700 / 0.100 and pre alpha 0.0100: they read the cache, so these get no gradient. This confirms the
  wiring.
- Writes split by sublayer kind: MLP write means 0.73-0.90 (average 0.82), attention 0.98-1.09 (average
  1.03). This is the static gate only. A uniform scale across streams can be traded against the record's
  own scalars (resid lambdas, o_gain, fold_p), so it does not by itself mean that MLP outputs got smaller.
- On the 15 read sublayers alpha_pre is now 0.034-0.094 (3.4-9.4x its 0.01 init). alpha gets no gradient
  until phi moves, so phi is non-zero and the per-token routing is active. Its size is unknown: it is
  alpha times h, and phi's size is not printed. The sign of a post alpha (negative on 2a, 8a and 10a) means
  nothing alone, because phi's sign can absorb it.
- Takeaway: the streams carry different content (unequal early writes), but the static read routing is the
  init's rotation. How much of the -6.3 mnat comes from per-token routing, and how much from simply having
  4 differently weighted copies, these lines cannot say.

## n = 2 (2026-11-30)

Question (ablation step 1): keep the per-token read / write weights on all layers, but use 2 streams
instead of 4. Does P2's gain survive? Rule (user 2026-11-30, before the result; AGENTS.md 304e777, docs
37b1d33): judged against P2's mean -6.15 mnat; KEEPS the gain if <= -4.5 mnat; LOSES it if >= -2 mnat;
between = second seed; time recorded, not judged.

```bash
python -u tools/run_pair.py --seeds 999 --label hc-streams-2 --candidate-env RTX_HC_STREAMS=2
```

### Result (2026-11-30, seed 999, Sarmata RTX 5090, same allocation)

Code: b19391f with `RTX_HC_STREAMS_LAST_LAYER` at its default 10, or the earlier code (bit-identical);
the exact commit was not pasted (it is `candidate.commit` in the JSON).

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| RTX_HC_STREAMS=2 | 3.293988 / 842.907 | 3.291412 / 1088.058 | -0.002576 | +245.2 s (+29.08%) |

Pair: `logs/pairs/20261130T153249Z/seed-999.json` (cluster). W&B: `baseline-for-hc-streams-2-1gpu-seed-999`,
`hc-streams-2-1gpu-seed-999`.

- Rule: between (-4.5, -2) mnat, so a second seed (1000, same label). -2.576 is only 0.58 mnat past the
  LOSES line and 1.92 mnat short of KEEPS; against a cross-pair SD of about 0.6-1.9 mnat, one seed cannot
  place it on either side.
- Against P2 (n = 4, mean of two seeds): kept 42% of the -6.15 mnat for 54% of the +54.11% time. The gap is
  3.57 mnat, about 1.9-6 cross-pair SD (one seed against two). Halving the streams lost more than half of
  the gain on this seed.
- Time is about proportional to n: 122.6 s per stream here, 113.7 s at n = 4. Price: 11.3% port time per
  mnat (P2 8.8%, static n = 4 hc-delta 10.6%, break-even 0.43%); -2.58 mnat pays for +1.1% port time.
- Compared with static weights (hc-delta, seed 999): n = 4 all layers -1.166, n = 2 layers 0-6 -1.085.
  Per-token n = 2 is 1.4 mnat better than static n = 4 on one seed each (inside about 1-2 cross-pair SD).
- Anomaly: this baseline (3.293988) is 0.7-1.4 mnat below the other seed-999 baselines of Phase 3
  (3.294643-3.295381); same-seed reruns vary ~1 mnat, so it is inside the usual spread, but the delta is
  measured against a good baseline. Not yet seen: the proof line (expected `RTX_HC_STREAMS=2
  hc_last_layer=10 hc_sublayers=17 hc_reads=15 hc_params=104550 ...`, params computed from the shapes),
  the gate's peak memory.

Second seed, by the rule (inside tmux on the 5090 allocation):

```bash
python -u tools/run_pair.py --seeds 1000 --label hc-streams-2 --candidate-env RTX_HC_STREAMS=2 2>&1 | tee logs/pair-hc-streams-2-seed-1000.console.txt
```

## Layers 0-6 (2026-11-30)

Question (ablation step 2): keep 4 streams and the per-token read / write weights, but only in layers 0-6
(12 of 17 sublayers, 0a..6m), collapse to the mean after layer 6, then the record's single-stream path.
Does P2's gain survive? Same rule as n = 2 (user 2026-11-30, before either result; AGENTS.md 304e777, docs
37b1d33): judged against P2's mean -6.15 mnat; KEEPS if <= -4.5 mnat; LOSES if >= -2 mnat; between =
second seed; time recorded, not judged. The smoke passed (reported by the user).

```bash
python -u tools/run_pair.py --seeds 999 --label hc-streams-4-l6 --candidate-env RTX_HC_STREAMS=4 --candidate-env RTX_HC_STREAMS_LAST_LAYER=6 2>&1 | tee logs/pair-hc-streams-4-l6-seed-999.console.txt
```

### Result (2026-11-30, seed 999, b19391f or later, Sarmata RTX 5090, same allocation)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| RTX_HC_STREAMS=4, LAST_LAYER=6 | 3.294809 / 843.034 | 3.291446 / 1161.177 | -0.003363 | +318.1 s (+37.74%) |

Pair: `logs/pairs/20261130T163339Z/seed-999.json` (cluster; the exact commit is `candidate.commit` there,
not pasted). W&B: `baseline-for-hc-streams-4-l6-1gpu-seed-999`, `hc-streams-4-l6-1gpu-seed-999`.

- Rule: between (-4.5, -2) mnat, so a second seed (1000, same label). -3.363 is 1.14 mnat short of KEEPS
  and 1.36 past LOSES; against a cross-pair SD of about 0.6-1.9 mnat, one seed cannot place it.
- Against P2 (mean of two seeds): kept 55% of the -6.15 mnat for 70% of the +54.11% time, on 71% of the
  sublayers (12 of 17). The 5 late sublayers (8a 8m 9m 10a 10m) carry the other 2.79 mnat, about 45%
  (0.56 mnat per late sublayer against 0.28 per early one; one seed against two, so only a hint). The
  learned gates had split writes up to 2.05x in layers 0-6 and only ~1.05x late, yet the late layers still
  carry a large share: unequal static writes do not mark where the gain is.
- Time per streamed sublayer is the same as in P2: 26.5 s here, 26.7 s in P2 (318.1 / 12, 454.7 / 17).
  The collapse and the record's path for layers 7-10 cost nothing extra.
- Baseline 3.294809 / 843.0 s sits inside the Phase 3 seed-999 baselines (3.293988-3.295381); no anomaly in
  the pasted numbers. Not yet seen: the candidate's proof line (expected `RTX_HC_STREAMS=4 hc_last_layer=6
  hc_sublayers=12 hc_reads=12 hc_params=295032 ...`) and the gate's peak memory.

### Ablation so far (seed 999 unless noted; loss judged against P2's mean)

| Config | Per-token | Streams | Layers | Loss delta (mnat) | Time | % time per mnat |
| --- | --- | --- | --- | --- | --- | --- |
| P2, hc-streams-4 (seeds 999, 1000) | yes | 4 | all (17) | -6.150 +/- 0.263 SD | +54.11% | 8.8 |
| hc-streams-2 | yes | 2 | all (17) | -2.576 | +29.08% | 11.3 |
| hc-streams-4-l6 | yes | 4 | 0-6 (12) | -3.363 | +37.74% | 11.2 |
| static n = 4, hc-delta row 4 | no | 4 | all | -1.166 | +12.3% | 10.6 |

- Cost per stream x streamed sublayer is flat: 6.69 s (P2), 7.21 s (n = 2), 6.63 s (l6), about 0.8% of the
  baseline each. Gain per stream x sublayer is roughly flat too: 0.090, 0.076, 0.070 mnat. So every
  per-token config prices at 9-11% port time per mnat, 20-26x the 0.43% break-even, and no ablation on
  this code can reach it. Only a faster implementation changes the price.
- The gain is spread over all layers (late layers are not free) and needs 4 streams (n = 2 kept 42%).
  Per-token weights matter more than width: static n = 4 kept 19%.
- Price to beat: P2's -6.15 mnat pays for +2.6% port time, or 0.74-1.54 s on 8xH100 (120-250 ms/mnat,
  1.8-3.8% of 40.2 s). P2 runs +54% unfused with H_res = I; DeepSeek-V4's fused mHC costs 6.7%.

Second seeds, by the rule (inside tmux on the 5090 allocation; the user decides whether to run them):

```bash
python -u tools/run_pair.py --seeds 1000 --label hc-streams-4-l6 --candidate-env RTX_HC_STREAMS=4 --candidate-env RTX_HC_STREAMS_LAST_LAYER=6 2>&1 | tee logs/pair-hc-streams-4-l6-seed-1000.console.txt
```

## Stage 0: bandwidth floor (2026-11-30)

The user chose to make P2 fast (2026-11-30). Stage 0 asks, before any build, whether any implementation can
pay: a GPU microbenchmark, no training, ~5 min (mostly compiles): `tools/bench_hc_floor.py`. Per sublayer,
forward + backward (autograd.grad w.r.t. every input), eager and compiled (dynamic=False, fullgraph), each
timed as one CUDA-graph replay with L2 flushed before it, median of 200; shapes 16,384 tokens x 768, bf16,
B = 1:
- record: the record's stream ops, norm(x) and scale(r, x) + y (perf/residual_fusion.py, fp8 path);
- p2: the branch's ops, coefficients, norm(read(X)), write(X) (perf/hyper_streams.py), n = 4;
- touch: X * 0.9 on 1 and 4 streams (read + write forward, read + write backward). touch4 - touch1 is the
  floor of moving 3 extra bf16 streams, which no implementation avoids.
Projection: extra us x 17 sublayers x 20,060 microbatches against 41.9 ms per microbatch (840.5 s). A lower
bound: P2's other n-wide ops (injections, cache readouts, layer-6 skip, MUDD recombination) are not counted.

RULE (user approved 2026-11-30, before running): on the compiled touch floor,
- > 2.6% port time (-6.15 mnat x 0.43%/mnat, break-even): fast P2 cannot pay on the port: PARK, do not
  build stage A;
- <= 2.6%: build stage A, `RTX_HC_STREAMS_IMPL` = 1 lean exact | 2 fused Triton. Stage A's rule: Go to
  stage B if loss <= -4.6 mnat and time% <= 0.43 x |mnat|.
Researcher's expectation: 7-9% (PARK).

Inside the 5090 allocation (same as the pairs; tmux, no training running on the GPU):

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/hc-streams && git pull --ff-only && python -u tools/bench_hc_floor.py 2>&1 | tee logs/hc-floor.console.txt
grep "^HC_FLOOR" logs/hc-floor.console.txt
```

Output: a header (`gpu=`, L2, shapes); one `case` line per op and mode (median / min us, `timing=cuda_graph`,
or `stream` after a printed `warning=graph_capture_failed`); per mode `record_ops_us p2_ops_us p2_extra_us
p2_ops_pct touch_extra_us touch_floor_pct touch_extra_gbps` (the last a sanity check against the GPU's
bandwidth); then the compiled summary `HC_FLOOR touch_floor_pct=.. p2_ops_pct=.. ..` and
`HC_FLOOR verdict=PARK|BUILD_STAGE_A`. p2_ops_pct shows how much of P2's measured +54% these ops explain.
CPU: `tests/test_bench_hc_floor.py` (8 tests: projection, verdict at 2.6, record and p2 ops vs fp64
references, gradient wiring, `--cpu-tiny`). The eager path also ran once on a laptop RTX 3050 (graph
capture works; numbers meaningless there); the compiled path was not run before the 5090.

### Stage 0 result (2026-11-30, 8c49007, Sarmata RTX 5090, cc 12.0, torch 2.10.0+cu128)

Console log: `logs/hc-floor.console.txt` (cluster). Every case was timed as one CUDA-graph replay (capture
worked, no warning). Port time = extra us x 17 sublayers x 20,060 microbatches against 840.5 s.

| Mode | Record ops (us) | P2 ops (us) | P2 extra (% port time) | Touch n=1 / n=4 (us) | Touch floor (% port time) | Bandwidth |
| --- | --- | --- | --- | --- | --- | --- |
| eager | 362.0 | 4740.6 | +4378.6 us (177.65%) | 67.6 / 266.3 | +198.7 us (8.06%) | |
| compiled | 135.7 | 1372.2 | +1236.5 us = 421.7 s (50.17%) | 67.6 / 268.3 | +200.7 us = 68.4 s (8.14%) | 1505 GB/s |

`HC_FLOOR verdict=PARK touch_floor_pct=8.14 threshold_pct=2.6`

- Rule: 8.14% > 2.6%, so PARK; stage A (`RTX_HC_STREAMS_IMPL`) is not built. The researcher predicted 7-9%.
- The floor alone is 3.1x what -6.15 mnat pays for: 1.32% port time per mnat against the 0.43% break-even.
  It is a lower bound: P2's other n-wide ops (injections, cache readouts, layer-6 skip, MUDD recombination)
  are not counted. The researcher's estimate for 8xH100 is a 3-7x miss.
- The compiled P2 stream ops explain 50.17 of P2's measured +54.11 percentage points (~93%), so the
  benchmark accounts for nearly all of P2's overhead. Eager ops (177.65%) are not what training runs.
- Sanity: the touch floor moves 12 extra stream passes of 25.2 MB in 200.7 us = 1505 GB/s, near the
  5090's bandwidth; eager and compiled floors agree (8.06 vs 8.14%), as a pure copy should.
- Untested alternative (researcher): low-rank deviation streams (rank 96-128), floor about 1-1.3%; they
  would need about -3 mnat to pay, but static lean streams (hc-delta row 4) kept only 18% of P2's gain.
  Whether to continue in any form is the user's decision.
