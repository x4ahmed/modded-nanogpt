# Phase 5 · Chorus n-gram value read

**2026-12-30 · GO for 8xH100: layer 8 + narrow + static, −0.002846 ± 0.000370 (5/5 lower, 95% CI −3.30 to −2.39
mnat), kernel +0.117 ms/mb (fp8 two layers +0.548); est. H100 cost 0.13–0.23 s, net +0.11 to +0.21 s at 120 ms/mnat.
Passes the pre-registered rule. H100 build not started (user decides).**

**2026-12-29 · Speed batch done (d016bfc): no variant of the two-layer read pays on 8xH100 (best: static, about 0.68 s
for −3.7 mnat, net −0.24 s). Layer 8 alone keeps 62% of the gain (−2.78 mnat, 3/3) at 39% of the kernel cost: about
break-even (net +0.01 s). The fused kernel is slower than inductor's own fusion: dropped. Next (user decides): layer 8
with narrow + static, already built, 5 seeds.**

**2026-12-28 · Variants done. fp8 is the pick: −0.004484 ± 0.000991 (5/5 lower), +0.558 ms kernel per microbatch (−22% vs proj), needs 3.2 mnat: pays with 1.3 to spare. lowrank −0.003282 pays (needs 2.9). stacked keeps proj's gain (seed 999 −0.005023) but costs +1.067 ms kernel, more than proj: fails. lowrank and fp8 add ~2.5 ms per microbatch of host time on the port; no graph breaks, so nothing blocks one CUDA graph on 8xH100.**
Branch `experiment/chorus` from `pr422-moe-baseline` at
`f369135`. Knob `RTX_CHORUS=identity|proj` (default off = the #422 port). Review and loss model:
`docs/phase5.md` (main checkout), "Review · Chorus n-gram value path". Paper:
[arXiv 2611.23386](https://arxiv.org/abs/2611.23386), Eq. 4.
## What it does

z is #422's hashed n-gram vector (`x0_bigram`: signed bigram + trigram rows, 768 wide), computed
once per token and until now only added to the residual stream. On attention layers 2 and 8 each
head's value also gets

    v_h <- v_h + g_h * r_h,     g = 2 sigmoid(G_l [norm(h)[:6], z[:6]])

- `identity` (A): r_h = lam_{l,h} z_h, z viewed as 6 heads x 128. 156 parameters.
- `proj` (B): r = P_l z, P_2 [768, 768], P_8 [384, 768]. 884,880 parameters.

## Choices

User (2026-12-27): variants A and B as one batch; read layers 2 and 8 (value-embedding layers
without MUDD's value path; layer 10 already reads the n-gram injection through it); the gate in the
form of #422's value-embedding gate (6 channels of the normed attention input, 6 of z); layer 8's
projection to its 384 value channels.

Own choices (not from the paper):
- lam, P and G start at zero (gate 1), so step 0 is the control's forward, like the paper's
  zero-initialized projection. No RNG draw: every other parameter starts as in the control.
- Layer 8 (64-wide value heads): attention reads the leading 64 channels of each head of aux_v,
  so the identity read passes z[h, :64]; B's output is padded to 128 per head.
- Adam, replicated: G as `ve_gate_bank` (betas 0.9/0.99, lr 0.008, default weight decay); lam the
  same without weight decay; P as MUDD's projections (lr_mul 0.25). The paper trains projections
  with Muon. No token table U, conv or channel gate s.

## Implementation

- `track_1_short/portable/chorus.py`: parameters, the read, the startup line and the final check.
- `model/gpt.py`: added to `aux_v` next to the gated value embedding, so the FP8 training and bf16
  validation paths and layer 2's paired heads all see it. No new kernels or per-step buffers.
- Proof lines: `RTX_CHORUS mode=<m> layers=2,8 heads=6 params=<n>` at startup and, after the final
  validation of full runs, `CHORUS_CHECK learned=1 mode=<m> layers=2,8` (fails if a layer's read
  weight is still zero or anything is nonfinite), after a `chorus L2_read_max=...` stats line.

## Verification (2026-12-27)

CPU: `tests/test_chorus.py` 7/7 (fp64 reference for both modes and the 64-wide layer, bf16 error,
zero start and no RNG draw, per-head and per-token independence, gradients at init, final check,
wiring). Full suite 84/84 with the Chorus pair-runner tests. The compiled path and the full model
run first in the 2-update smoke inside each pair on the 5090.

## RTX 5090 · seed 999 batch

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/chorus && git pull --ff-only && bash tools/run_chorus_batch.sh 2>&1 | tee logs/chorus-batch.console.txt
```

Two pairs (identity, then proj), about 1 h. Pre-registered:
- A, go to seeds 1000–1003: loss better than −0.002 at no more than +1% time.
- B, go: a gain of at least 1 mnat per 0.43% of added time (the port's step-cut price).
- Kill either: loss worse than +0.001.

### Result (2026-12-27, seed 999, 1f8b63d)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| A identity (156 params) | 3.296632 / 698.879 | 3.295550 / 721.329 | −0.001082 | +22.450 s (+3.212%) |
| B proj (884,880 params) | 3.297163 / 707.067 | 3.292964 / 724.915 | −0.004199 | +17.848 s (+2.524%) |

- Both runs printed `CHORUS_CHECK learned=1`. Pair JSON for B: `logs/pairs/20261227T133550182743Z/seed-999.json`.
- A misses its bar (gain under 0.002 and time over +1%). Not killed. Not expanded.
- B is about 8x the paired noise (SD ~0.0005) and the largest loss gain of Phase 5, about 3x the review's central guess of −0.0015.
  But at the port price it needs ~5.9 mnat for +2.52% time; it gave 4.2, about 70% of the bar. So: no go as pre-registered.
- The 156-parameter identity read costs more time (+22 s) than proj (+18 s). The cost is the read path itself (gate, the read
  of `x0_bigram` in layers 2 and 8, the extra Adam params), not the 768×768 projection. Cutting that fixed cost is the
  lever: at about +1.8% time, B would clear the bar.
- Rough 8xH100 estimate (own, untested): 0.62x time transfer gives +1.6% of 27.8 s ≈ 0.44 s; 4.2 mnat at 120–250 ms/mnat
  is worth 0.50–1.05 s, if the loss gain holds with the full-size n-gram table.

## RTX 5090 · proj, seeds 999–1003 (pre-registered 2026-12-27)

User decision: establish the proj result on five seeds before studying where the time goes, seed 999 rerun
as well. Identity is not run again. Seeds 1000 and 1002 run the candidate first (`--alternate-order`). About 2.5 h.

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/chorus && git pull --ff-only && python -u tools/run_pair.py --seeds 999 1000 1001 1002 1003 --alternate-order --label chorus-proj --candidate-env RTX_CHORUS=proj 2>&1 | tee logs/pair-chorus-proj-seeds.console.txt
```

Read on the five pairs of this run; the first seed-999 pair stays a pilot, reported apart:
- Gain confirmed: mean loss change below −0.002 and lower loss on at least 4 of 5 seeds.
- Pays as is: mean gain in mnat at least the mean time change divided by 0.43%.
- Gain not confirmed (mean −0.002 or higher): Chorus stops; no timing work.
- Next if confirmed: study the five candidate logs for where the extra time goes, then cut it.

### Result (2026-12-27, seeds 999–1003, 1ff2f09, proj)

| Seed | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| 999 | 3.297258 / 697.524 | 3.292310 / 725.249 | −0.004948 | +27.725 s (+3.975%) |
| 1000 (candidate first) | 3.295533 / 699.372 | 3.292151 / 728.696 | −0.003382 | +29.324 s (+4.193%) |
| 1001 | 3.295364 / 702.061 | 3.292415 / 727.634 | −0.002949 | +25.573 s (+3.643%) |
| 1002 (candidate first) | 3.298269 / 699.770 | 3.293807 / 722.923 | −0.004462 | +23.153 s (+3.309%) |
| 1003 | 3.295452 / 697.236 | 3.291701 / 727.650 | −0.003751 | +30.414 s (+4.362%) |
| Mean ± SD | | | −0.003898 ± 0.000808 | +27.238 ± 2.921 s (+3.896 ± 0.424%) |

- Gain confirmed as pre-registered: mean below −0.002 and lower on 5/5. t = −10.8, 95% CI −0.0049 to −0.0029.
- Does not pay as is: at 0.43% per mnat, +3.90% time needs ~9.1 mnat; it gives 3.9 (43%). Break-even time cost
  is about +1.68% (≈ 11.8 s), so about 15.5 s of the 27.2 s must go.
- The time cost is higher than the seed-999 pilot's +2.52% (17.8 s); no order effect (candidate-first seeds
  +4.19% and +3.31%). The pilot is reported apart, as pre-registered.
- Rough 8xH100 estimate (own, untested): 0.62 × 3.90% of 27.8 s ≈ 0.67 s against 3.9 mnat × 120–250 ms =
  0.47–0.97 s: marginal before any speed work.

## Where the extra time could go (code reading, 2026-12-27)

The measured cost is about 1.6 ms per 16,384-token microbatch (27 s over ~16,800 microbatches, five seeds), against
about 42 ms per microbatch for the control. Correction (2026-12-27, kernel profile): the port runs the compiled model without CUDA graphs (those are
the 8xH100 path), so launches and host work can cost time here. The new Adam parameters join the flat
replicated update.

- Elementwise read path (both variants): concat, 12→6 gate matmul, sigmoid, scale, add into `aux_v`, and
  their backward, including the gradient back into `x0_bigram`. Each pass over a [16384, 768] bf16 tensor is
  25 MB. Estimate: 20–30 passes ≈ 0.3–0.4 ms. About a third of the cost.
- Projection (B only): about 58 GFLOP per microbatch forward plus backward for both layers ≈ 0.3 ms.
  Identity costs more than proj, so this is within pair noise.
- Unexplained: about half. Candidates: inductor no longer fusing `aux_v` the way it did, and slow cuBLAS
  shapes for the tiny gate matmul and its weight gradient (K = 16,384, 6×12 output). Needs a kernel profile.

Ways around it, all computing the same function (own proposals, untested):
1. One matmul for both layers: z is the same tensor on layers 2 and 8, so [P_2; P_8] z is one GEMM per
   microbatch (and one for each gradient), run once before the layer loop.
2. One fused Triton kernel for `aux_v = g_ve * ve + g_c * (P z)` and its backward: reads ve and P z once,
   computes both gates in registers.
3. Compute the Chorus gate in the same matmul as the value-embedding gate: same norm(h)[:6] input.
4. Profile first: compare each stage's extra time in the five-seed logs (per microbatch vs per step),
   then a torch-profiler trace of a few control and candidate steps.

### Stage timing script (2026-12-27)

`tools/stage_time.py` splits a pair's extra time by training stage from the two console logs (cumulative
`train_time` every 25 steps), and fits extra = a · microbatches + b · steps over every window of every
seed: a is forward/backward cost, b per-step cost (optimizer and the like). Tests: `tests/test_stage_time.py`
(stage bounds equal the trainer's schedule; planted costs come back). On the five-seed run:

```bash
cd ~/speed-run/modded-nanogpt && git pull --ff-only && python tools/stage_time.py $(grep -h PAIR_RESULT logs/pair-chorus-proj-seeds.console.txt | awk '{print $2}')
```

#### Stage timing result (2026-12-27, five proj pairs)

| Stage | Microbatches/step | Base ms/step | Extra ms/step | Extra ms/microbatch | Extra s |
| --- | --- | --- | --- | --- | --- |
| 1 (batch 8, seq 896) | 8 | 302.49 | +12.45 | +1.556 | +3.49 |
| 2 (batch 16, seq 2048) | 16 | 616.32 | +26.70 | +1.669 | +8.41 |
| 3 (batch 24, seq 3072) | 24 | 963.89 | +38.41 | +1.600 | +14.40 |
| 4 (taper 20) | 20 | 849.32 | +15.10 | +0.755 | +0.89 |
| 5 (extension 8) | 8 | 773.80 | −6.20 | −0.775 | −0.12 |

Fit over all windows: +1.591 ms per microbatch (+28.0 s) and −0.74 ms per step (−0.8 s).
- The whole cost is in the forward and backward: about 1.6 ms per 16,384-token microbatch, about 4% of a
  ~40 ms microbatch. Nothing per step, so the optimizer is not the cause.
- Flat across stages 1–3 while the sequence length grows 896 → 3072: the cost scales with tokens, not with
  attention. Stages 4 and 5 have few whole windows (59 and 20 steps) and are noisy.
- The code-reading estimate (0.3–0.4 ms elementwise + ~0.3 ms projection) covers less than half of 1.6 ms.
  The rest needs a kernel profile of one microbatch, control vs candidate.

### Kernel profile (built 2026-12-27)

`RTX_PROFILE_STEPS=start:end` (default off; needs `RTX_MAX_STEPS`, so never on a timed run) profiles that
window of training steps, synchronized on both ends, and sums every GPU kernel by name into
`RTX_PROFILE_OUT` (`track_1_short/portable/profile_window.py`). Inductor's kernel numbers are stripped so a
moved kernel still matches. `tools/profile_compare.py` prints kernel and wall ms per microbatch for both
profiles and the kernel groups that changed most: new, gone (a broken or replaced fusion) and changed.
Tests: `tests/test_profile_window.py`. Steps 200–209 are in stage 1 (8 microbatches each, 80 in all).

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git pull --ff-only && for m in off proj; do RTX_CHORUS=$m RTX_WANDB_UPLOAD=0 RTX_MAX_STEPS=220 RTX_PROFILE_STEPS=200:210 RTX_PROFILE_OUT=logs/profile-chorus-$m.json TRAIN_SEED=999 bash run_rtx.sh; done && python tools/profile_compare.py logs/profile-chorus-off.json logs/profile-chorus-proj.json
```

Check first: in each `RTX_PROFILE` line, kernel_ms should be close to wall_ms. If it is far below, the
profiler did not see the kernels inside the CUDA-graph replays.

#### Kernel profile result (2026-12-27, seed 999, steps 200–209, top 30 groups; header lines not yet seen)

| Part | Delta ms per microbatch | What |
| --- | --- | --- |
| bf16 GEMMs (cutlass sm80 tiles, 6 more calls) | +0.57 | the projection: P_2 and P_8 forward, dz and dP backward |
| Fused norm-backward reductions (2 gone, 1 new) | −0.03 | inductor regrouped them; no real cost |
| One more norm-backward reduction (5 → 6) | +0.06 | extra gradient into the gate head / x0_bigram |
| Gate and pad elementwise kernels | +0.07 | concat, sigmoid, pad, mul, their backward |
| Rest of the top 30 | +0.04 | small, within noise |
| **Top 30 sum** | **+0.71** | of the 1.6 ms the stage timing measured |

- The projection is about a third of the cost, more than the code-reading guess (0.3 ms). Its 87 GFLOP per
  microbatch run at about 150 TFLOPS, so the GEMMs are already efficient; only fewer or cheaper FLOPs help.
- Header lines: kernel time +0.747 ms per microbatch (30.203 → 30.949); 21 more kernels per microbatch
  (77,350 → 79,060 over 80). Wall under the profiler +2.352 ms (48.59 → 50.94; the profiler slows every launch).
- So of the 1.6 ms measured without the profiler, about 0.75 ms is GPU kernel work and about 0.85 ms is GPU idle
  time. The port has no CUDA graphs: the host launches ~970 kernels per microbatch, and in the control the GPU
  already sits idle about 7.6 ms of each ~37.8 ms microbatch (stage 1). Chorus's extra launches and Python work
  widen those gaps.
- On 8xH100 the record replays CUDA graphs, so the idle part should mostly vanish there; the kernel part
  (+0.75 ms, ≈ 2% of the port's microbatch) is the one that transfers. Untested.
- Port break-even (+1.68%, 11.8 s) is below the kernel part alone (0.75 ms × 17,620 microbatches ≈ 13 s), so on
  the port Chorus pays only if the GEMMs shrink too.

## Low-rank and FP8 variants (built 2026-12-27, pre-registered)

User decisions (2026-12-27): test a low-rank and an fp8 projection on the 5090; rank 128; low-rank start
U zero, V random; fp8 for the forward and both backward GEMMs; judge by loss plus GPU kernel time, because
the port's idle gaps (no CUDA graphs) should mostly vanish on 8xH100.

- `RTX_CHORUS=lowrank`: r = U (V z) on layers 2 and 8, rank 128. U_2 [768, 128], U_8 [384, 128] start at zero;
  V_l [128, 768] start with orthonormal rows from a private generator (seed 2611), so the global RNG stream and
  every other parameter's start stay the control's (own choice). 344,208 parameters. Adam as MUDD's projections.
- `RTX_CHORUS=fp8`: proj's P with all three GEMMs through `torch._scaled_mm`: e4m3 z and P, e5m2 gradient, each
  with a per-tensor scale from its current amax (own choice: z is not normed and P starts at zero, so #422's
  fixed or delayed scales do not fit). z's fp8 copies are made once per forward and shared by both layers.
  884,880 parameters, as proj.
- CPU tests: `tests/test_chorus.py` 14 (13 + a GPU-only check of `_scaled_mm` against the emulation that runs
  on the 5090); full suite 99/99. lowrank against fp64; fp8 emulation against the fp64 proj read (forward error
  < 6%, gradients < 10%); both start at exactly the control and get a gradient at step 0.

One command, about 5.5 h (four ~5 min profiles, then 10 pairs):

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/chorus && git pull --ff-only && bash tools/run_chorus_variants.sh 2>&1 | tee logs/chorus-variants.console.txt
```

Pre-registered reading, each variant on its five pairs (seeds 999–1003), against proj's −0.003898 ± 0.000808:
- Keeps the gain: mean below −0.002 and lower on at least 4 of 5. Matches proj: mean ≤ −0.0029.
- Cost: kernel ms per microbatch over `off` in this batch's profiles × 17,620 microbatches, as a share of the
  control's mean run time. Proj for reference: 0.747 ms → 13.2 s ≈ 1.9%, which needs 4.4 mnat; it gives 3.9.
- Pays (kernel basis): gain in mnat at least cost / 0.43%. Loosened by the user (2026-12-27, before any variant
  result), see below.
- Kill: mean above −0.001 (the gain is mostly gone), or a nonfinite read.
- The measured port time is reported too, but it does not decide.

### Result (2026-12-28, seeds 999–1003, 597806f, lowrank)

| Seed | Loss delta | Time |
| --- | --- | --- |
| 999 | −0.003839 | +49.837 s (+7.09%) |
| 1000 | −0.004249 | +44.116 s (+6.29%) |
| 1001 | −0.002581 | +43.908 s (+6.27%) |
| 1002 | −0.003306 | +53.834 s (+7.74%) |
| 1003 | −0.002436 | +34.333 s (+4.91%) |
| Mean ± SD | −0.003282 ± 0.000783 | +45.206 s (+6.46%) |

Profiles (this batch, steps 200–209, kernel ms per microbatch over `off` 30.205): proj +0.711, lowrank +0.495,
fp8 +0.558.

- Keeps the gain (5/5 lower) and matches proj by the pre-registered bar (mean ≤ −0.0029); 0.6 mnat below proj's
  mean, inside the noise. 95% CI −0.00425 to −0.00231.
- Pays on the kernel basis: 0.495 ms × 17,620 = 8.7 s = 1.25% of the 699.6 s control → 2.9 mnat needed, below the
  mean gain (3.28), not only the CI top (4.25). Proj by the same profile: 1.79% → 4.2 mnat against 3.90.
- Port wall time is worse than proj (+6.46% vs +3.90%): seed 999's stage fit gives +2.96 ms per microbatch, of
  which only 0.5 is kernels; the profile runs show +30 ms/step against proj's +8. Host-side or idle, cause not
  yet known (graph break, recompiles or dispatch). It decides nothing by the rule, but must be explained before
  8xH100, since a graph break could split the CUDA graph there.

### Result (2026-12-28, seeds 999–1003, 597806f, fp8)

| Seed | Loss delta | Time |
| --- | --- | --- |
| 999 | −0.005672 | +53.325 s (+7.63%) |
| 1000 | −0.004040 | +40.642 s (+5.76%) |
| 1001 | −0.003057 | +54.556 s (+7.63%) |
| 1002 | −0.004982 | +35.753 s (+5.03%) |
| 1003 | −0.004671 | +36.396 s (+5.10%) |
| Mean ± SD | −0.004484 ± 0.000991 | +44.134 s (+6.23%) |

- Keeps the gain, 5/5 lower; 0.6 mnat better than proj's mean, inside the noise (95% CI −0.00572 to −0.00325).
  fp8 rounding does not cost loss here.
- Pays on the kernel basis: 0.558 ms × 17,620 = 9.8 s = 1.39% of the 708.8 s control → 3.2 mnat needed against
  4.48 gained. Best margin of the three (proj −0.3, lowrank +0.4, fp8 +1.3 mnat).
- The fp8 controls ran ~9 s slower than lowrank's (708.8 vs 699.6 s): session drift, compared inside pairs only.
- Port wall time +6.23%, like lowrank: the same host-side or idle overhead, not GPU work. Both variants add
  per-microbatch work outside kernels that proj does not; a 30-step compile-log check (TORCH_LOGS=
  graph_breaks,recompiles) of off, proj, lowrank and fp8 comes next. The pair logs had no recompile-limit warnings.

### Stage timing, lowrank and fp8 (2026-12-28, five pairs each)

| Stage (microbatches/step) | Base ms/microbatch | lowrank extra ms/microbatch | fp8 extra ms/microbatch |
| --- | --- | --- | --- |
| 1 (8) | 38.5 / 39.2 | +1.750 | +3.499 |
| 2 (16) | 38.6 / 39.5 | +3.438 | +2.670 |
| 3 (24) | 40.0 / 40.4 | +2.643 | +2.444 |
| 4 (taper 20) | 42.7 / 42.7 | +0.399 | +0.825 |
| 5 (8) | 95.5 / 98.1 | +1.525 | +0.050 |

- Fits: lowrank +2.80 ms/microbatch (−3.9 ms/step), fp8 +1.83 ms/microbatch (+11.4 ms/step); the per-step term
  rests on few steps and is not trusted. Proj was flat at ~1.6 ms/microbatch in every stage.
- The extra shrinks where the GPU has more work per microbatch (taper, 42.7 ms): extra host work hides behind a
  busier GPU. That points to CPU dispatch with no device sync (a sync could not hide), which CUDA graphs should
  remove on 8xH100. The compile-log check decides between dispatch and a graph break.
- Compile-log check (2026-12-28, 30 steps each, `TORCH_LOGS=graph_breaks,recompiles`): off, proj, lowrank and fp8
  all show 0 graph breaks and the same 14 recompiles. The variants compile like the control, so nothing in them
  blocks one CUDA graph on 8xH100. The port's extra host time stays unexplained; it does not decide (pay rule).

## Stacked GEMM and the looser pay rule (2026-12-27, pre-registered)

User decisions (2026-12-27): the port's idle gaps should mostly vanish on 8xH100, so only kernel time is priced;
cut the kernel part without touching the gain; add one GEMM for both layers.

- `RTX_CHORUS=stacked`: proj's math with P_2 and P_8 stacked into one [1152, 768] weight, so both reads are one
  GEMM forward and one each for dz and dP (3 GEMMs instead of 6). Same zero start, same Adam settings, 884,880
  parameters. CPU test: equal to proj in fp64 (reads and all gradients to 1e-12). Suite 100/100.
- Built after `tools/run_chorus_variants.sh` started; that batch (lowrank, fp8) runs unchanged.

Pay rule for every Chorus variant (user, "within noise"):
- Cost = profiled kernel ms per microbatch over `off` × 17,620 microbatches, as a share of the control's mean time;
  break-even = cost / 0.43% in mnat. Idle time and port wall time do not count.
- H100 candidate if break-even ≤ the top of the gain's 95% CI (mean + t(0.975, n−1) · SD / √n).
- Proj by this rule: 0.747 ms → 1.88% → 4.38 mnat against a CI top of 3.90 + 2.776 · 0.81 / √5 = 4.90 mnat: passes.
- stacked runs one pair (seed 999), as its math is proj's: it carries proj's 5-seed gain if its seed-999 change is
  within 0.0015 of proj's seed-999 mean (−0.00457, two runs); its cost comes from its own profile.

Fix (2026-12-28): the first try failed the pair's smoke check (`Could not guard on data-dependent expression`):
`_stacked_bounds` took the row bounds from a tensor's `.tolist()` inside the compiled forward. Now plain Python
ints; new CPU test compiles weights + prepare + read as one graph (`fullgraph=True`) in every mode. Suite 101/101.
The stacked profile from that try is void (the training compile likely broke the graph there); rerun both.

Run after the variant batch ends (do not pull while it runs: run_pair switches branches):

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git switch experiment/chorus && git pull --ff-only && RTX_CHORUS=stacked RTX_WANDB_UPLOAD=0 RTX_MAX_STEPS=220 RTX_PROFILE_STEPS=200:210 RTX_PROFILE_OUT=logs/profile-variants-stacked.json TRAIN_SEED=999 bash run_rtx.sh 2>&1 | tee logs/profile-variants-stacked.console.txt | grep -E "^(RTX_PROFILE|RTX_CHORUS) " && python tools/profile_compare.py logs/profile-variants-off.json logs/profile-variants-stacked.json --top 12 | tee logs/profile-stacked-compare.txt && python -u tools/run_pair.py --seeds 999 --label chorus-stacked --candidate-env RTX_CHORUS=stacked 2>&1 | tee logs/pair-chorus-stacked.console.txt
```

### Result (2026-12-28, seed 999, 090977e, stacked)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| stacked, seed 999 | 3.296938 / 706.223 | 3.291915 / 735.006 | −0.005023 | +28.783 s (+4.08%) |

- Within 0.0015 of proj's seed-999 mean (−0.00457): passes, so it carries proj's five-seed gain (−0.003898).
- Port wall time like proj (+3.90%), not like lowrank or fp8 (+6.2–6.5%): no extra host time.
- Kernel cost: +1.067 ms per microbatch over `off` (78,660 kernels vs proj's 79,060), MORE than proj's +0.711
  despite 3 GEMMs instead of 6 → 2.66% of the 706.2 s control → needs 6.2 mnat against proj's CI top of 4.90: FAILS
  the pay rule. Likely reason (not checked): slicing one [B, T, 1152] output gives strided views, and each slice's
  backward writes a full-size zero gradient that is then summed, so memory traffic beats the saved launches.
- Wall time matched proj because stacked's extra is kernel work, not idle. fp8 stays the best version.

## Speed variants (built 2026-12-29, pre-registered; user 2026-12-29)

Question: which cuts bring fp8's 8xH100 cost from +0.80 s to ≤ 0.5 s while keeping its gain? On H100 the read is
about 30% GEMM, 30% amax passes and 40% elementwise (chorus_bench.py), so the 5090 (GEMM-bound) under-shows these
savings; `tools/h100_forecast.py` turns each 5090 profile into an H100 forecast, calibrated on proj and fp8's
measured H100 costs. Knobs (proj and fp8 only; defaults = every run so far):

| Knob | Option | What changes | Math |
| --- | --- | --- | --- |
| `RTX_CHORUS_NARROW=1` | 1 | layer 8's read stays 64 wide per head: no pad; aux_v reaches attention 64 wide (`attention.py` views it per head at either width) | same |
| `RTX_CHORUS_FUSED=1` | 2 | `aux = g_ve·ve[:v] + g·r` in one Triton kernel, the backward (d ve, d r, both gate sums) in another (`portable/chorus_kernels.py`); implies narrow; start-up check against an fp32 reference | same up to one bf16 rounding |
| `RTX_CHORUS_SCALE=static` | 3 | fp8: the read's gradient in e4m3 at the fixed scale 2/448, no amax pass; transposed fp8 copies by #422's `glue_fp8_t` | **own choice**, below |
| `RTX_CHORUS_LAYERS=2` or `8` | 4 | one read layer | an architecture variant: its gain is the test |

Own choices (labelled): static scale = #422's attention gradient scale 1/448 (record #360, the same value gradient,
quantized to e4m3) times 2, the gate's bound, since d r = g · d v; z keeps its dynamic scale (z's amax is the cheap
one, 0.094 of 0.401 ms on H100) and P too (tiny). e4m3 instead of e5m2 follows #422.

```bash
bash tools/run_chorus_speed.sh 2>&1 | tee logs/chorus-speed.console.txt
```

1. GPU tests first (`tests/test_chorus_speed.py` GpuTests: the fused kernel against its reference, every variant
   compiled against default fp8); the batch stops if they fail.
2. Profiles at steps 200–209 (seed 999): off, proj, fp8, narrow, fused, static, fused-static, l2, l8; compare with
   off; `h100_forecast.py` prints each variant's H100 ms per 16k, seconds and break-even mnat (120 ms/mnat).
3. Pairs vs fresh #422 controls, `--alternate-order`: fused-static seeds 999–1003 (the H100 candidate), then static,
   l8, l2 on 999–1001. narrow and fused alone: profiles only (same math). 28 runs, about 8 h with the profiles.

Go to 8xH100 if: fused-static's 5-seed loss change is within 1 mnat of fp8's −4.48 and its forecast pays at the
port's gain (gain × 120 ms > forecast cost, about ≤ 0.5 s). l2/l8: worth it only if one layer keeps ≥ 75% of
the gain at about half the cost. static alone tells whether the e4m3 gradient costs gain, if fused-static does.

### Result (2026-12-29, d016bfc, sbatch 21194)

GPU tests: the fused kernel matches its reference; vs the exact read, default fp8's gradients are off 5.7% (z) and
5.9% (P), static's 3.8% and 3.8%: e4m3 at a fixed scale is the more accurate gradient here. H100 column: the
forecast's change from fp8, added to fp8's measured 0.80 s (the forecast's absolute values miss proj and fp8 by
−0.091 and +0.046 ms/16k, so only differences are used). Net: the port gain × 120 ms per mnat, minus that cost.

| Variant | Kernel ms/mb over off | Seeds | Loss delta | Port wall | H100 cost (est.) | Net |
| --- | --- | --- | --- | --- | --- | --- |
| fp8 (2026-12-28) | +0.548 | 5 | −0.004484 (5/5) | +6.2% | 0.80 s (measured) | −0.21 s (H100 gain −4.90) |
| narrow | +0.507 | profile | same math | | 0.72 s | |
| fused | +0.565 | profile | same math | | 0.86 s | |
| static | +0.488 | 3 | −0.003655 (3/3) | +8.80% | 0.68 s | −0.24 s |
| fused + static | +0.535 | 5 | −0.004147 (5/5) | +8.51% | 0.80 s | −0.30 s |
| layer 2 only | +0.366 | 3 | −0.001768 (2/3) | +4.49% | 0.53 s | −0.31 s |
| layer 8 only | +0.212 | 3 | −0.002779 (3/3) | +4.00% | 0.32 s | +0.01 s |

- Fused: my Triton kernel is slower than what inductor already fuses (the custom op also blocks inductor from fusing
  the gate around it). Dropped.
- Narrow (−0.041 ms) and static (−0.060 ms) each help a little; static's 3-seed gain is within noise of fp8's. Port wall
  time rose to +8.5–8.8% (host time, not GPU work; it does not decide).
- Layer 8 carries most of the gain: 13.1 mnat per kernel ms against fp8's 8.2. Layer 2 alone is weak.
- Not tried: layer 8 with narrow + static (narrow only changes layer 8), about 0.15 ms/mb on the port, or about
  0.2 s on H100: at −2.8 mnat (0.33 s) it would net about +0.1 s. All knobs exist; it needs 5 seeds and a profile.

## Layer 8 + narrow + static (pre-registered 2026-12-29, user)

All three knobs exist (865a308); no new code. One profile, then five pairs (seeds 999–1003) against fresh #422 controls:

```bash
sbatch --job-name=chorus-l8 --gres=gpu:rtx5090:1 --time=05:00:00 --output=logs/chorus-l8-%j.out --wrap=". ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && RTX_CHORUS=fp8 RTX_CHORUS_LAYERS=8 RTX_CHORUS_NARROW=1 RTX_CHORUS_SCALE=static RTX_WANDB_UPLOAD=0 RTX_MAX_STEPS=220 RTX_PROFILE_STEPS=200:210 RTX_PROFILE_OUT=logs/profile-speed-l8-narrow-static.json TRAIN_SEED=999 bash run_rtx.sh > logs/profile-speed-l8-narrow-static.console.txt 2>&1 && python tools/profile_compare.py logs/profile-speed-off.json logs/profile-speed-l8-narrow-static.json --top 12 && python tools/h100_forecast.py logs/profile-speed-off.json logs/profile-speed-proj.json logs/profile-speed-fp8.json logs/profile-speed-l8.json logs/profile-speed-l8-narrow-static.json && python -u tools/run_pair.py --seeds 999 1000 1001 1002 1003 --alternate-order --label chorus-l8-narrow-static --candidate-env RTX_CHORUS=fp8 --candidate-env RTX_CHORUS_LAYERS=8 --candidate-env RTX_CHORUS_NARROW=1 --candidate-env RTX_CHORUS_SCALE=static"
```

First submission (2026-12-30): the profile ran (kernel +0.117 ms/mb over off, vs l8 alone +0.212), then the chain stopped: sbatch --wrap runs /bin/sh, which has no brace expansion, so the forecast's {off,...} file list did not exist. Fixed above (explicit names); the pairs are resubmitted alone.

H100 cost estimate: the forecast's change from fp8 (0.902 s) added to fp8's measured 0.80 s. Go to 8xH100 if the
five-seed mean loss change is ≤ −0.0025 (5/5 or 4/5 lower) and gain × 120 ms per mnat exceeds that cost by ≥ 0.05 s.
Otherwise close Chorus.

### Result (2026-12-30, seeds 999–1003, c383e78, layer 8 + narrow + static)

| Seed | Loss delta | Time delta |
| --- | --- | --- |
| 999 | −0.002349 | +36.7 s (+5.22%) |
| 1000 | −0.002598 | +30.8 s (+4.35%) |
| 1001 | −0.003066 | +35.2 s (+4.97%) |
| 1002 | −0.002946 | +48.0 s (+6.87%) |
| 1003 | −0.003270 | +32.9 s (+4.67%) |
| Mean ± SD | −0.002846 ± 0.000370 (5/5) | +36.7 s (+5.22%) |

- Kernel +0.117 ms/mb over off (profile, seed 999): 21% of fp8's two-layer +0.548; narrow removed most of layer 8's
  elementwise work (other 0.129 → 0.030 ms). H100 cost: 0.13 s (forecast change from fp8, added to fp8's measured 0.80
  s) or 0.23 s (the forecast's own value).
- Gain matches layer 8 alone (−2.78, 3 seeds): narrow and static cost no loss. 64% of fp8's two-layer gain.
- Pre-registered rule: mean −2.85 ≤ −2.5 and 5/5 lower; 2.85 mnat buys 0.34 s against 0.13–0.23 s: net +0.11 to
  +0.21 s ≥ 0.05. GO. Port wall +5.2% is host time (as before), not GPU work.

## One-seed check of the #461 defaults (2026-12-30, user: "quick one seed ... which defaults we should proceed")
Not a port of #461 (that would be a new port, like #422's). On this port, lean (layer 8, narrow, static) with two
diagnostics that leave training's math unchanged (CPU tests: bit-identical outputs and gradients):
- `RTX_CHORUS_PROBE=1`: every 25 steps, the read's real gradient at the static scale: amax, rms, % saturated
  (|g| > 2), % flushed to zero, % subnormal, relative error of the static e4m3 copy vs an e5m2 copy at its amax.
  Syncs the GPU every 25 steps, so the run's time is not comparable.
- `RTX_CHORUS_VAL_BOTH=1`: the final validation again with the read in bf16 (`RTX_CHORUS_VAL fp8=... bf16=...`),
  on the same weights, off the clock; final_val_loss stays the fp8 read's.
Answers two #461 defaults: keep fp8 at validation (if bf16 is not clearly lower) and keep the static scale (if
saturation and flush stay near 0% through training). Seed 999 lean was -2.349 mnat in the pairs.
```bash
. ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch -q origin && git switch -q experiment/chorus && git pull -q --ff-only
sbatch --job-name=chorus-diag --gres=gpu:rtx5090:1 --time=01:00:00 --output=logs/chorus-diag-%j.out --wrap=". ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && RTX_CHORUS=fp8 RTX_CHORUS_LAYERS=8 RTX_CHORUS_NARROW=1 RTX_CHORUS_SCALE=static RTX_CHORUS_PROBE=1 RTX_CHORUS_VAL_BOTH=1 RTX_WANDB_UPLOAD=0 TRAIN_SEED=999 bash run_rtx.sh > logs/chorus-diag-999.console.txt 2>&1"
grep -E "^RTX_CHORUS|final_val_loss" logs/chorus-diag-999.console.txt
```
