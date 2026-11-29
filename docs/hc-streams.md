# n residual streams without mixing: ceiling probe (Phase 3)

Branch: `experiment/hc-streams`, directly from frozen `baseline` (`5be1ba0`). User decision 2026-11-29:
"build the full mHC with 4 real streams with no mixing, loss only, unfused. One pair (about 30 min)
tells us the real ceiling". Spec: the researcher's (AGENTS.md handoff, 2026-11-29). Sources: mHC
(arXiv 2512.24880, eq. 7-8, Table 1), Hyper-Connections (arXiv 2409.19606). cmHC's no-mixing variant is
assumed to be mHC with H_res = I and dynamic H_pre / H_post (only its abstract was readable).

Status: implemented and CPU-tested. First smoke (85b07c1, 2026-11-29) failed the headroom check: peak
allocated 22.01 GiB (under the 29.5 stop), reserved 26.23, outside 4.80, headroom 0.32 GiB. Cause: the gate
initialized CUDA before the trainer set `PYTORCH_ALLOC_CONF=expandable_segments:True`, so the gate (not the
training run) ran without expandable segments: ~4.2-4.5 GiB of slack on every gate run, the knob off too
(AttnRes smoke 2026-10-22: 20.01 / 24.48 / 4.79 -> 2.08 GiB; full runs: 19.99 / 20.76 / 4.79 -> 5.81 GiB).
Fixed in the gate (`configure()` sets it); rerun the smoke. Equivalence check and the pair not yet run.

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
- Proof line at startup: `RTX_HC_STREAMS=4 hc_sublayers=17 hc_reads=15 hc_params=417962 init=replicate
  readout=mean h_res=identity`. After the final validation (off the clock): one `HC_STREAMS sublayer=..
  pre=.. post=.. alpha=..` line per sublayer (sigmoid(b_pre), 2 sigmoid(b_post), alpha).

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

CPU (`tests/test_hc_streams.py`, 29 tests): knob parsing; knob off builds no hc_* parameters and the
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
