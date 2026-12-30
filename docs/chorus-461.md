# Chorus lean on PR #461: transfer analysis and port plan (2026-12-30)

**Status:** analysis only, no code yet; port waits for the user's signal. Target: PR #461 (`6a5a4e7`, ljbro, 24.974 s,
val 3.278169 +/- 0.001932, n=16), the head of the open Track 1 chain #422 -> #433 -> #435 -> #436 -> #453 -> #459 -> #461
(#422 `fc772cf` is an ancestor). Diff #422..#461 outside records/: 34 files, +1698 / -653.

## Does the lean read fit? (layer 8, fp8, no pad, static grad scale)
| Piece Chorus needs | #422 | #461 | Port |
| --- | --- | --- | --- |
| model width / heads / head_dim | 768 / 6 / 128 | **512 / 4 / 128** (#430/#433) | P_8 [256, 512], gate [1, 4, 12]: 131,120 params (was 294,984) |
| n-gram vector z (`x0_bigram`, NGRAM_DIM) | 768 | **512** (= full width now) | z[:6] in the gate unchanged |
| layer 8 values (HALF_V_LAYERS 1, 8) | 64 wide | 64 wide | no pad works as on #422 |
| value-embed gate on layer 8 (ve_gate_head, 6 ch.) | yes | yes, same code | same hook |
| aux_v hook in gpt.py / attention.py view | | byte-identical lines | same 3-line patch |
| FP8_ATTN_GRAD_SCALE (static-scale basis) | 1/448 | 1/448 | 2/448 unchanged |
| `nanogpt::glue_fp8_t` | yes | yes | unchanged |
| optimizer labels ve_gate_bank, mudd_w1 | replicated Adam | same (+ SPEEDRUN_* lr gains, default 1) | same labels |
| validation | bf16 path, our read fp8 | same | keep fp8 (as on the 5090; own choice) |
No new n-gram path into the values exists in #423..#461, so nothing duplicates Chorus.

## Schedule, cost and price
| | #422 | #461 |
| --- | --- | --- |
| steps (stage bounds) | 1049 (280/595/970/1029/1049) | 1495 (416/883/1439/1475/1495) |
| training tokens | 288.7M (2202.5 16k-units/rank) | 410.0M (3128 units, +42%) |
| record time | 27.837 s | 24.974 s |
| plain step-cut price | 120 ms/mnat (our kit) | #435 measured 0.18 mnat/step at ~21 ms/step -> ~118; #461's steps ~6% faster -> **~110 ms/mnat** |
- Lean cost on #461 (estimate): per 16k tokens the GEMM FLOPs fall to 0.44x (512x256 vs 768x384) and the casts and
  aux_v bytes to 0.67x; small GEMMs are launch/memory bound, so ~0.55-0.70x of #422's 0.068 ms/16k = 0.037-0.048 ms
  x 3128 units = 0.12-0.15 s, plus a per-step part ~0.02-0.04 ms x 1495 = 0.03-0.06 s: **~0.15-0.21 s (range
  0.10-0.25 s)**, about 0.6-0.8% of the run. Unmeasured: pool A measures it.
- Break-even gain: 0.9-2.3 mnat. Port gain on #422: 2.85 +/- 0.37 mnat. Net if the gain holds: ~+0.13 s (+0.06 to
  +0.21); if it shrinks to 2/3 (1.9 mnat): ~0; if it halves: a loss.
- Rule-2 headroom: #461's mean 3.278169, SD 1.93 mnat; the n=16 bar is 3.28 - 2.602 x 1.93/4 = 3.278744, so only
  ~0.6 mnat of slack. A record must spend the gain as a step cut: cut <= (gain + 0.6 mnat) / 0.18 per step, e.g.
  2.85 mnat -> ~19 steps (-0.40 s) minus the read's ~0.18 s = **~-0.2 s**.

## What in #461 can change the gain (most to least risk)
1. **Longer training** (+42% tokens, 1495 steps): inductive-bias gains usually shrink with more training. High risk,
   direction known (smaller), size unknown.
2. **Narrower model** (512 wide, 4 heads; #430/#433): the read is a larger share of a smaller model, and z is now the
   full residual width. Direction unknown; medium.
3. **Eval-time suffix backoff** (#461): mixes in-document longest-suffix continuations into the prediction. It covers
   repeated text; Chorus's z is a learned global bigram/trigram table, so the overlap is partial. Medium-low.
4. **Window schedule + paired-reach cap** (#421 line, WINDOW_SCHEDULE): layer 8 is a short-window layer and its early
   windows are smaller; a local n-gram read may help more there. Low-medium, likely helps.
5. **n-gram table training** (hit-scaled sparse Adam #423, no decay before first update #436): z slightly better
   trained. Low.
6. Layer 8's parallel MLP became a rank-256 relu^2 residual; momentum spectral filter on vo_bank (#430); MUDD 12 -> 8
   groups; MLP hidden 2048; sampled head dW (#461). Low; the sampled head dW adds gradient noise upstream, which
   matters for the static scale (below).

## Can the cuts (layer 8 only, no pad, static scale) transfer safely?
- Layer 8 only, no pad: yes, same layer roles and identical hook lines (table above).
- Static e4m3 gradient scale (fixed range |g| < 2, normal down to ~7e-5): the basis (1/448, gate < 2) is unchanged,
  but #461's gradient scale is not measured. gpu_check uses synthetic gradients. Proposal: a smoke-only probe
  (env knob, off in pools) printing layer 8's real dv amax and the fraction that saturates or underflows.
- fp8 GEMMs and glue_fp8_t: same ops, same per-device fix (f81815a) needed in gpu_check.

## Protocol and setup differences (the kit must change)
- #461 runs **8 seeds per process** (SCREEN_SETTINGS trials, model reset in place between trials; the sampled-head
  counter carries across seeds), via `run.sh` with ~20 env defaults and `NUM_SCHEDULED_ITERATIONS=1455`. Its
  `runner.py` does ABBA blocks of 8 (base/ and cand/ sibling trees) and writes `runs.csv`. Our one-run-per-process
  pools would be a different experiment: reuse #461's runner; statistics from runs.csv.
- Proof lines: one `CHORUS ...` line per process, one `CHORUS_CHECK` per trial.
- Dependencies beyond our image: quack-kernels 0.6.5, nvidia-cutlass-dsl 4.8.0, polar-switch `6f382f1e` on
  PYTHONPATH (Python 3.12, torch 2.10.0+cu128, Triton 3.6.0, the same FA3 kernel snapshot `64c1e6d` as our smoke).
- Node time: one compile per block of 8, so ~8-10 min per block (estimate): 16 v 16 (4 blocks) ~40 min.

## Port plan (on the user's signal)
1. Branch `experiment/chorus-461` from `6a5a4e7`; chorus.py with lean (default) and off only (smaller PR diff).
2. Hooks: gpt.py init + aux_v, attention.py `-1` view, training.py labels, train_gpt.py proof/check per trial.
3. CPU tests at 512/4 dims; gpu_check with the per-device fix; optional dv probe.
4. Kit: #461's runner with base = #461, cand = ours; smoke = one 2-seed block per arm.
5. Pool A (16 v 16 ABBA, 1495 steps): gain and cost; it pre-registers the cut (<= (gain + slack)/0.18 steps, at
   ~110 ms/mnat). Pool B (16 v 16 at the cut): rule 2 and time -> PR.

## Decisions for the user
- PR scope: lean + off only (proposed), or keep fp8/proj too.
- Validation read: fp8 as on the 5090 (proposed, matches the evidence) or bf16.
- The smoke-only dv probe for the static scale (proposed).
- Pool A first (proposed) or straight to a cut pool on the #422 gain (cheaper, risky with 0.6 mnat slack).
