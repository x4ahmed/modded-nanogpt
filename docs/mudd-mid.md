# mudd-mid: per-token reads from existing snapshots at middle layers (Phase 3, design B)

**Status (2026-11-30):** seed-999 pair done (Phase 3 row 5, label mudd-mid-10, code 7bf7786): -1.30 mnat /
+2.073% time. Between Kill (> -1) and Go (<= -2 with time <= 0.43%/mnat): the user decides. Noise-level on one
seed; time just under the 2.1% ceiling, ~2x the estimate. Fairly tested (7 of 10 lanes mix_ratio >= 0.05); the
large reads are the cache[3] lanes at 5a / 5m, nearly static per token. Next, pre-registered and pending the
user's go: the lean round mudd-mid-c3 (4 cache[3] lanes, knob only), sections at the end.

Branch `experiment/mudd-mid` from `baseline` 5be1ba0, plus the pair runner (bd254c4) and the gate's allocator
fix (dc97aff), both cherry-picked from experiment/hc-delta. One idea; knob off = the record's code path.

## Idea (researcher's spec, 2026-11-30)
At 6 sublayer inputs in layers 4-9 the norm reads x plus per-token amounts of the layer-0 input (cache[0])
and the layer-3 snapshot (cache[3]): in = norm(x + sum_s c_{s,t} src_s). Read-only: nothing new is written
into the stream. norm is F.rms_norm without a weight, so a common scale cancels: x keeps weight 1, no x lane,
and c = 0 is exactly the record. Motivation: P2 (hc-streams, -6.3 mnat) and hc-delta (static, -1.1 / -1.2
mnat) point at per-token read weights as the part that carries the gain.

## Implementation (track_1_short/portable/mudd_mid.py, model/gpt.py)
- The c's are extra lanes of the post MUDD gate computed at the start of layer 4 (from x = cache[3]). The
  two gates share mudd_gate_w2 [2, 23, 64] / mudd_gate_b2 [2, 23]; the post gate reads rows 0..12 (attn[10] 6,
  x0[4,5,7] 3, bigram[4,5,9] 3, skip 1), so rows 13..22 exist at 0 and never get a gradient in the record.
  Knob on: the post gate's GEMM reads 13 + lanes rows (13 -> 23 outputs at 10 lanes); lane k = row 13 + k,
  linear, in site-string order (site-major, then the sources as listed), unpacked after the skip lane, so
  every existing lane keeps its index. No new parameter and no optimizer-table change: the rows keep the
  record's gate settings (Adam 0.9/0.99, lr_mul 0.1, record wd; b2 wd_mul 0; bf16; shared _mudd_gate_scale).
- Read at a site: x + c * src in bf16 (the record's x + x0 * x0_gates[i] form), then the existing norm (5a:
  attn_in = x at layer 5, plain norm, no value-embedding head). Training and validation. 8m: the mixed
  mlp_in and its fp8 copy also feed the parallel MLP. The stream x is untouched.
- Checked against the code: post gate 13 lanes / pre 23; 5a reads x (cache[7] not yet bound, layer 5 has no
  value-embedding gate); 8a / 10a read the shared norm(cache[7]) (illegal sites); layer 7 has no MLP (7m
  illegal); 4 and 9 run their MLP only. The port captures no CUDA graphs, so no graph slot is needed.

## Knobs (RTX_*, track_1_short/portable/config.py)
| knob | default | meaning |
| --- | --- | --- |
| RTX_MUDD_MID | 0 | 0 = the record (byte-identical path); 1 = the reads |
| RTX_MUDD_MID_SITES | `4m:0,5a:0+3,5m:0+3,6m:0,8m:0+3,9m:0+3` | 10 lanes; needs RTX_MUDD_MID=1 |
Grammar `<layer><a|m>:<src>[+<src>]`, comma separated, src in {0, 3, 7}. Legal sites 4m 5a 5m 6m 8m 9m;
source 7 only at 8m / 9m; each site once, distinct sources per site, at most 10 lanes (asserted at import).
Default lanes: 4m:0 = row 13; 5a:0,3 = 14,15; 5m:0,3 = 16,17; 6m:0 = 18; 8m:0,3 = 19,20; 9m:0,3 = 21,22.

Proof line: `RTX_MUDD_MID=1 sites=4m:0,5a:0+3,5m:0+3,6m:0,8m:0+3,9m:0+3 lanes=10 gate=post rows=13..22 init=0`.
After the final result, off the clock: one validation batch through the uncompiled model, no grad, one line
per lane in lane order, `MUDD_MID site=5a src=cache3 c_mean= c_sd= c_absmax= mix_ratio=` with mix_ratio =
rms(c * src) / rms(x). Deviation from "eager": the model runs eager but FlexAttention is torch.compile'd on its
own for this forward (mudd_mid.fused_flex_attention), because uncompiled FlexAttention materialises every
[T, T] score (65,536 tokens: ~100 GB). Costs ~1-2 min of compile after the result line; the smoke gate runs it.
GPU gate (tests/check_rtx5090.py, keeps RTX_MUDD_MID / _SITES through its RTX_* wipe): the proof line;
`CHECK MUDD_MID grad w2_rows_nonzero=10/10 b2_rows_nonzero=10/10` at the first Adam step; all 10 report
lines finite.

## Tests (tests/test_mudd_mid.py, 33; suite 66/66)
GPT.forward itself in fp64 with plain-torch kernel stand-ins (hc-delta's harness): (1) knob off = the frozen
baseline's gpt.py (git show 5be1ba0) bit for bit, forward (train and eval) and every gradient; post gate 13
lanes; (2) knob on at init = knob off (forward and record gradients within 1e-12), rows 13..22 of w2 / b2 get
nonzero gradients; (3) with nonzero rows every sublayer input equals an fp64 reference norm(x + sum c src),
c recomputed from the gate's weights and the gate's own input, x / cache[0] / cache[7] taken from the residual
scale calls, training and validation, default sites and `9m:7+0+3,5a:3,8m:7`; the 8m parallel MLP gets the
mixed input; the report lines match the reference statistics; (4) gradcheck of the read; (5) fullgraph
aot_eager trace = eager (forward and gate / MLP gradients); (6) parser legal / illegal strings, lane order;
(7) the gate keeps the knobs through the wipe, proof line = the model's, report-line parser; (8) knob off: the
unused rows get an exactly-zero gradient and stay exactly 0 through the record's Adam step
(AnvilAndAdam._adam_update_step, which the fused replicated kernel mirrors). Also: every forward change sits
under `if self.mudd_mid` (AST), no new parameter, optimizer labels unchanged. Mutation check: a lane offset by
one, a read that writes the stream, an unmixed parallel MLP input and a missing 5a read each fail the tests.

## Cost estimate (researcher, not measured)
~0.06-0.10% per lane, +0.6-1.2% for 10 lanes (ceiling 2.1%); memory ~0 (cache[0], cache[3] already live).

## Pre-registered rule for the first pair (researcher, 2026-11-30)
`python -u tools/run_pair.py --seeds 999 --label mudd-mid-10 --candidate-env RTX_MUDD_MID=1`.
- Go to seeds 1000-1003 if loss <= -2 mnat AND time% <= 0.43 x |mnat|.
- Kill if loss > -1 mnat. Otherwise the user decides.
- If time > +2.1%, profile before judging time (the loss verdict stands).
- If mix_ratio < 0.05 at every site, report "not tested fairly", not Kill.

## Risks
- The gate's lr_mul 0.1 and the shared _mudd_gate_scale may keep c small (watch mix_ratio).
- The new lanes push gradient into the shared _mudd_gate_scale (it scales every post- and pre-gate lane).
- 8m / 9m coefficients come from layer 4's x (cache[3]), not from those layers' own input.
- Part of the gain may already be taken by the record's x0 / n-gram injections and the layer-6 skip.

## Commands (Sarmata 5090, inside the allocation, in tmux)
```bash
tmux new -s mudd-mid
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/mudd-mid && git pull --ff-only
RTX_MUDD_MID=1 python -u tests/check_rtx5090.py --seed 999 2>&1 | tee logs/smoke-mudd-mid.console.txt
python -u tools/run_pair.py --seeds 999 --label mudd-mid-10 --candidate-env RTX_MUDD_MID=1 2>&1 | tee logs/pair-mudd-mid-10.console.txt
```

## Row 5: seed-999 pair, default 10 lanes (2026-11-30)
Question: do per-token reads of cache[0] / cache[3] at six middle sublayers recover part of P2's -6.3 mnat at
a small time cost? Command as above (label mudd-mid-10, `--candidate-env RTX_MUDD_MID=1`, default sites).

### Result (2026-11-30, seed 999, code 7bf7786, Sarmata RTX 5090, logs/pairs/20261130T014404Z)
| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| 10 lanes (default sites) | 3.294800 / 839.427 | 3.293500 / 856.830 | -0.001300 | +17.403 s (+2.073%) |

W&B: baseline-for-mudd-mid-10-1gpu-seed-999, mudd-mid-10-1gpu-seed-999.
- By the rule: -1.30 mnat is between Kill (> -1) and Go (<= -2): the user decides. n=1; with the project's
  paired SD of 0.45-1.36 mnat it is 1.0-2.9 SD from 0, 0.2-0.7 SD from -1 and 0.5-1.6 SD from -2: noise-level.
- Time +2.073%: inside the 2.1% ceiling (no profiling forced by the rule), 1.7-3.5x the +0.6-1.2% estimate;
  0.21% per lane against 0.06-0.10%. At 0.43%/mnat, -1.3 mnat pays for only +0.56%; the time costs ~4.8 mnat,
  net ~+3.5 mnat worse. Passing Go at -2 mnat would need <= 0.86%.
- Against Phase 3 (loss mnat / time %, %/mnat): P2 hc-streams -6.34 / +54.3 (8.6); hc-delta row 3 n=2 static
  -1.09 / +4.6 (4.3); row 4 n=4 static -1.17 / +12.3 (10.6); P1 resid-groups seed 999 -1.40 / +1.10, 3-seed
  mean -0.41 / +1.00 (2.4); this row -1.30 / +2.07 (1.6). Best loss-per-time so far after P1's seed 999, and 21%
  of P2's loss for 3.8% of its time; per-token reads alone are no larger than static streams on one seed.
- Logs (user, 2026-11-30): baseline logs/run-20261130T014404Z-2397984.console.txt (5be1ba0), candidate
  logs/run-20261130T020025Z-2400092.console.txt (7bf7786). The trainer's own lines confirm final_val_loss=3.294800 /
  training_time_ms=839427 and 3.293500 / 856830 (the "00" endings are real values). Peak memory 19.99 GiB in both
  arms. Proof line present. The gate's `CHECK MUDD_MID grad ...` line is not in this console log (it may live
  in the smoke gate's own output; not seen).

### Diagnostics (2026-11-30, seed 999, candidate, one validation batch after the result)
| Lane | c_mean | c_sd | c_absmax | sd / abs(mean) | mix_ratio |
| --- | --- | --- | --- | --- | --- |
| 4m:0 | -2.46 | 1.449 | 8.438 | 0.59 | 0.0853 |
| 5a:0 | -1.682 | 0.4821 | 4.25 | 0.29 | 0.03338 |
| 5a:3 | -1.127 | 0.1121 | 1.797 | 0.10 | 0.5824 |
| 5m:0 | +0.1673 | 1.261 | 4.438 | 7.5 | 0.02617 |
| 5m:3 | -0.5358 | 0.09521 | 0.9961 | 0.18 | 0.3102 |
| 6m:0 | +3.046 | 2.023 | 9.812 | 0.66 | 0.05813 |
| 8m:0 | +0.6344 | 1.103 | 3.453 | 1.7 | 0.04171 |
| 8m:3 | +0.06952 | 0.07409 | 0.4844 | 1.07 | 0.08975 |
| 9m:0 | -3.12 | 0.7214 | 7.219 | 0.23 | 0.05781 |
| 9m:3 | +0.2919 | 0.06451 | 0.5703 | 0.22 | 0.149 |
- Fair test: 7 of 10 lanes have mix_ratio >= 0.05 (only 5a:0, 5m:0, 8m:0 are below), so not "not tested fairly".
- The big reads are cache[3] at layer 5: 5a (mix 0.58, c ~ -1.13) and 5m (0.31, c ~ -0.54) subtract the layer-3
  snapshot, so attention and MLP 5 read mostly what layers 3-4 added after it. Then 9m:3 (0.15) and 8m:3 (0.09).
- The 5a / 5m / 9m cache[3] coefficients barely vary per token (sd / abs(mean) 0.10-0.22): they act almost as
  static weights. 8m:3 is the exception (1.07), but it is small (c_absmax 0.48).
- cache[0] lanes vary a lot per token but add little: mix 0.026-0.085 (4m 0.085, 6m 0.058, 9m 0.058 are the
  largest; the lean round drops them).

## Lean round: 4 cache[3] lanes, mudd-mid-c3 (pre-registered 2026-11-30, PENDING THE USER'S GO)
Question: do the four cache[3] lanes keep row 5's loss at about 40% of its time? Knob only, no code change.
```bash
python -u tools/run_pair.py --seeds 999 --label mudd-mid-c3 --candidate-env RTX_MUDD_MID=1 --candidate-env RTX_MUDD_MID_SITES=5a:3,5m:3,8m:3,9m:3
```
- Time estimate: 4 x the measured 0.21% per lane = about +0.8% (assumes the cost scales per lane; part may be fixed).
- Rule: Go to seeds 1000-1003 if loss <= -1.5 mnat AND time% <= 0.43 x |mnat|; Kill if loss > -0.8 mnat; between
  = the user decides.
- Note: at the estimated +0.83%, the price part of Go needs loss <= -1.93 mnat; Go at -1.5 mnat needs time <= 0.65%.
