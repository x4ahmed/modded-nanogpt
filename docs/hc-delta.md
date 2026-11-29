# hc-delta: two residual streams in their lean form (Phase 3, P2 follow-up)

**Status (2026-11-30):** seed-999 pair done: -1.085 mnat / +4.615% time (code da9c457). Kill by the
pre-registered rule (gain under 2 mnat), noise-level. Whether to keep tuning is the user's call.

Branch `experiment/hc-delta` from `baseline` 5be1ba0, plus the pair runner (5201819) and the gate's
allocator fix (the gate half of 0e3f8d5). Knob off = the record's code path.

## Why
The n = 4 probe (`experiment/hc-streams`, docs/hc-streams.md) gave -6.34 mnat at +54.3% time on seed 999,
with an unfused 4-D stream state. Its learned write gains differed across streams mainly in layers 0-6.
The researcher's cost model: nearly all of the overhead is memory traffic, and only n = 2, early layers,
static gains can come near the +2.7% break-even (0.43% per mnat). User, 2026-11-29: build the 2-stream
variant, as fast as possible; later rounds tune it by knobs (layer range, static vs per-token, a / d init).

## Math
n = 2 streams without mixing (mHC 2512.24880, H_res = r I, static gains), written as the record's stream
C = (X1 + X2) / 2 (the model's x, its code and fused kernels unchanged) plus a deviation stream
D = (X1 - X2) / 2:
- read, H_pre = ((1 + a) / 2, (1 - a) / 2): the sublayer's norm input is C + a D;
- write, H_post = (1 + d, 1 - d): C <- r C + y (the record's write), D <- r D + d y, with r the record's
  resid lambda and y its added term (attention: o_gain carries the post-lambda; MLP: fp8 fold_p, or
  post_lambda * mlp_out in validation);
- merge: the mean readout is C, so D is dropped before layer RTX_HC_DELTA_LAST_LAYER + 1.
Caches, the layer-6 skip and the MUDD gates read C (the mean readout); the x0 / n-gram injections add to
both streams alike, so to C only. Layer 4's attention row (scale only) also scales D.

Sites at the default last layer 6: reads 0m 1a 1m 2a 2m 3a 3m 4m 5a 5m 6m, writes 0a 0m 1a 1m 2a 2m 3a 3m
4m 5a 5m (11 each, 22 fp32 parameters). 0a has no read (D = 0), 6m no write (D is dropped after it).

## Knobs (RTX_*, track_1_short/portable/config.py)
| knob | default | meaning |
| --- | --- | --- |
| RTX_HC_DELTA | 0 | 1 = on; 0 = the record (no hc_delta_* parameters, record optimizer table) |
| RTX_HC_DELTA_LAST_LAYER | 6 | D spans layers 0..L, L in 0-6 (sites per L: 1 3 5 7 8 10 11) |
| RTX_HC_DELTA_A_INIT | 0.75 | read gains +a, -a, +a, ... (mirrors hc-streams' 0.7 / 0.1 rotation) |
| RTX_HC_DELTA_D_INIT | 0 | write gains; 0 = the record's forward at init |
The three settings require RTX_HC_DELTA=1 (config asserts). hc_delta_a / hc_delta_d: Adam as post_lambdas
(betas 0.9 / 0.95, lr_mul 1, wd 0, replicated), next to it in scatter_order and work_order.

Proof line (startup): `RTX_HC_DELTA=1 last_layer=6 reads=11 writes=11 params=22 init=a+-0.75,d0 static`.
After the final result, off the clock: one `HC_DELTA sublayer=<s> a=<read gain> d=<write gain>` line
per live sublayer ('-' where the sublayer has no read or no write).

## Implementation and cost (track_1_short/portable/hc_delta.py, model/gpt.py)
D is one bf16 [1, T, 768] tensor, carried as (tensor, 0-D scale), so the first write aliases 0a's output
(no pass) and the 4a row multiplies the scale (no pass). A read is `x + (a s) D` as the norm's input: the
min-cut partitioner keeps the sum unsaved (CPU probe: one extra saved tensor, the input D), so Inductor
can fuse it into the norm kernel as one extra tensor read. A write is one `scale_add` (fused residual
helper; its backward forms the scalar gradients as row sums from the same reads). No 4-D tensors, no
einsum, no per-token coefficients, no fp32 copies; the port captures no CUDA graphs, so no new slots.

Estimate (not measured): a 16,384-token microbatch tensor is 25.2 MB. Forward ~31-41 extra passes (10
writes x 2-3, depending on whether Inductor fuses D's write with C's write over the shared y; 11 reads x 1),
backward ~55-77 (the D gradient chain, d y into y's gradient, the a / d / r row sums). 2.2-3.0 GB per
microbatch, ~1.4-2.0 ms at ~1.5 TB/s, against the ~41.7 ms average microbatch (837.5 s / 20,060):
about +3.3-4.8% time, above the +2.7% that -6.34 mnat pays for. Cheaper settings: LAST_LAYER=3 (7 sites,
~60% of the cost) or 5 (10 sites).

## Tests
CPU: tests/test_hc_delta.py (31): knobs; knob off builds nothing; the lean form equals an explicit two-
stream net (H_pre / H_post as above, mean readout, merge) to 1e-12 for random a, d at every last layer,
with matching a / d gradients; gradcheck; GPT.forward in fp64 (kernels as plain-torch stand-ins) at init
equals knob off exactly, training and validation; reads and writes in the spec order; one backward: d gets
a gradient on every site, a exactly 0 while D = 0, the record's parameters the record's gradients; a gets
gradients once d moves; fullgraph aot_eager traces (toy and the model) equal eager; optimizer table; the
gate keeps RTX_HC_DELTA* through its RTX_* wipe and sets the trainer's allocator config.
GPU gate (tests/check_rtx5090.py, run by run_pair.py first): the proof line, and after the first Adam
update a non-zero hc_delta_d gradient (`CHECK HC_DELTA grad d_nonzero=.../11 a_abs_max=0`).

## Pre-registered rule (researcher, 2026-11-29)
Seed-999 pair, `python -u tools/run_pair.py --seeds 999 --label hc-delta-early --candidate-env RTX_HC_DELTA=1`.
- Kill if loss delta >= -2 mnat (gain of 2 mnat or less). Changed from "> -4 mnat" by the user on
  2026-11-29, before any result, to leave room for tuning rounds (LAST_LAYER, init, cheaper kernels).
- Go to paired seeds 1000-1003 if loss delta <= -6 mnat AND time% <= 0.43 x |loss delta in mnat|.
- Between: the user decides.

## Results

### Seed-999 pair (2026-11-30, seed 999, code da9c457, rule 1cc402e)
Sarmata RTX 5090, one allocation, label `hc-delta-early`, `RTX_HC_DELTA=1` (last layer 6, a 0.75, d 0),
pair JSON `logs/pairs/20261129T223046Z/seed-999.json`; W&B `baseline-for-hc-delta-early-1gpu-seed-999`,
`hc-delta-early-1gpu-seed-999`.

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| hc-delta, layers 0-6, static | 3.295129 / 838.819 | 3.294044 / 877.534 | -0.001085 | +38.7 s (+4.615%) |

- Kill by the rule: -1.085 mnat is a gain of less than 2 mnat. n = 1; the port's paired-delta SD is
  0.45-1.36 mnat, so the gain is 0.8-2.4 SD from zero: noise-level.
- Time +4.615%, inside the +3.3-4.8% estimate above (the cost model held). Break-even is 0.43% per mnat,
  so -1.085 mnat pays for only +0.47%; the run costs 4.25% per mnat (P2 n = 4: 8.57; P1 groups: 2.44).
- Against P2 (n = 4, per-token gains, all 11 layers; -6.336 mnat / +54.29%): this kept 17% of the gain
  for 8.5% of the time. Against P1 (static per-group decay; -0.41 mnat / +1.0%, 3 seeds): the same
  pattern, static reweighting of the residual moves the loss little.
- Which of P2's three extras carried its gain (per-token gains, 4 streams, layers 7-10) is not separable
  from this run. P2's learned writes differed most in layers 0-6 (1.1-2.05x, late 1.05x) and its
  per-token scale grew 3-9x, so the late layers are the least likely source.
- Not yet seen: the gate's `CHECK HC_DELTA` line (`grep -h "CHECK HC_DELTA" logs/pair-hc-delta*.console.txt`).

### Learned weights (seed 999, candidate)
From `logs/run-20261129T224708Z-2111401.console.txt` (proof line present; peak allocated 19.99 GiB):

| Sublayer | 0a | 0m | 1a | 1m | 2a | 2m | 3a | 3m | 4m | 5a | 5m | 6m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a init | - | +0.75 | -0.75 | +0.75 | -0.75 | +0.75 | -0.75 | +0.75 | -0.75 | +0.75 | -0.75 | +0.75 |
| a learned | - | +0.9297 | +0.7202 | +1.4700 | +0.8257 | +1.3263 | +0.8781 | +1.2233 | +0.7305 | +0.9296 | -0.2697 | +0.3428 |
| d learned (init 0) | -0.3112 | -0.5474 | -0.1813 | -0.4242 | -0.0097 | +0.1233 | +0.1688 | +0.6240 | +0.6284 | -0.1516 | +1.4059 | - |

- The mechanism engaged: d left 0 on every write (largest 5m +1.41; 0m, 3m, 4m 0.55-0.63), so the
  two-stream writes (1 + d, 1 - d) split strongly; at 5m the second stream gets a negative write (-0.41).
- Reads: 4 of the 5 sites that started at -0.75 flipped positive; 5m kept its sign but shrank to -0.27.
  1m, 2m and 3m have a > 1, so their read weights ((1 + a) / 2, (1 - a) / 2) leave the 0-1 range (they
  subtract the other stream). Writes go mostly to one stream early (d < 0, layers 0-2a) and to the other
  later (d > 0, 2m-4m, 5m).
- So a learned and used static early split gave only -1.1 mnat (noise-level). Of P2's extras, per-token
  weights and/or 4 streams are the likelier source of its -6.3 mnat; the late layers stay the least likely.
