# hc-delta: n static residual streams in their lean form (Phase 3, P2 follow-up)

**Status (2026-11-30):** round 1 (n = 2, layers 0-6) seed-999 pair done: -1.085 mnat / +4.615% time (code
da9c457), Kill by its rule. Round 2 (user, 2026-11-30: "let's try the streams, fixed weights, fast version,
then we will start ablating from there to check which component is responsible for which observation"): n
streams through all 17 sublayers, behind RTX_HC_DELTA_STREAMS / RTX_HC_DELTA_LAST_LAYER (section below). First
pair done 2026-11-30 (n = 4, all layers, static, code c400c37): -1.166 mnat / +12.325% time, so by the rule
per-token weights carry most of P2's gain (n = 1). Static n = 4 all layers is about equal to static n = 2
layers 0-6. Whether to continue, and with which per-token design, is the user's call.

Branch `experiment/hc-delta` from `baseline` 5be1ba0, plus the pair runner (5201819) and the gate's
allocator fix (the gate half of 0e3f8d5). Knob off = the record's code path.

## Round 2: n static streams, all layers (ablation anchor)

Question (researcher, 2026-11-30): how much of P2's -6.34 mnat (n = 4, per-token H_pre / H_post, all 17
sublayers) survives with static weights at n = 4? HC paper (2409.19606, Table 2): width gave about 2/3 of
the gain, per-token weights about 1/3. This run is the anchor; the ablations follow from it.

### Math (portable/hc_delta.py)
n static streams X_j without mixing (H_res = r I), written in a fixed basis B ([n, n-1], zero-sum orthogonal
columns, B^T B = 2 I): X_j = C + sum_k B[j,k] D_k, where C = mean_j X_j is the record's x (its code and fused
kernels unchanged) and D_1..D_{n-1} are bf16 [1, T, 768] deviation streams. n = 2: B = (1, -1)^T (round 1);
n = 4: the Sylvester-Hadamard columns without the all-ones one (every entry +-1/sqrt 2, so every stream
enters every D_k and no read gain starts at 0); n = 3: Helmert.
- Read with static per-stream weights p: norm(sum_j p_j X_j) = norm(C + sum_k a_k D_k) with a = B^T q,
  q = p / sum(p) (norm removes the scale). n - 1 gains per read site.
- Write with static per-stream gains w: C <- r C + mean(w) y, D_k <- r D_k + mean(w) d_k y,
  d = B^T (w / mean(w) - 1) / 2. mean(w) is not a parameter: at every write site it multiplies y, so
  the record's post-lambda already learns it (10a: the mu[9] row of MUDD's linear head). So C's write is
  exactly the record's (no extra pass, no extra coefficient), and n = 2 vs n = 4 differ only in n.
  The CPU test maps random static (p, w) with mean(w) != 1 onto (a, d, post-lambda * mean(w)) exactly.
- Readout = mean = C: every D_k is dropped after the last read.
Wiring through layer 10 (checked against gpt.py and hc-streams' `if self.hc_n` code): scale-only rows 4a,
7a, 7m, 9a scale every D_k (on the 0-D scale, no pass); the x0 / n-gram injections, the layer-6 skip and
the MUDD source terms (mu3 cache0, mu4 cache7, mu10 cache0, mu11 n-gram) add to C only; caches, the post
gate, cache[9], v_mudd and the MUDD coefficients read C; 8a and 10a read norm(cache[7]) (write only); 8m's
y is MLP + parallel MLP (one shared sum, then one write per D_k); layer 10 multiplies every D_k by the
per-token mu8 (1 + mu5) and adds d_k mu9 attn_out in one plain elementwise pass per D_k; 10m reads, never
writes (D unused after it); its normed input is also a post-loop MUDD source, as in hc-streams.

Sites (reads / writes): LAST_LAYER 0-6 as round 1 (11 / 11 at 6); 7 = 6; 8: 12 / 13; 9: 13 / 14; 10: 14 / 16
(hc-streams reads 15 and writes 17; the lean form drops 0a's read, where D = 0, and 10m's write).

### Knobs and init
| knob | default | meaning |
| --- | --- | --- |
| RTX_HC_DELTA_STREAMS | 2 | n = 2, 3 or 4 (2 = round 1's shapes and ops) |
| RTX_HC_DELTA_LAST_LAYER | 6 | 0-10; 7 = 6 (layer 7 has no compute sublayer) |
| RTX_HC_DELTA_A_INIT | 0.75 | read init: favourite stream weight / other = (1 + a) / (1 - a) = 7, i.e. hc-streams' 0.7 / 0.1 at any n (n = 2: +-0.75 as round 1); n > 2 needs abs(a) < 1 |
| RTX_HC_DELTA_D_INIT | 0 | every write gain d_k; 0 = the record's forward at init |
Favourite stream of the read at sublayer index s (0a = 0): (s - 1) mod n, hc-streams' s mod n rotation with
the streams relabelled (a symmetry). n = 4 init: |a_k| = 0.6 / sqrt 2 = 0.4243 on every read. Parameters:
hc_delta_a [reads] / hc_delta_d [writes] for n = 2, [reads, n-1] / [writes, n-1] for n > 2 (fp32, Adam as
post_lambdas). n = 4 all layers: 14 x 3 + 16 x 3 = 90. At init D = 0, so the read gains' gradient is exactly
0 until the writes move (first backward: every d_k gets a gradient through the reads, a gets 0).
Proof line: `RTX_HC_DELTA=1 streams=4 last_layer=10 reads=14 writes=16 params=90 init=a+-0.75,d0 static`
(round 1's line gained `streams=2`). After the final result, n > 2 report lines add the implied weights:
`HC_DELTA sublayer=0m a=+0.4243,+0.4243,+0.4243 d=... pre=0.7000,0.1000,0.1000,0.1000 post=1.0000,...`
(pre = 1/n + B a / 2, sums to 1; post = 1 + B d, mean 1). Gate: `CHECK HC_DELTA grad d_nonzero=48/48 a_abs_max=0`.

### Fix carried by round 2: fp32 scale after a rescale
Round 1's `rescale` kept the bf16 lambda as D's scale, so the next write multiplied two bf16 0-D lambdas in
bf16 (4m: bf16(r4m * r4a), off by up to 2^-9 against C's r4m * r4a). The deviation stream then decayed by a
slightly different factor than the mean, i.e. not exactly H_res = r I. Found by the cross-check below (the
9a row followed by 9m showed it at 1e-3). Fix: the scale is kept in fp32. n = 2 is therefore bit-identical
to 3ea0454 except at LAST_LAYER >= 5 (the 4a row before 4m's write): on the CPU test cases fp64 outputs moved
6e-6 relative and gradients up to 2e-4, far below bf16 training noise; round 1's -1.085 mnat stands.

### Cost estimate (not measured)
Round 1 measured +4.615% for 11 reads + 11 writes on one D: ~0.21% per site and D. Upper bound, every D_k
costing as much as the first: n = 4 layers 0-6, 3 x 22 sites = +13.8%; n = 4 all layers, 3 x 30 = +18.9%
(plus the 8m sum and layer 10's per-token write, small). Lower bound if Inductor shares the y and x reads
across the D_k (about a third of the traffic): +9.5% and +13%. So about +10-14% (layers 0-6) and +13-19%
(all layers), against P2's +54.3%. Memory: each D_k write keeps one 25.2 MB tensor per microbatch for the
backward, ~1.2 GB more than round 1 at n = 4 all layers (round 1 peak 19.99 GiB; P2 22.0 GiB).

### Pre-registered rule for the first pair (2026-11-30)
Seed 999, `RTX_HC_DELTA=1 RTX_HC_DELTA_STREAMS=4 RTX_HC_DELTA_LAST_LAYER=10` (static, all layers), label
`hc-delta-n4-all`. Loss judged, time recorded (not judged).
- Width carries most of P2's gain if loss delta <= -4.5 mnat.
- Per-token weights carry most of it if loss delta >= -2.5 mnat.
- Between: ambiguous; another seed or the user decides.
This anchors the ablations: next n = 4 layers 0-6 only (LAST_LAYER=6), then n = 2 vs n = 4.

```bash
python -u tools/run_pair.py --seeds 999 --label hc-delta-n4-all --candidate-env RTX_HC_DELTA=1 --candidate-env RTX_HC_DELTA_STREAMS=4 --candidate-env RTX_HC_DELTA_LAST_LAYER=10
```

### Result: row 4, n = 4 streams, fixed weights, all layers (2026-11-30, seed 999, code c400c37)
Sarmata RTX 5090, one allocation, label `hc-delta-n4-all`; W&B `baseline-for-hc-delta-n4-all-1gpu-seed-999`,
`hc-delta-n4-all-1gpu-seed-999`; pair JSON: the newest `logs/pairs/<UTC>/seed-999.json` (folder not pasted).

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| hc-delta n = 4, all layers, static | 3.294643 / 839.116 | 3.293477 / 942.536 | -0.001166 | +103.4 s (+12.325%) |

- By the rule: per-token weights carry most of P2's gain (-1.166 mnat is above -2.5). n = 1; with the
  port's paired SD of 0.45-1.36 mnat the result is 1.0-3.0 SD above -2.5, 2.5-7.4 SD above -4.5, and
  0.9-2.6 SD from zero (noise-level).
- Against P2 (n = 4, per-token, all layers, unfused; -6.336 mnat / +54.29%): static weights kept 18% of the
  gain for 23% of the time. The gap is 5.17 mnat; a cross-pair comparison has an SD of about 0.6-1.9 mnat,
  so the gap is 2.7-8.6 SD (one seed each): likely real, not certain.
- Against round 1 (n = 2, layers 0-6, static; -1.085 mnat / +4.615%): equal within noise (-0.08 mnat
  apart), with two knobs moved at once (n and the layer range). With static weights, more streams and the
  late layers added about nothing here. This differs from the HC paper at 1B (2409.19606, as cited by the
  researcher: static n = 2 about -12, n = 4 about -20 mnat).
- Time +12.325%, just below the +13-19% estimate: about 0.137% per site and D_k (90 = 30 sites x 3),
  against round 1's 0.21% (Inductor shares part of the traffic). Price 10.6% time per mnat; break-even is
  0.43% per mnat, so -1.166 mnat pays for only +0.50%.
- Baseline arm 3.294643 / 839.116 s is typical (0.2 SD from the five-seed mean; round 1 838.8 s, P2 837.5 s).
- Not yet seen: the proof line, the gate's `CHECK HC_DELTA` line, the `HC_DELTA sublayer=` weight lines,
  peak memory (estimate: round 1's 19.99 GiB plus ~1.2 GB).
- Next (researcher's ranking, the user decides): per-token reads from existing snapshots (cache[0],
  cache[3]) at a few middle-layer inputs, est. -1 to -3 mnat at ~1-2%; per-token MLP write gates on n = 1,
  0 to -1 mnat at 0.2-0.8%; n = 2 per-token in the early layers, ~6%.

### Tests (round 2)
tests/test_hc_delta.py (47): knobs; sites for every last layer; basis and init (q = 0.7 / 0.1 rotation);
the lean form equals an explicit static n-stream net (unnormalized H_pre, H_post with mean != 1, mean
readout, merge after the last layer) to 1e-12 for n = 2, 3, 4 at every last layer 0-10 on a toy with the
model's wiring through the MUDD recombination, bf16 lambdas; gradients equal (plain ops: 1e-10; the fused
scale_add sums scalar gradients in fp32: within 1e-6 of the gradient scale); gradcheck; GPT.forward in fp64
at init equals knob off bit for bit (n = 2 defaults and n = 4 all layers, training and validation); site
order; one backward; fullgraph aot_eager traces (toy and model, n = 4 all layers); n = 2 bit for bit against
3ea0454 plus the rescale fix (tests/data/hc_delta_n2_golden.pt, made from that tree); gate keeps
RTX_HC_DELTA_STREAMS through the RTX_* wipe; optimizer table.
One-off cross-check (not in the suite, it needs both worktrees): hc-delta n = 4 all layers against
hc-streams' own GPT.forward with phi = 0 (a static 4-stream net) at mapped gains, fp64: losses equal to
3.6e-15 (training and validation); record-parameter gradients equal to 1e-14, except resid_lambdas within
one bf16 ulp (the forward casts each lambda to bf16, and the lean form uses r twice, C and D).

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
