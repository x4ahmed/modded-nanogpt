# Phase 5 · Chorus n-gram value read

**2026-12-27 · Seed 999 run: proj is the best Phase 5 loss gain (−0.004199) but misses its
pre-registered price bar (needs ~5.9 mnat for +2.52% time). Identity misses its bar.**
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

## Where the extra time could go (code reading, 2026-12-27)

The measured cost is about 1.2 ms per 16,384-token microbatch (≈20 s over ~16,800 microbatches), against
about 42 ms per microbatch for the control. Not a launch cost: the forward and backward are CUDA-graph
replays, and the new Adam parameters join #422's flat replicated update (one fused launch).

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
