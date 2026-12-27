# Phase 5 · Chorus n-gram value read

**2026-12-27 · Built, not yet run.** Branch `experiment/chorus` from `pr422-moe-baseline` at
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
