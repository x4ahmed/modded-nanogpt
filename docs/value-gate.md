# Phase 5 · Projection value gate

**Status 2026-12-27 · Missed the bar, not expanded.** Seed 999: loss −0.001563, time +31.999 s
(+4.453%). Below the pre-registered 0.002, and slower than the +0.5–2% estimate. GatedV not run.

Independent branch `experiment/value-gate`
from `pr422-moe-baseline` at `f369135`. Knob `RTX_VALUE_GATE=1` (default off = the #422 port).

[Abstention and Noise Filtering](https://arxiv.org/abs/2609.22005), Sec. 3.3, Eq. 6: each head
scales each source token's value before attention averages them.

    g_j = sigmoid(w_h · v_j + b_h),   v_j ← g_j v_j

At 124M the paper reports −0.0091 loss for the gate alone and −0.0054 for adding it to a sink logit
(three paired seeds, 1.6B FineWeb-Edu tokens, a different model and optimizer).

## Choices (user, 2026-12-27)

- All seven attention layers 0, 1, 2, 3, 5, 8, 10, six heads each.
- The gate reads and scales the projected value only (W_V x, as the kernel returns it). The token
  value embedding on layers 1, 2, 8, 10 is added afterwards, unscaled. XSA on layers 1 and 3 sees
  the gated value plus the embedding, as attention does.
- Paper init w = 0, b = 4: the gate starts at 0.982, so step 0 differs from #422 by that scale.
  No weight decay. Adam settings copied from `ssmax_scale` (replicated, betas 0.9/0.99, lr_mul 0.5).

## Implementation

- `track_1_short/portable/value_gate.py`: `value_gate_w` [7, 6, 128] and `value_gate_b` [7, 6].
  Half-width value layers 1 and 8 read the leading 64 channels. 4,650 used parameters.
  Created after CPLM with no RNG draw, so every other parameter starts as in the control.
- `model/attention.py`: applied after both projection paths (FP8 training, bf16 validation),
  before the value embedding is added and before paired layers 0/2/5 interleave their heads.
  Pure torch inside the compiled graph: 384 or 768 multiply-adds per token per head-layer, fused
  by Inductor with the neighbouring elementwise work. Measured overhead is unknown until the pair.
- Startup proof: `RTX_VALUE_GATE layers=0,1,2,3,5,8,10 heads=6 params=4650 init_bias=4`.
  Full runs end with `VALUE_GATE_CHECK learned=1 active_layers=0,1,2,3,5,8,10` after the per-layer
  `value_gate L<i>_w_max=... L<i>_b_min=... L<i>_b_max=...` line; it fails if any layer's gate
  never left its initialization. The smoke gate also runs `tests/check_value_gate.py`
  (compiled bf16 forward and backward against fp64 at widths 64 and 128).

## Verification (2026-12-27)

- CPU: `tests/test_value_gate.py` 8/8 (fp64 values and gradients, init and RNG, per-head and
  per-token independence, unused channels, wiring order, optimizer registration, learned check).
  Full suite 84/84 including the adapted pair-runner tests.
- Laptop RTX 3050: `check_value_gate` eager CUDA bf16 vs fp64, max relative L2 error 0.0029. No
  Triton on the laptop, so the compiled path and the full model run first on the 5090.

## RTX 5090 · seed 999 pair

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/value-gate && git pull --ff-only && bash tools/run_value_gate.sh
```

Pre-registered: more seeds (1000–1003) only if loss beats the fresh control by more than 0.002.
Report the time change separately. If it clears, compare GatedV (SiLU on values, no parameters)
on its own branch from `f369135`.

### Result (2026-12-27, seed 999, 2cf69e8)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| Value gate, 7 layers | 3.297341 / 718.611 | 3.295778 / 750.610 | −0.001563 | +32.0 s (+4.45%) |

- Lower loss, but 0.000437 short of the 0.002 bar, so no seeds 1000–1003 (pre-registered).
- About the same size as the context-demand row (−0.001342, +2.804%): both are one-seed gains inside
  the ~0.001 same-seed noise. The paper's −0.0091 did not carry over to #422.
- The time cost is 2–9x the estimate: the gate's per-token reduction over 128 channels and its
  backward probably do not fuse with the attention prologue, adding passes over V on 7 layers.
- At 20 s per millinat on the port this trade would need a far larger gain; not worth a faster kernel
  unless more seeds showed a bigger effect.
- Pair JSON on the cluster: `logs/pairs/20261227T001601169748Z/seed-999.json`.
