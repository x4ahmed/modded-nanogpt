# Phase 5 · Progressive residual warmup (ProRes)

**Status 2026-12-27 · Closed: no variant helps.** Best is w32, neutral (−0.000265). Every longer
ramp costs +0.006 to +0.008; ramping attention hurts most. Nothing to carry to 8xH100.

Branch `experiment/prores` from `pr422-moe-baseline` at
`f369135`. Review and loss model: `docs/phase5.md` (main checkout), "Review · Progressive residual
warmup". Paper: [arXiv 2603.05369](https://arxiv.org/abs/2603.05369), Eq. 2–3.

## What it does

Each layer's branch output is multiplied by α(l, t). With `RTX_PRORES_SHAPE=linear` (paper),
α = min((t + 1)·L / (W·l), 1): layer rank l reaches 1 at step W·l/L, the deepest at step W.
`equal` ramps every layer as min((t + 1)/W, 1) (the paper's control for depth order).
`RTX_PRORES_BRANCHES` picks attention, MLP or both. l counts the 9 layers that have a branch
(0, 1, 2, 3, 4, 5, 6, 8, 10; layers 7 and 9 are empty), so L = 9. t + 1 keeps the first update's
gradients nonzero. α = 1 from step W on, so the final network is the control's.

## Implementation

- `track_1_short/portable/prores.py`: the [W + 1, 11, 2] table on the device and the address-stable
  `_prores_alpha` buffer, written in place by a device copy (no host sync) before each step's
  fp8 refresh and after the post-warmup reset. Non-persistent, so the reset leaves it alone.
- Folded into existing scales, no new kernels: the post-lambdas become p·α (attention o_gain, the
  MLP/MoE fold and its captured fp8 refresh, the bf16 validation path, layer 8's parallel MLP).
  Layer 10 (MUDD) has no post-lambda: α goes into its attention o_gain and multiplies its MLP
  output before mu[13]. At α = 1 every product is bit-identical to the control (tested).
- Proof lines: `RTX_PRORES steps=W shape=S branches=B layers=0,1,2,3,4,5,6,8,10 depth=9` at startup
  and `PRORES_CHECK final_alpha=1 ramp_end_step=W` after the final validation (full runs).

## Verification (2026-12-27)

CPU: `tests/test_prores.py` 7/7 (paper formula, depth order, equal and branch variants, empty
layers, in-place updates, final check, exactness at α = 1, wiring order). Full suite 84/84,
including the ProRes pair-runner tests. No GPU check on the laptop (needs Triton and FP8): the
2-update smoke on the 5090 is the first GPU run, inside every pair.

## Pre-registered grid · RTX 5090, seed 999

Each variant is its own fresh pair against `f369135`, in this order:

| Variant | W | Shape | Branches | Question |
| --- | --- | --- | --- | --- |
| w126 | 126 (12%) | linear | both | Paper fraction |
| w32 | 32 (3%) | linear | both | Short ramp, spares the peak-LR window |
| w262 | 262 (25%) | linear | both | Paper's best fraction |
| equal-w126 | 126 | equal | both | Depth order, or just a branch warmup? |
| attn-w126 | 126 | linear | attn | Attention only (MLP c_proj starts at zero) |
| mlp-w126 | 126 | linear | mlp | MLP only |
| w63 | 63 (6%) | linear | both | Fills the length curve |

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/prores && git pull --ff-only && bash tools/run_prores_batch.sh 2>&1 | tee logs/prores-batch.console.txt
```

About 3.5–4 h for 14 runs. A subset runs with names, e.g. `bash tools/run_prores_batch.sh w32 w63`.
Go (seeds 1000–1003): loss better than its control by more than 0.002 with no clear slowdown.
Kill a variant: loss worse by more than 0.001. Read the lengths as a curve, equal vs w126 as the
depth-order test, attn vs mlp vs both as the branch test.

## 8xH100 transfer

The schedule depends only on the optimizer step. Upstream #422 runs the same 1,049 updates, so
α(l, t) carries over unchanged and the fold points are the same model code. The cost should stay
near zero on Hopper. A winner needs its own `-h100` branch and an interleaved pool.

### Result (2026-12-27, seed 999, 5aeb2af)

Five of seven pairs ran, in this order. After w126 and w32, the user stopped w262 partway through
and dropped equal-w126.

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| w126 | 3.297476 / 704.255 | 3.303879 / 694.731 | +0.006403 | −9.5 s (−1.35%) |
| w32 | 3.297469 / 702.033 | 3.297204 / 696.610 | −0.000265 | −5.4 s (−0.77%) |
| w63 | 3.297266 / 703.950 | 3.303282 / 701.224 | +0.006016 | −2.7 s (−0.39%) |
| attn-w126 | 3.296648 / 701.736 | 3.304844 / 700.358 | +0.008196 | −1.4 s (−0.20%) |
| mlp-w126 | 3.296668 / 723.643 | 3.299277 / 698.396 | +0.002609 | −25.2 s (−3.49%) |

- Every pair passed `PRORES_CHECK final_alpha=1`. ProRes adds no compute, so the time deltas are
  drift; the mlp-w126 control ran slowly (723.6 s).
- The damage is a step, not a slope. A ramp ending at step 32 is neutral; ramps ending at 63 and 126
  cost about the same (+0.0060, +0.0064). It sets in between steps 32 and 63, inside the
  peak-learning-rate window (until step ~206).
- Attention is the sensitive branch. Ramping attention alone (+0.0082) costs more than ramping both
  branches together; ramping the MLP alone costs +0.0026. Muting attention while the MLP runs at
  full strength seems to unbalance the residual stream.
- The paper's −0.025 (130M Pre-LN, 100k AdamW steps) does not carry over to #422's 1,049-step run.
  It fits progressive MLP width (+0.0082): holding parts of #422 back early costs loss.
- Untested cause: the learned post-lambdas may grow during the ramp and overshoot when α reaches 1.
