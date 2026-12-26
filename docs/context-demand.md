# Phase 5 · Context-dependent attention sharpness

**2026-12-26 · Seed 999 lowered loss by 0.001342 and added 2.804% time.**
The improvement missed the threshold for additional seeds. Independent branch
`experiment/context-demand-all` from `pr422-moe-baseline` at `f369135`.
The original two-layer candidate remains on `experiment/context-demand` at `eb17d1d`.
The [paper](https://arxiv.org/abs/2612.37972) controls span, locality,
recall and residual gating. This experiment isolates a different mechanism
using the same source of information. [SSMax](https://github.com/KellerJordan/modded-nanogpt/pull/409)
accounts for the visible key count. We let local token history also influence
the concentration of the weights. This cannot change which keys are visible
or reorder their scores within a head.

## Acceptance criteria

- Default off. With `RTX_CONTEXT_DEMAND=1`, apply the same rule throughout
  training and validation on all attention layers (0, 1, 2, 3, 5, 8, 10). Preserve the
  streams, mask, objective, optimizer schedule, compile flags and timing.
- For the existing signed bigram plus trigram vector e at each position,
  compute c = tanh(w · e) once. Each of the 42 participating heads gets a
  coefficient a. Scale its normalized rotary query by
  max(0.25, 1 + s × (log N − 5.5) + a × c) using the existing SSMax input.
  Initialize a to zero and w from a dedicated seeded generator. The two
  tensors add 810 trainable scalars under the SSMax Adam settings.
  Layers 0, 2 and 5 interleave pairs of heads. Both directions must use
  the original token and logical head indices for their offsets.
- Verify prefix independence, exact initialization, CPU gradients against
  float64, clamping, fused Q/K forward and backward, parameter registration
  and smoke isolation. Require `RTX_CONTEXT_DEMAND layers=0,1,2,3,5,8,10 heads=6 params=810`
  and a completion check for variable scores and nonzero gains in all seven layers.
  The table starts at zero so the two-update smoke gate uses a separate
  synthetic kernel check. The completion check applies to full runs only.

## RTX 5090 · All attention layers (2026-12-26)

Does a learned n-gram signal improve validation loss at 1,049 updates?

```bash
bash tools/run_context_demand.sh
```

### Result (2026-12-26, seed 999, candidate 3da65c6 inferred)

| Seed | #422 port loss / s | All layers loss / s | Loss change | Time change |
| --- | --- | --- | --- | --- |
| 999 | 3.297001 / 700.580 | 3.295659 / 720.221 | −0.001342 | +19.641 s (+2.804%) |

- The expansion rule required loss below 3.295001. The candidate finished
  0.000658 above that boundary. One pair cannot establish repeatability.
- This tests query scaling across all seven layers. It does not isolate
  the value of the n-gram signal versus a constant per-head offset, compare
  layer placements or test the paper's full controller.
- The launcher pins the control to `f369135` and checks full validation and
  activity in all seven layers. The supplied summary omitted commit hashes,
  per-layer gains and step timings, so the cause of the slowdown is unknown.
- The supplied `PAIR_COMPLETE` and `PAIRED_SUMMARY` refer to
  `logs/pairs/20261226T211702474440Z/seed-999.json`, label `context-demand-all`.

## Verification on 2026-12-26

The upstream search covered 346 PR titles and descriptions through #455,
targeted GitHub issue searches, and the query kernels on master, #422 and
#453. No matching n-gram control surfaced. This is a scoped novelty check.

All 81 CPU tests passed, including a simulated paired launch. Laptop RTX
3050 checks used real Triton query kernels with emulated FP8 matrix
multiplications. Paired, half-value and wide attention passed in eager
and compiled modes. A synthetic seven-layer test produced gradients for
all 42 gains, the shared projection, SSMax slopes and signed n-gram lookup.
Eager and compiled gradients differed by at most 1.11 × 10⁻⁷ in relative
L2 norm. The 5090 launcher runs the kernel check with native FP8.
