# Phase 5 · Context-dependent attention sharpness

**2026-12-26 · Pending RTX 5090 measurement.** Independent branch
`experiment/context-demand` from `pr422-moe-baseline` at `f369135`.
The [paper](https://arxiv.org/abs/2612.37972) controls span, locality,
recall and residual gating. This experiment isolates a different mechanism
using the same source of information. [SSMax](https://github.com/KellerJordan/modded-nanogpt/pull/409)
accounts for the visible key count. We let local token history also influence
the concentration of the weights. This cannot change which keys are visible
or reorder their scores within a head.

## Acceptance criteria

- Default off. With `RTX_CONTEXT_DEMAND=1`, apply the same rule throughout
  training and validation on long-window layers 3 and 10 only. Preserve the
  streams, mask, objective, optimizer schedule, compile flags and timing.
- For the existing signed bigram plus trigram vector e at each position,
  compute c = tanh(w · e) once. Each of the 12 participating heads gets a
  coefficient a. Scale its normalized rotary query by
  max(0.25, 1 + s × (log N − 5.5) + a × c) using the existing SSMax input.
  Initialize a to zero and w from a dedicated seeded generator. The two
  tensors add 780 trainable scalars under the SSMax Adam settings.
- Verify prefix independence, exact initialization, CPU gradients against
  float64, clamping, fused Q/K forward and backward, parameter registration
  and smoke isolation. Require `RTX_CONTEXT_DEMAND layers=3,10 heads=6 params=780`
  and a completion check for variable scores and nonzero gains in both layers.
  The table starts at zero so the two-update smoke gate uses a separate
  synthetic kernel check. The completion check applies to full runs only.

## RTX 5090

Run `bash tools/run_context_demand.sh` on the experiment branch. This checks
both arms, then runs the frozen control and candidate with seed 999, 1,049
updates and full validation. Compare final loss and time within the pair.
Consider seeds 1000–1003 only for a loss change below −0.002. If successful,
compare with constant offsets to isolate the value of the token signal.
The reduced n-gram table on RTX may affect transfer to 8 × H100.

## Verification on 2026-12-26

The upstream search covered 346 PR titles and descriptions through #455,
targeted GitHub issue searches, and the query kernels on master, #422 and
#453. No matching n-gram control surfaced. This is a scoped novelty check.

All 80 CPU tests passed, including a simulated paired launch. Laptop RTX
3050 checks used real Triton query kernels with emulated FP8 matrix
multiplications. The synthetic two-layer test propagated gradients through
the signed n-gram lookup, projection, gains and SSMax slopes. Eager and
compiled gradients differed by at most 6.43 × 10⁻⁸ in relative L2 norm.
The 5090 launcher runs the kernel check with native FP8. No training
speed or quality measurement is available yet.
