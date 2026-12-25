# Phase 4 · MoE and training efficiency

**Closed 2026-12-25.** We completed 33 matched training pairs on one RTX 5090
and a separate two-seed validation probe. No change advanced to 8 × H100.
The frozen #422 port remains unchanged.

## Findings

- Direct gradient accumulation on 8 × 1024 saved 7.486 s on average across
  two pairs. Both losses rose by less than 0.0001. The distributed code
  already uses the gradient buffer in place.
- Fused 16 × 768 beat stock #422 by 2.151%. With fusion on both sides,
  16 × 768 took 0.540% longer than 8 × 1024. The architecture alone
  showed no speed advantage.
- Canon-B with reuse and fusion lowered loss on both seeds but cost
  3.485% more time. The dual router's single-seed gain cost 19.567%.
- On 8 × 1024 the ANVIL profile projected 0.662 s saved per run. Training
  saved 1.356 and 14.237 s. The second seed's control varied by 6.828 s
  between batches. Transfer to 10 matrices per H100 rank remains untested.

## Experiment index

Numbers match [Ideas vs Results](https://app.notion.com/p/3b70b758a24e80a48b1ad83a7b776d1b).
The 21 entries cover 23 branches. Each link opens that branch's full notes.
Changes are candidate minus control. Negative values favor the candidate.
One seed means 999. Two seeds means 999 and 1000, with paired training
order reversed. Two-seed rows average the paired changes.

| Row | Experiment | Seeds | Loss change | Time change |
| --- | --- | ---: | ---: | ---: |
| 1 | [8 × 768](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/expert-reduction/docs/expert-reduction.md) | 1 | +0.005493 | −1.204% |
| 2 | [8 × 768 plus shared expert](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-shared/docs/moe-shared.md) | 1 | +0.001411 | +7.326% |
| 3 | [Auxiliary loss decay](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-aux-decay/docs/moe-aux-decay.md) | 1 | −0.001558 | −5.305% |
| 4 | [12 × 768](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-12x768/docs/moe-12x768.md) | 1 | +0.002137 | −1.267% |
| 5 | [12 × 768 plus auxiliary decay](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-12x768-aux/docs/moe-12x768-aux.md) | 1 | +0.003788 | −1.801% |
| 6 | [10 × 896](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-10x896/docs/moe-10x896.md) | 1 | +0.001449 | −0.104% |
| 7 | [64 × 128, top eight, BF16](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-64x128/docs/moe-64x128.md) | 1 | +0.005192 | +76.952% |
| 8 | [Two routers](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-dual-router/docs/moe-dual-router.md) | 1 | −0.002092 | +19.567% |
| 9a | [Canon-B](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/canon-b/docs/canon-b.md) | 1 | −0.002675 | +2.289% |
| 9b | [Canon-B with reuse and fusion](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/canon-b-fast/docs/canon-b-fast.md) | 2 | −0.001540 | +3.485% |
| 10 | [Canon-C](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/canon-c/docs/canon-c.md) | 1 | −0.000903 | +3.877% |
| 11 | [Product-key memory](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/product-memory/docs/product-memory.md) | 1 | +0.000507 | +7.268% |
| 12 | [Contrastive router](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/contrastive-router/docs/contrastive-router.md) | 2 | +0.007672 | +9.428% |
| 13 | [Expert threshold routing](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/expert-threshold/docs/expert-threshold.md) | 2 | +0.000644 | +2.560% |
| 14 | [Progressive MLP width](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/mlp-growth/docs/mlp-growth.md) | 2 | +0.008167 | +0.029% |
| 15a | [16 × 768](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-16x768/docs/moe-16x768.md) | 2 | −0.001077 | +0.849% |
| 15b | [16 × 768 with fusion](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-16x768-fast/docs/moe-16x768-fast.md) | 2 | −0.000638 | −2.151% |
| 16 | [16 × 1024 with delayed updates](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-16x1024-delay/docs/moe-16x1024-delay.md) | 2 | +0.001532 | +0.971% |
| 17 | [MUDD depth probe](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/mod-mudd/docs/mod-mudd.md) | 2 | +0.038601 | Validation only |
| 18 | [Fused 16 × 768 vs fused 8 × 1024](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-fused-shapes/docs/moe-fused-shapes.md) | 2 | −0.000214 | +0.540% |
| 19 | [ANVIL t128 on fused 16 × 768](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-16x768-anvil/docs/moe-16x768-anvil.md) | 2 | +0.000096 | −1.418% |
| 20 | [Gradient fusion on 8 × 1024](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-8x1024-fusion/docs/moe-8x1024-fusion.md) | 2 | +0.000048 | −1.057% |
| 21 | [ANVIL t128 on 8 × 1024](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-8x1024-anvil/docs/moe-8x1024-anvil.md) | 2 | +0.000385 | −1.091% |

## Controls and limits

Training used 1,049 updates with a fresh control for each pair. The default
was `pr422-moe-baseline` at `f369135` (8 × 1024, top-1). Row 18 used fused
8 × 1024. Row 19 used fused 16 × 768 with stock ANVIL. Rows 20 and 21
each used the original port and tested independent changes.

Row 3 had an unusually slow control. Row 7 changed precision and kernels.
Rows 12 and 13 use reported paired means because the seed 999 arm totals
were unavailable. Row 17 compared skipping with full execution on the
same weights and validation tokens. Its MUDD gate beat random skipping
but exceeded the loss limit, so sparse training never ran. The proposed
n-gram confidence gate was not tested. No timings are additive.
