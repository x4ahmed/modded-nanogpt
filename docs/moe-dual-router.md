# Phase 4 • Two independent top-1 routers

**Status (2026-12-19)** — 78 CPU tests passed. RTX 5090 validation pending.

Does choosing two complementary half-width experts improve validation loss at the
same active width? Compare `experiment/moe-dual-router` with its direct parent
`pr422-moe-baseline` (`f369135`).

| Per MoE layer | Control | Dual router |
|---|---|---|
| Independent groups | 1 | 2 |
| Experts per group | 8 × 1,024 | 8 × 512 |
| Active experts per token | 1 | 2, one per group |
| Active hidden units | 1,024 | 1,024 |
| Possible selections | 8 | 64 pairs |

Both use layers 1, 3, 5, 6 and 8. The expert projections still contain 62,914,560
weights in total. The second router adds 30,720 weights across the five layers.
Each group sees the same normalized token and selects the largest probability from
its own eight-way softmax. Sum the two probability-weighted outputs and average the
two Switch losses before applying the unchanged 0.01 coefficient.

Each group's up projection starts from its half of the same control expert.
Both down projections start at zero. Router A takes the control draw and router B
uses an independent generator to preserve the rest of the model's initialization.
Both paths train in FP8 and validate in bf16. Two dispatches per layer can cost
more time. ANVIL handles each 512 × 768 matrix separately, so its usual shape-based
learning rate multiplier changes from 1.155 to 1.0. The comparison measures the
combined architecture and optimizer behavior.

## Seed 999 on one allocated RTX 5090

Run in tmux with no concurrent training in the checkout. The launcher smoke-tests
each arm before running a fresh control and candidate for 1,049 updates each.

```bash
(
  set -eo pipefail
  source ~/venvs/nanogpt/bin/activate
  cd ~/speed-run/modded-nanogpt
  git fetch origin
  git switch experiment/moe-dual-router
  git merge --ff-only origin/experiment/moe-dual-router
  mkdir -p logs
  bash tools/run_phase4_pair.sh 2>&1 | tee logs/phase4-moe-dual-router.console.txt
)
```

The launcher passes `RTX_MOE_GROUPS=2` to the candidate only. The smoke test checks
gradients for all ten groups at the second update. The pair runner verifies the
following candidate lines and stores both arms under `logs/pairs/`.

```text
RTX_MOE pr=422 experts=8 hidden=512 topk=1
RTX_MOE_DUAL groups=2 experts_per_group=8 active=1024 combine=sum aux=mean
```

Primary criterion for testing seeds 1000–1003 is a loss change below −0.002
(candidate minus control). Report time separately. Any later H100 proposal needs
matched timing on that hardware.
