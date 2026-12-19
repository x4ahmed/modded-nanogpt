# Phase 4 • Two independent top-1 routers

**Status (2026-12-19)** — Seed 999 cleared the loss threshold by 0.000092.
The dual router added 138.779 seconds (+19.567%) on the RTX 5090.
Repeatability and the source of the slowdown remain open.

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

### Result (reported 2026-12-19, seed 999)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
|---|---|---|---|---|
| moe-dual-router | 3.297229 / 709.233 | 3.295137 / 848.012 | −0.002092 | +138.779 s (+19.567%) |

- This was the largest paired loss improvement of the eight MoE trials so far.
  [Auxiliary decay](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-aux-decay/docs/moe-aux-decay.md)
  improved loss by 0.001558 against its own control. The difference of 0.000534
  is within typical single-seed variation.
- Matching the control time at the same update count would require cutting 16.37%
  from the candidate's time. Two dispatches per layer and smaller matrices may contribute.
  The completion line alone cannot identify the cause.
- The runner pins the control to `f369135`. The branch was published at `c3b12fe`.
  The supplied completion line omits the candidate hash, kernel paths and step timings.

Check the existing log on the cluster before spending more GPU time. Compare elapsed
times across matching step intervals. Look for kernel retries and fallback paths.

```bash
grep -E 'PAIR arm=|\[moe-check\].*(FAIL|fallback|cublas|torch)|step:(100|300|500|700|900|1000|1049)/1049 |PAIR_COMPLETE' ~/speed-run/modded-nanogpt/logs/phase4-moe-dual-router.console.txt
```

### Follow-up for quality confirmation

If the timing checks are clean, the following runs four new matched pairs on a single
allocated RTX 5090 in tmux. Estimated timed work is 104 minutes at seed-999 rates,
plus smoke checks, warmup and uploads. Keep the candidate unchanged for this comparison.

```bash
(
  set -eo pipefail
  source ~/venvs/nanogpt/bin/activate
  cd ~/speed-run/modded-nanogpt
  git fetch origin
  git switch experiment/moe-dual-router
  git merge --ff-only origin/experiment/moe-dual-router
  git show-ref --verify --quiet refs/heads/pr422-moe-baseline ||
    git branch --track pr422-moe-baseline origin/pr422-moe-baseline
  mkdir -p logs
  python -u tools/run_pair.py --check-baseline --seeds 1000 1001 1002 1003 \
    --label moe-dual-router --candidate-env RTX_MOE_GROUPS=2 2>&1 |
    tee logs/phase4-moe-dual-router-1000-1003.console.txt
)
```
