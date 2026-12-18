# Phase 4, experiment 5 • Twelve 768-wide experts with auxiliary decay

**Status (2026-12-18)** — The combined RTX 5090 run saved 13.279 seconds on seed 999
but increased validation loss by 0.003788. It missed the threshold for additional seeds.

Does reducing the router's load-balancing weight recover quality while preserving the time
saving seen with twelve narrow experts? This experiment starts from `pr422-moe-baseline`
(`f369135`). It uses the 12-expert routing and initialization from `83f8052` and the
linear schedule from `242328c`. Both keep top-1 routing in layers 1, 3, 5, 6 and 8.

| Arm | Experts × width | Auxiliary weight over 1,049 updates |
|---|---|---|
| Fresh control | 8 × 1,024 | 0.01 throughout |
| moe12x768-aux0 | 12 × 768 | 0.01 at step 0, 0.005 at 524, 0 at 1,048 |

Run on one allocated RTX 5090 in tmux, with no other jobs using that checkout or GPU.

```bash
(
  set -eo pipefail
  source ~/venvs/nanogpt/bin/activate
  cd ~/speed-run/modded-nanogpt
  git fetch origin
  git switch experiment/moe-12x768-aux
  git merge --ff-only origin/experiment/moe-12x768-aux
  mkdir -p logs
  bash tools/run_phase4_pair.sh 2>&1 | tee logs/phase4-moe12x768-aux0.console.txt
)
```

The launcher smoke-tests each arm for two updates, then runs the full seed-999 pair
in baseline-first order. The runner requires both candidate lines in its training log.

```text
RTX_MOE pr=422 experts=12 hidden=768 topk=1
RTX_MOE_AUX start=0.01 end=0 schedule=linear
```

### Result (2026-12-18, seed 999)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
|---|---|---|---|---|
| moe12x768-aux0 | 3.297508 / 737.249 | 3.301296 / 723.970 | +0.003788 | −13.279 s (−1.801%) |

- The loss penalty was 2.10 millinats per 1% of time saved. The earlier speed experiments
  used a limit of 1.2. One pair cannot establish a typical speedup.
- Adding the separate loss changes for twelve experts (+0.002137) and decay (−0.001558)
  predicted +0.000579. The observed penalty exceeded that estimate by 0.003209.
- The penalty was 0.001651 larger than the penalty for twelve experts alone. Each run
  had its own baseline. This comparison cannot isolate the effect of decay at 12 × 768.

The user supplied the completion line and the path `logs/pairs/20261218T163042Z/seed-999.json`.
The runner pins the control to `f369135`. The branch was published at `5ac80c1`, but the
completion line omits the candidate hash. The JSON and per-step timings were unavailable.
