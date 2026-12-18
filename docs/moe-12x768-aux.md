# Phase 4, experiment 5 • Twelve 768-wide experts with auxiliary decay

**Status** — CPU checks passed. The combined RTX 5090 pair is pending.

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

Compare final validation loss and elapsed time within this pair. The separate seed-999
results (+0.002137 for twelve experts and −0.001558 for decay) need not add.
This pair measures the joint change. Isolating decay's contribution at 12 × 768 would
require a separate matched comparison with the same width and expert count.
