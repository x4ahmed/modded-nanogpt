# moe-16x1024-delay

**Status (2026-12-20)** The larger bank with delayed expert updates lost on both metrics in both pairs. Neither screening target was met.

## Acceptance criteria

Branch `experiment/moe-16x1024-delay` starts from `pr422-moe-baseline` at f369135.
Enable with `RTX_MOE_EXPERTS=16 RTX_MOE_INTERVAL=2`. With the flags unset the control runs unchanged.

Run 16 experts of width 1024 at all five MoE sites. Average two steps of gradients in fp32 for the expert bank only. Perform one ANVIL update and FP8 publication per pair and flush the last single step. Leave the router and other optimizers on their original schedules.

Keep data, validation, schedule, 1049 updates, timing and compile flags fixed.
Require CPU reference, initialization or boundary checks, smoke validation and
confirmation of the actual configuration in each training log. Compare seeds
999 and 1000 against fresh controls in opposite orders on one RTX 5090.
Look for at least 2% mean time saved with at most +0.002 mean loss and
consistent savings. A loss improvement above 0.002 with no slowdown is
also worth confirming. Report both pairs even if the means miss the targets.

## Design and verification

Each token visits one expert per MoE layer at 1, 3, 5, 6 and 8. The
bank doubles to 125.8M parameters. This tests whether the added
capacity can improve loss while reducing the update cost of the
larger bank. Forward, backward and accumulation still run on every
microbatch. This comparison measures the combined change against
8 × 1024. It does not isolate cadence from expert count.

Every two training steps the fp32 accumulator releases the sum divided
by 2 × 8, where 8 is the unchanged virtual world size. The last update
uses one step divided by 8. On skipped steps the expert gradient stays
unset so ANVIL momentum, weight decay, FP8 publication and column
rebuilding also skip. Activation scales and tail averaging retain their
usual schedules. The learning rate is unchanged on update steps.
Check `RTX_MOE pr=422 experts=16 hidden=1024 topk=1` and
`EXPERT_UPDATES count=525 pending=0`. The latter checks actual FP8
publication calls against released gradients, excluding warmup.

## Running on one allocated RTX 5090

For this branch alone, run `bash tools/run_phase4_pair.sh` from its clean
checkout. For all three branches, fetch origin first, then use
`git show origin/experiment/mlp-growth:tools/run_growth_batch.sh | bash`
in the repository root with the nanogpt environment activated. The
batch checks the control once and each candidate before training.
Use the paired JSON under `logs/pairs/` and the timestamped
`logs/growth-batch-*.console.txt` files. A failed experiment is marked
`PAIR_FAILED`. The batch returns a failure status even if later pairs pass.

## Paired RTX 5090 results (2026-12-20)

The batch used the following command on the allocated node.

```bash
source ~/venvs/nanogpt/bin/activate &&
cd ~/speed-run/modded-nanogpt &&
git fetch origin &&
set -o pipefail &&
git show origin/experiment/mlp-growth:tools/run_growth_batch.sh | bash
```

The pasted PAIR_COMPLETE and PAIRED_SUMMARY lines cover seeds 999 and 1000.
The launcher pins 8 × 1024 top-1 #422 at `f369135` for 1,049 updates.
The candidate revision `0f7c6dc` and run order are inferred from the launch
branch and command. The excerpt omitted the arm hashes and memory reports.
All differences are candidate minus that seed's fresh control.

| Seed | Control loss / s | Candidate loss / s | Loss change | Time change |
| --- | --- | --- | --- | --- |
| 999 | 3.297123 / 718.772 | 3.298436 / 729.106 | +0.001313 | +10.334 s (+1.438%) |
| 1000 | 3.295854 / 717.568 | 3.297604 / 721.188 | +0.001750 | +3.620 s (+0.504%) |

Means follow the runner's display precision. Sample SD, standard error
and paired t use the printed arm values. Two pairs give one degree of
freedom, so treat these as screening results.

| Change | Mean | Sample SD | SE | Paired t |
| --- | --- | --- | --- | --- |
| Loss | +0.001532 | 0.000309 | 0.000219 | +7.01 |
| Seconds | +6.977 | 4.748 | 3.357 | +2.08 |
| Percent | +0.971 | 0.660 | 0.467 | +2.08 |

- The 16 × 768 candidate kept the original update cadence and reduced loss by 0.001077 on average. This branch changed both width and cadence relative to that candidate. Neither comparison identifies the effect of cadence alone.
- Halving the update frequency left forward, backward and per-microbatch gradient accumulation in place. There was no net speed gain. I would prioritize profiling the 16 × 768 branch over another delayed run.
