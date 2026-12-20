# mlp-growth

**Status (2026-12-20)** Narrower early MLPs increased loss on both seeds. Timing went in opposite directions. Neither screening target was met.

## Acceptance criteria

Branch `experiment/mlp-growth` starts from `pr422-moe-baseline` at f369135.
Enable with `RTX_MLP_GROWTH=1`. With the flags unset the control runs unchanged.

Use 2048 of 2816 channels in each of the five dense ReLU² MLPs for updates 1–595, then all channels starting at update 596. Compute smaller GEMMs in both directions. Keep full optimizer shapes, the original initialization and zero gradients in dormant rows.

Keep data, validation, schedule, 1049 updates, timing and compile flags fixed.
Require CPU reference, initialization or boundary checks, smoke validation and
confirmation of the actual configuration in each training log. Compare seeds
999 and 1000 against fresh controls in opposite orders on one RTX 5090.
Look for at least 2% mean time saved with at most +0.002 mean loss and
consistent savings. A loss improvement above 0.002 with no slowdown is
also worth confirming. Report both pairs even if the means miss the targets.

## Design and verification

The five dense MLPs are layers 0, 2, 4 and 10 plus the parallel MLP at
layer 8. The routed experts stay at 8 × 1024. The first 7,280 of 17,620
microbatches use a 2048-row prefix of both projections. This removes
11.27% of the dense MLP matrix work over the full schedule. Weight
quantization and optimizer state stay full size. The column caches are
repacked once per early update, which adds memory traffic.

The extra down-projection rows start at zero. The active prefix expands
at the existing stage change. The in-place kernels write only active
rows. The smoke check verifies zero inactive gradients after warmup and
nonzero gradients in the new down-projection rows at full width.
Look for `MLP_ACTIVE update=1 width=2048` and
`MLP_ACTIVE update=596 width=2816` in the candidate log.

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
The candidate revision `59c8d7c` and run order are inferred from the launch
branch and command. The excerpt omitted the arm hashes and memory reports.
All differences are candidate minus that seed's fresh control.

| Seed | Control loss / s | Candidate loss / s | Loss change | Time change |
| --- | --- | --- | --- | --- |
| 999 | 3.297040 / 715.665 | 3.304045 / 700.789 | +0.007005 | -14.876 s (-2.079%) |
| 1000 | 3.295890 / 710.376 | 3.305220 / 725.552 | +0.009330 | +15.176 s (+2.136%) |

Means follow the runner's display precision. Sample SD, standard error
and paired t use the printed arm values. Two pairs give one degree of
freedom, so treat these as screening results.

| Change | Mean | Sample SD | SE | Paired t |
| --- | --- | --- | --- | --- |
| Loss | +0.008167 | 0.001644 | 0.001162 | +7.03 |
| Seconds | +0.150 | 21.250 | 15.026 | +0.01 |
| Percent | +0.029 | 2.980 | 2.107 | +0.01 |

- The two time differences were almost equal in size with opposite signs. The second arm was faster in each pair under the launcher's alternating order. These data cannot distinguish a timing disturbance from a model effect.
- Both loss penalties exceeded 0.007. The planned 11.27% reduction in dense matrix work did not produce consistent savings over the complete run. I would give other experiments priority.
