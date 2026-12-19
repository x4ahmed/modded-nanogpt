# mlp-growth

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

Local tests cover the CPU path and selected GPU components. The full
FP8 training path, device headroom, loss and runtime require the 5090.
