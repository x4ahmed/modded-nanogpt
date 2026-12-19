# moe-16x1024-delay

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

Local tests cover the CPU path and selected GPU components. The full
FP8 training path, device headroom, loss and runtime require the 5090.
