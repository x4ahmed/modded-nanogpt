# Phase 4, experiment 1 • Routed expert width

Compare `experiment/expert-reduction` against its direct parent
[`pr422-moe-baseline` at f369135](pr422-moe.md) in one RTX 5090 allocation.
The only model setting changed is `RTX_MOE_HIDDEN=768`. Unset or 1024 runs the control.
The eight top-1 experts in each of layers 1, 3, 5, 6 and 8 stay at the selected width throughout
training and validation. Layer 8 keeps its 2816-wide parallel MLP. No changes to the loss,
optimizer rules, token stream, validation, compile settings or 1,049-update schedule.

The two expert projections go from 62,914,560 to 47,185,920 weights across the five layers.
The 25% reduction applies to the routed projections alone. The optimizer's existing shape-based
scaling follows the new matrix shape. At initialization, draw the same full up matrices and keep
each expert's first 768 rows. This preserves the router and later initialization draws. The down
projections start at zero. The temporary full draw is released before training.

## Seed 999

After fetching origin and switching to the experiment branch, in an allocated node's tmux session
with the training environment active, run from the repository root

```bash
set -o pipefail
mkdir -p logs
bash tools/run_expert_reduction.sh 2>&1 | tee logs/phase4-moe768.console.txt
```

The launcher checks the pinned baseline, runs its smoke test, then returns to the candidate.
The pair runner checks the 768 branch before timing either arm. Both checks must report
`RTX5090_CHECK status=pass updates=2`. Full training runs control first, candidate second.
The runner verifies the actual widths from the startup messages and writes them alongside the
loss and time differences in `logs/pairs/<UTC>/seed-999.json`. Look for `PAIR_COMPLETE`.
Review both deltas and GPU fallback messages before deciding on more seeds.

## Resume after the control smoke check

The original wrapper kept a candidate-only script open during the switch to the baseline.
A shared filesystem can keep that file visible until Bash exits. The checkout was clean
after exit on the first attempt, so the exact transient path is unknown. The launcher
now replaces Bash with the pair runner before switching. The runner reports dirty paths.

If the pinned baseline passed its two-update smoke check and neither full arm started,
resume from the clean candidate checkout in the same allocation. This still checks the
768 candidate and runs both full arms. If Git lists changes, inspect them before continuing.

```bash
set -o pipefail
python -u tools/run_pair.py --seeds 999 --label moe768 --candidate-env RTX_MOE_HIDDEN=768 2>&1 | tee logs/phase4-moe768-resume.console.txt
```
