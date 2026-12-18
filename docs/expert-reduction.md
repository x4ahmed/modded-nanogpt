# Phase 4, experiment 1 • Routed expert width

**Status (2026-12-18)** — The 768-wide model saved 8.735 seconds on seed 999 but increased validation
loss by 0.005493. It missed the speed experiment's loss allowance of 0.002. Further seeds are not recommended.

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

## Reduce all five expert layers to 768 (2026-12-18)

Can we remove a quarter of the routed weights and keep validation loss within 0.002 of the control?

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

### Result (2026-12-18, seed 999, control f369135, candidate 27b24ed)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| moe768 | 3.298054 / 725.523 | 3.303547 / 716.788 | +0.005493 | −8.735 s (−1.204%) |

- One matched RTX 5090 pair. The loss increase exceeded the allowance by 0.003493.
  The observed cost was 4.56 millinats per 1% of training time saved. One pair cannot establish a typical speedup.
- The user supplied both arm commits and the completed pair summary. The runner checks both width
  messages and final validation at 1,049 updates. Step timings were unavailable.
- The [shared path](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-shared/docs/moe-shared.md)
  had a smaller loss penalty (+0.001411) but cost 53.407 seconds against its own control.
  [Twelve experts](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-12x768/docs/moe-12x768.md)
  saved 9.137 seconds at +0.002137 loss in a separate pair.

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
