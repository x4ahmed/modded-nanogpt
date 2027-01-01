# Idea A: freeze the first layers late in training, on the #464 port

**Status (2027-01-01)** All three RTX 5090 smoke checks passed. Two of 24 seed-1400 variants
have reported results. Both stopped layers 0 and 1 for the last 10% and missed the loss
cutoff. Keeping the embeddings trainable gave the lower loss of the two.

## Idea
From step round(1495 x (1 - FRAC)) on, layers 0..K are frozen: the residual after layer K (and layer 3's cache when
K = 3) is detached, so the backward stops above layer K. That backward is the time saved (est. 0.3-0.6 s on 8xH100
for K = 2-3 over the last 10-20%). FreezeOut / AutoFreeze (arXiv 2102.01386) are the closest prior work (mostly
fine-tuning); the rest is our own adaptation.

## Knobs (default off = #464 port exactly)
| Knob | Values | Meaning |
| --- | --- | --- |
| RTX_FREEZE | 1 | on |
| RTX_FREEZE_LAYERS | 1 / 2 / 3 | last frozen layer K |
| RTX_FREEZE_FRAC | 0.1 / 0.2 | frozen share of the run (from step 1346 / 1196) |
| RTX_FREEZE_WEIGHTS | stop / coast | stop: lr 0 for their bank matrices; coast: momentum keeps moving them |
| RTX_FREEZE_EMBED | train / freeze | embeddings, n-gram table, value embeddings keep training or freeze too |

User (2026-12-31): the full grid, 3 x 2 x 2 x 2 = 24 runs, seed 1400, against pr464_s1400.
Proof line: `FREEZE run layers=0-2 from_step=1346/1495 (last 0.1) weights=stop embed=train matrices=qk_bank:12,vo_bank:6,mlp_bank:4,moe_bank:16`.

## Own choices (labelled)
- The frozen MoE layers' load-balancing loss is detached; their in-place gradient buffers are zeroed each microbatch.
- Small per-layer parameters in shared tensors (scalars, gates, router rows) are not frozen; the frozen layers just
  give them no gradient.
- Embeddings frozen: no n-gram rows read (empty table events), value-embed update events skipped.
- The bank's polar step still runs over the frozen matrices (no optimizer time saved; that would be a later change).

## Pre-registration
Go to 5 seeds: loss change <= +0.001 with a time saving (a speed idea), or any loss change that the saved time pays
at ~93 ms per mnat on 8xH100. Kill: loss change > +0.003.

## Seed 1400 screen (2027-01-01)

Can the time saved by skipping the early layers' backward pass offset the loss increase?
Run the freeze grid from the experiment/tst-464 worktree with launcher `fe3bb9b`.

```bash
IDEAS=frz bash tools/run_ideas_464.sh
python3 tools/ideas_464_results.py --seed 1400
```

### Result (2027-01-01, seed 1400)

The comparison uses the earlier #464 port run `pr464_s1400`. The freeze branch was at
`9ff1e22` after the smoke fix. The pasted summary does not identify the training commit.

| Variant | Baseline loss / s | Candidate loss / s | Loss change | Time change |
| --- | --- | --- | --- | --- |
| `frz-l1-f0.1-stop-train` | 3.298317 / 843.2 | 3.301657 / 838.6 | +0.003340 | -4.6 s (-0.55%) |
| `frz-l1-f0.1-stop-freeze` | 3.298317 / 843.2 | 3.310339 / 848.4 | +0.012022 | +5.2 s (+0.61%) |

- At step 1346, layers 0 and 1 stopped receiving gradients and their bank learning rates went to zero.
- Freezing the token and value embeddings and the n-gram table together raised loss by a further 0.008682. This single comparison cannot separate their individual contributions.
- Both loss changes exceed +0.003. Both time differences are within the observed timing drift. Percentages come from the runner, which uses unrounded times.
