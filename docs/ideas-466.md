# Optimizer ideas that stack on #466 (screen, 2027-01-01)

## What #466 does

Upstream PR #466 (jonahsamost, open since 2027-01-01, on #464 `1d340fe1`): 24.7482 s on 8xH100, −487 ms against
#464 rerun on the same node (16 ABBA pairs, all faster). Code: `track_1_short/optim/geo.py` (two Triton kernels),
`optim/anvil.py`, `perf/bank_scalars.py`, `training.py`, and `run.sh` (1,455 → 1,423 scheduled steps). Fetched here
as `refs/upstream-pr/466` (and #464 as `refs/upstream-pr/464`).

- After ANVIL forms its full proposal P = W + D (momentum, polar orthogonalization, lane equalizer, LR, cautious
  decay), each dense-MLP projection and each MoE expert projection is treated as one vector. The direction of D's
  part perpendicular to W is kept; the log change in radius is scaled by g = 0.25 and the proposed rotation angle by
  a = 0.70 (0.625 from step 892, i.e. 61% of the run). Down projections use the plain proposal for steps 0-63.
- The ANVIL learning rate on all four banks is x1.15, then x1.075 from step 892. Attention gets only this LR change.
- No persistent state; about 46 ms more per run. 32 fewer steps (1,495 → 1,463) at the same loss: the transform gave
  −3.25 mnat at matched LR (15/16 seeds), the LR change −0.6 mnat. That is about 0.12 mnat per step, or about
  140 ms of 8xH100 time per mnat.

What it leaves open: the attention banks (its README reports no attention ablation); one switch of a at 61%; the
kernel's four gain slots (reader and writer, radial and angular) are set equal after step 64; every matrix rotates
by a fixed fraction of its own proposed angle.

## Candidates

All cost no or almost no time, so they are judged on loss at matched steps.

| # | Idea | Change | Time cost | Code | Notes |
| --- | --- | --- | --- | --- | --- |
| 1 | Geo on `qk_bank` | the same transform on each head's stacked Q/K matrix | ~6 ms per run (48 matrices of 256 x 512, about 1/8 of the feed-forward banks' 50M weights) | small: the kernels take any matrix count; allocate the scratch for `qk_bank` | QK-norm makes Q and K scale-free, so only the angle changes the model; radius control there only stops norm growth from shrinking later steps |
| 2 | Geo on `vo_bank`, after the V/O spectrum filter | apply the transform to the filtered proposal | ~4 ms (16 matrices of 512 x 512) | medium: #466 asserts the transform never runs on a filtered bank; order the filter first | V and O are not scale-free |
| 3 | Gain schedule | a falls with the LR schedule instead of one switch; separate writer gains (the kernel already has the slots) | 0 | tiny (host-side scalars) | a grid means several runs |
| 4 | Equal rotation across matrices | each matrix rotates by a x the bank's mean angle instead of a x its own | ~0 | medium (a bank-wide reduction in the second kernel) | the rotational-equilibrium idea (Kosson et al., arXiv 2305.17212) |

Considered and dropped: Track 3's optimizer records (#458, #465: SOAP and K-FAC preconditioning, symmetry teleports,
EMA or SWA readouts) cost far more compute than Track 1 can spend, or change the readout; #454's 4-step minimax cascade
is older than the three-map polar cascade the record already uses.

## Prerequisite: #466 on the 5090

A branch from `experiment/multirate-461` c374595 (the #464 port) with #466's diff. `geo.py` is plain Triton. One
change: `geo.finish` asserts the 8-GPU shard shapes ((10, 1024, 512) for MoE, (1, 2048, 512) dense); in one process
the counts are 80 and 8, and its writer index already works for them. Then a local baseline: seeds 1400-1404 at
1,463 steps, about 75 min.

## Judging (user, 2027-01-01: no fixed thresholds)

Same-seed pairs against a fresh control in the same session, at matched steps. Pair SD here is about 0.3-0.5 mnat,
so about 3 pairs show a 1 mnat change and 5-8 pairs a 0.5 mnat change. At #466's rate, 1 mnat is about 8 steps or
140 ms on 8xH100.

## Pick

Idea 1 first: cheapest, not tried by #466, a clean mechanism. Then idea 3. Each builds alone on the #466 port.
