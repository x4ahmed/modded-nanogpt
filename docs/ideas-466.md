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

## Review of three follow-ups (2027-01-01)

1. **Asymmetric radius control** (radial gain moved from the up to the down projection, 2 up + down = 0.75): built as
   `experiment/geo-radius-466` 1ac200b, balanced and reverse arms, smoke running. See docs/geo-radius-466.md there.

2. **Expert-specific geometry** (each expert's update sized by how many tokens it saw). The premise holds in the code:
   top-1 routing with a Switch balancing loss of weight 0.01, dropless, and moe.py's own note that an expert which
   sees one or two tokens still gets a full-size update (its rank-1 gradient normalizes to sigma_max = 1/margin; the
   1.1 margin exists for that case). After the polar step an expert's update no longer depends on its token count, so
   Geo rotates rarely used experts as far as busy ones, on noisier gradients. Nothing published does this that I
   found: the closest are Muon's per-matrix update scaling (Moonlight, arXiv 2502.16982), a report that Muon keeps
   expert loads balanced (ICML 2026, "Depth scaling and Muon enable balanced expert usage in MoE training"), and in
   this record #423's hit-scaled sparse Adam for the n-gram tables, the same principle applied to sparse rows.
   Unknown: how uneven the loads are in this model. If every expert stays near 1/8 of its layer's tokens, scaling
   does almost nothing. Build cost if it pays: the second Geo kernel reads one angle scale per matrix instead of four
   per bank, computed on the GPU from the router's per-step counts (no sync). First step: measure the loads.

3. **Q/K angle control** (extend #466 to `qk_bank`). Q and K are normalized per head (qk_norm_rope_forward), so their
   weights are scale-free: scaling the rotation angle equals changing Q/K's learning rate, and the radius only sets
   how that effective rate drifts as the norm changes. Q/K learning-rate changes have a poor record here:
   experiment/qk-damp-461 (early damping of upper-layer Q/K) gave +0.56 / +0.04 mnat on 2 seeds, no gain, and was
   skipped on #464; Phase 1's Q/K whitening was noise. #466 already raises every ANVIL rate by 1.15 then 1.075. The
   only new part is radius control, which matters only if the Q/K norms drift a lot. First step: measure that drift.

**Cheapest next step for 2 and 3: one diagnostic run** of the #466 control that logs, every 25 steps, each MoE
layer's per-expert token shares (from the router counts) and the Frobenius norms of the `qk_bank`, `vo_bank`,
`mlp_bank` and `moe_bank` matrices. If the loads are even, drop 2; if the Q/K norms barely move, drop 3.

## Diagnostic result (2027-01-01, analysis/geo-stats-466, seed 1400; corrected after a re-check, f9e87d4)

- Expert-specific geometry: **drop.** Sampled loads stay within 8.5-16.9% of a layer's tokens after step 25, and each
  expert's mean share within 11.9-13.4% (even is 12.5%); rotation (within 2% across experts) and gradient agreement
  do not track load. Experts as a group are noisier than the dense MLPs (gradient-halves agreement 0.18 against
  0.46), but that would be a different idea (a group-level expert gain), not this one.
- Q/K angle control: **open** (the first reading said drop; that was wrong). Its drop rule was "the Q/K norms barely
  move": they grow about 6x from init, the most of any bank (V/O 3.9x, MLP and expert up projections 3.0-3.2x), 93%
  of it by step 800, and Q/K's angle per step falls 17x from step 100 to the end against 9-12x elsewhere. Heads,
  layers, Q and K rotate within a few percent of each other, so only a per-head version is out. Geo's radius damping
  on qk_bank at g = 0.25 (angle unchanged) would raise Q/K's angle per step about 2.6-3.9x from step 800 on: a large
  late Q/K learning-rate increase, against a poor record for Q/K learning-rate changes here. Needs a gain choice
  before building.
- **Asymmetric radius.** The updated summary on `analysis/geo-stats-466` at `eaa3438` separates dense layers
  and experts. At fixed #466 proposals, balanced gives 0.71× and reverse 1.42× the variance of consecutive
  differences in the radial contribution to log output scale for layer 10. The other three dense layers and the
  expert group are all within 5% of baseline. Layer 10 accounts for 69% of summed dense variance. Balanced stays
  at 0.75× when excluding its five largest absolute baseline swings. These 25-step samples cannot isolate gradient
  noise. The next useful evidence is matched validation loss with a fresh control and both splits.
- The #466 port on seed 1400: 3.297999 at 1,463 steps against the #464 port's 3.298781 +/- 0.000937 (5 seeds, 1,495
  steps); 830.9 s with the logging on.

## Interim radius results on the RTX 5090

Pool `georadius466-20270101T225520Z-1945325` on `experiment/geo-radius-466`. Each seed has a fresh
1,463-step #466 control shared by both variants. Positive changes mean higher loss or longer runtime.
These numbers come from the four supplied `PAIR_COMPLETE` lines.

| Seed | Run order | Balanced Δloss | Balanced Δtime | Reverse Δloss | Reverse Δtime |
|---|---|---:|---:|---:|---:|
| 1400 | Reverse, control, balanced | +0.000435 | +3.444% | +0.000463 | +2.023% |
| 1401 | Control, balanced, reverse | +0.000753 | +2.281% | +0.001139 | +0.991% |
| Mean | | +0.000594 | +2.863% | +0.000801 | +1.507% |

Both splits trail the control on both seeds. The two comparisons within a seed share a control.
Seed 1402 puts the control last, completing the order rotation. To tie after three seeds, balanced
needs a loss change of −0.001188 on 1402 and reverse needs −0.001602. Timing remains secondary.

## Radius pool result (2027-01-02, experiment/geo-radius-466 ba44ec9)

Stopped by the user after seeds 1400-1401. Balanced +0.44 / +0.75 mnat (mean +0.59), reverse +0.46 / +1.14 (mean
+0.80) against a fresh #466 control per seed. Both worse, and in the same direction, so the up/down split shows no
effect and #466's equal gains look at or near the best. Asymmetric radius: **closed, no gain.**

