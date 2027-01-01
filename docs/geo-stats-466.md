# Geometry diagnostics for #466 (`analysis/geo-stats-466`)

Branch `analysis/geo-stats-466` from `experiment/rtx-466` 82ef865 (the #466 port). Knob `RTX_GEO_STATS=1`
(`RTX_GEO_STATS_EVERY`, default 25). Diagnostic only: with the knob on, the run's time is not a clean measurement.
Built 2027-01-01 to decide the follow-ups in docs/ideas-466.md (on `experiment/vocab-prune`). The measurement list
follows the user's forwarded review, which corrected two points of the first one: experts' actual rotation angles can
differ even under one angular gain (a gradient from few tokens is low-rank and orthogonalizes to a smaller Frobenius
norm), so they are measured; and stable Q/K norms do not rule out uneven rotation across heads.

## What is logged

Every 25 steps of the timed run (all 8 virtual ranks), one line of `geo-stats-<label>.jsonl` in the output folder:

- `experts`: each MoE layer's per-expert token counts over the whole step, all microbatches (the router's counts, summed
  on the device in `model/moe.py`; off by default, the compiled graph is then unchanged).
- `banks`: for every matrix of `qk_bank`, `vo_bank`, `mlp_bank` and `moe_bank`, from the fp32 master before and after
  the optimizer step: radius, applied change in log radius, applied rotation angle (NaN for a zero matrix, such as
  the zero-initialized down projections at step 0). `qk_q` and `qk_k`: the same per Q head and per K head, in the
  model's own layout: slot j of `qk_bank` belongs to layer `ATTN_BANK_ORDER[j]` and holds all its Q heads, then all
  its K heads, paired into ANVIL groups (so one group is two Q heads or two K heads); narrow layers read only the first
  64 of each head's 128 rows, and only the rows a layer reads are measured. Each record also carries this layout.
- `grads`: per matrix, the first four rank slices' gradient against the last four's: cosine and both norms.
- A check: every MoE layer's counts must add up to the step's tokens, or the run stops.

A console line per logged step: `GEO_STATS step N; expert share min .. max ..; theta median ..; moe grad cos median ..`.

## Summary

`python tools/geo_stats_summary.py <file>` prints: (1) expert shares per layer (median min and max, how often an expert
is below 5%, lowest seen); (2) for steps >= 64, the rank correlation across a layer's experts between share and
rotation angle, and between share and gradient-halves cosine, with the least-used over most-used ratio; (3) Q and K
rotation spread across heads and their norm drift; (4) the up/down pairs' proposed log-radius changes (applied / 0.25),
their correlation, and the output-scale variance #466, balanced and reverse would give under that covariance; (5) norm
drift per bank.

How the numbers feed the ideas (judged on what they show, no fixed thresholds):
- Expert-specific geometry is worth building if some experts stay well under 1/8 of their layer's tokens and their
  rotation or gradient noise tracks their load.
- Q/K angle control is worth building only if rotation differs a lot across heads; if it is even, it is a Q/K
  learning-rate change, which had no gain here before (qk-damp-461).
- For the radius variants being pooled, section 4 says which split the measured covariance favours.

## Checks

CPU (`tests/test_geo_stats.py`): the fp32 master from its halves, rotation and radius against known rotations, the
halves cosine, the hooks on a logged and a skipped step (a fake optimizer), the summary on synthetic records, the
wiring and the knob. CPU 62/62. Quick check of d2cc7a3 passed on the 5090 (2027-01-01); the fixed version not yet run.

Fix 2027-01-01 (from a parallel session's review of d2cc7a3): the first version split each `qk_bank` group into
rows 0-127 and 128-255 as if they were one head's Q and K; they are two heads of the same kind. Logs from d2cc7a3
have no layout and the summary refuses them.

## Commands (RTX 5090)

Setup once (login node):

```bash
cd ~/speed-run/modded-nanogpt && git fetch -q origin && git worktree add ../modded-nanogpt-geo-stats-466 analysis/geo-stats-466 && mkdir -p ../modded-nanogpt-geo-stats-466/logs
```

In a GPU shell, `tools/run_geo_stats_466.sh` runs the quick check (warmup, 2 updates, one logged step), the seed-1400
run (about 16 min, 59 logged steps) and the summary, into `logs/rtx461-geostats-<UTC>-<pid>/`:

```bash
. ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt-geo-stats-466 && git pull --ff-only && export DATA_PATH=$HOME/speed-run/modded-nanogpt
bash tools/run_geo_stats_466.sh 2>&1 | tee logs/geostats.console.txt
```

## Result (2027-01-01, d6dec16, seed 1400, one run)

Run `logs/rtx461-geostats-20270101T220321Z-1940608` (copied locally under this worktree's `logs/`): 1,463 steps,
final loss 3.297999, 830.9 s with the logging on, peak 17.34 GiB, 59 records.

- **Expert loads are even.** After step 25 every expert holds 9.3-16.3% of its layer's tokens (10.1-14.3% from stage
  2; even is 12.5%). The only starved experts were at step 25 (layer 8 one expert at 0 tokens, layers 1 and 6 at
  2.0-2.4%). Rotation does not track load (rank correlation up -0.12, down -0.05; least-used / most-used 1.00), nor does
  the gradient-halves agreement (+0.10 / +0.12; difference -0.01 / -0.02)). Each expert's mean share over steps >= 64 is
  11.9-13.4% and its rotation within 2% of its layer's mean. As a group, expert gradients are noisier than dense ones
  (gradient-halves agreement median 0.18 against 0.46; 0.14-0.25 by layer, lower in later layers).
- **Q/K heads rotate alike, but their norms drift the most.** Within a layer the heads' rotation differs by a CV of
  4-5% (max/min 1.1); layers differ by at most 3%, Q and K by 2%. The Q/K norms grow about 6x from init (per-head
  median Q 5.99x, K 5.78x), the most of any bank (V/O 3.90x, dense up 3.00x, expert up 3.15x; from step 100, when every
  matrix is nonzero: Q/K 3.9x against 2.6-3.4x for every MLP and expert projection), 93% of it by step 800. Q/K's angle
  per step falls 17x from step 100 to 1450 against 9-12x in the other banks, matching the extra norm growth (the angle
  per step goes as the learning rate over the norm).
- **Up/down radius noise is too small to matter.** The applied log-radius changes stay positive and fall with the
  learning rate (about 2e-3 per step at step 200, 5e-5 to 1e-4 at step 1200): the norms never settle at a
  weight-decay equilibrium (the decay sits inside ANVIL's proposal, so the radial gain scales it too). Noise, as the
  change between consecutive records of the same matrix: experts' up and down are 0.95 correlated, so balanced and
  reverse change their output-scale noise by at most 1%; the 4 dense MLPs are 0.28 correlated (balanced 0.81x, reverse
  1.29x), but that noise is about 5.5e-4 of log output scale per step (0.05%), against a mean growth of 2.5e-3.
- **What the radius arms change instead.** Moving radial gain between the projections moves norm growth between them,
  in all 88 matrices: balanced would leave the up norms about 16-23% smaller and the down norms 32-88% larger at the
  end than #466; reverse the up norms 16-30% larger and the down norms 32-47% smaller (low ends if the norm's absolute
  growth scales with the gain, high ends if its log growth does). The angle per step goes as 1/norm, so this is an
  up/down step-size rebalance of roughly 15-90%, whose sign this run cannot predict.
- The summary tool's items 4 and 5 mislead: item 4's variances are across steps, so the training trend dominates them
  (hence its 0.98 correlation); item 5 divides by step 0, where the down projections are zero, so its MLP and expert
  numbers cover the up projections only. The numbers above come from the raw records.

Verdicts (corrected 2027-01-01 after a re-check; docs/ideas-466.md): expert-specific geometry, drop (loads stay near
1/8; nothing tracks load). Q/K angle control, open: its drop rule was "the Q/K norms barely move", and they drift the
most of any bank; only a per-head or per-layer version is ruled out. Geo's radius damping on qk_bank at #466's
g = 0.25 (angle unchanged) would raise Q/K's angle per step by about 2.6-3.9x from step 800 on, so it needs a gain
choice first. Asymmetric radius: its stated reason (less output-scale noise) does not hold anywhere; a pool would test
the up/down step-size rebalance above instead, with no prior on its sign.
