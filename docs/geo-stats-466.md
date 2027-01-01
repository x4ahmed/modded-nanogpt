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
  the gradient-halves agreement (+0.10 / +0.12; difference -0.01 / -0.02).
- **Q/K heads rotate alike.** Within a layer the heads' rotation differs by a CV of 4-5% (max/min 1.1). The Q/K norms
  grow about 6x (4 to 24), almost all before step 800, then stay flat. Rotation per step falls from 5.8e-2 rad at
  step 0 to 2.1e-3 at step 1450, as in the other banks.
- **Up/down radius.** The proposed log-radius changes mostly move together (raw correlation 0.94 dense, 1.00 experts).
  After removing each step's common trend: experts still 0.75 correlated, so balanced and reverse change their
  output-scale variance by at most 3%; the 4 dense MLPs 0.23 correlated with more noise in the up projection (sd 7.6e-4
  vs 4.6e-4), where balanced would cut that variance to 0.75x and reverse raise it to 1.36x.
- Bank norms grow 3-6x over the run (Q/K per head 5.8-6.0x, V/O 3.9x, dense 3.0x, experts 3.2x).

Verdicts (docs/ideas-466.md): expert-specific geometry, drop (balanced loads, no load dependence); Q/K angle control,
drop (no per-head spread; the norm growth is early, so radius control would act like a large early Q/K LR increase);
asymmetric radius, at most a small effect in the 4 dense MLPs, none in the experts.
