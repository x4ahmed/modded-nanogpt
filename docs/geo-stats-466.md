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
  the optimizer step: radius, applied change in log radius, applied rotation angle. `qk_q` and `qk_k`: the same per head
  for the Q rows and the K rows.
- `grads`: per matrix, the first four rank slices' gradient against the last four's: cosine and both norms.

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
wiring and the knob. CPU 59/59. Not yet run on a GPU.

## Commands (RTX 5090, after the geo-radius pool)

Setup once (login node):

```bash
cd ~/speed-run/modded-nanogpt && git fetch -q origin && git worktree add ../modded-nanogpt-geo-stats-466 analysis/geo-stats-466 && mkdir -p ../modded-nanogpt-geo-stats-466/logs
```

In a GPU shell: a quick check (warmup, 2 updates, one logged step), then the run (about 16 min) and the summary:

```bash
. ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt-geo-stats-466 && export DATA_PATH=$HOME/speed-run/modded-nanogpt
python tests/check_rtx5090.py --env RTX_GEO_STATS=1 2>&1 | grep -E "RTX5090_CHECK|GEO_STATS"
RTX_GEO_STATS=1 RTX_SEEDS=1400 RTX_LABEL=geostats bash run_rtx.sh 2>&1 | grep -E "^GEO_STATS run|^final_val_loss"
python tools/geo_stats_summary.py logs/rtx461-geostats-*/geo-stats-geostats_s1400.jsonl
```
