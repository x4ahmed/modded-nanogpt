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

Run `python tools/geo_stats_summary.py <file>` to see per-layer expert shares, rotation, gradient agreement,
within-layer Q/K head spread and changes in matrix norms. For the least-used and most-used experts the tool compares
angles by ratio and gradient cosines by difference. The norm comparison excludes weights initialized at zero.

Section 4 compares consecutive samples of each matrix's proposed log-radius change (applied change divided by 0.25)
after the first 64 steps. It reports the variance of the change in the radial contribution to log output scale,
holding the observed proposals fixed. Sampling every 25 updates leaves some training drift in this measure.
The experiment itself would change the optimization trajectory. Only matched runs can measure the effect on loss.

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

- **Expert loads are even.** After step 25 the sampled shares span 8.5-16.9% of its layer's tokens (10.1-14.3% from stage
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
- **The radius effect is concentrated in dense layer 10.** The original pooled summary mixed the training trend
  with short-term changes. Its correlation of 0.98 cannot establish the size of gradient noise. Recomputing on
  55 differences between consecutive samples from steps 75 through 1450 yields the following variance ratios.
  The original GPU log and summary remain unchanged.

| Projection pairs | Balanced vs #466 | Reverse vs #466 |
|---|---:|---:|
| Dense layer 0 | 1.04× | 1.03× |
| Dense layer 2 | 1.03× | 1.01× |
| Dense layer 4 | 1.03× | 1.00× |
| Dense layer 10 | 0.71× | 1.42× |
| All 40 experts | 0.99× | 1.01× |

Layer 10 contributes 69% of the sum of the four dense layers' baseline variances. Its balanced ratio stays below
one within each of the first three batch stages (0.65×, 0.71×, 0.64×). Removing the five largest absolute
baseline differences for that layer gives 0.75×. These checks all use the same seed.

**Verdict.** No additional diagnostic run is needed before testing the radius gains. Expert load scaling has little
support. Uniform rotation weakens the case for separate head gains. The large Q/K norm growth leaves a shared
Q/K schedule worth investigating, although the run cannot establish that the growth hurts loss. The radius pool
tests how shifting the relative update sizes of up and down projections affects loss. Start with one seed and a
fresh control. If a global split is inconclusive, layer 10 is the most specific follow-up suggested by these data.
