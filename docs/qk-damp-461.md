# Idea 1 on the #461 port: upper-layer Q/K early learning-rate damping

**Status (2026-12-31):** built on `experiment/qk-damp-461` from `rtx-461` 7170b28; 12 CPU tests; not yet run.

Source: arXiv 2605.10504 (270M AdamW model: lower the upper layers' Q/K learning rate early, then release).
Code: `track_1_short/portable/qk_damp.py`, knob `RTX_QK_DAMP=1` (default off = the record's optimizer).

Own defaults (the paper leaves them open for this model; user did not change them):
- layers 8 and 10 (the two upper attention layers; qk_bank matrices 16-19 and 24-27, Q and K);
- learning-rate multiplier 0.25 (weight decay follows it: ANVIL multiplies decay by the per-matrix rate);
- damped for the first 4% of the 1495 steps (steps 0-59), linear release over 1% (steps 60-74), 1.0 from step 75;
  the paper releases on a diagnostic instead.

## Run (5 seeds, paired with the local baseline)
```bash
RTX_QK_DAMP=1 RTX_LABEL=qkdamp RTX_SEEDS="1400 1401 1402 1403 1404" bash run_rtx.sh
```
Proof line at start: `QK_DAMP run layers=8,10 matrices=[16, 17, 18, 19, 24, 25, 26, 27] factor=0.25 ...`.

Baseline (rtx-461 7170b28, same seeds): 3.298960 +/- 0.001049, 838.5 s.

## Pre-registration
- Go (consider 8xH100): mean paired loss change <= -0.0032 (3.2 mnat ~ 0.3 s on #461 at ~93 ms/mnat), time unchanged.
- Kill: mean paired change > -0.002, or fewer than 4 of 5 seeds lower.
- In between: try layers 5, 8, 10 or a later release before deciding.

## On #464 (2026-12-31, branch experiment/qk-damp-464)
User: rerun idea 1 on the #464 port with every variant, one seed (1400) each, in one batch with idea 2
(docs/tst-464.md on experiment/tst-464). Same code (cherry-pick of fccfef6), compared with pr464_s1400.

| Label | Layers | Factor | Release / ramp | Note |
| --- | --- | --- | --- | --- |
| qk-base | 8,10 | 0.25 | 0.04 / 0.01 | the setting stopped on #461 |
| qk-l5 | 5,8,10 | 0.25 | 0.04 / 0.01 | adds layer 5 |
| qk-f0.5 | 8,10 | 0.5 | 0.04 / 0.01 | milder |
| qk-f0.1 | 8,10 | 0.1 | 0.04 / 0.01 | stronger |
| qk-late | 8,10 | 0.25 | 0.08 / 0.02 | later release (step ~120) |
| qk-all | 0,1,2,3,5,8,10 | 0.25 | 0.04 / 0.01 | all attention layers (own addition: shows whether "upper only" matters) |

Not run: the paper's diagnostic-based release (needs new code). Go/kill as above (go <= -3.2 mnat).
