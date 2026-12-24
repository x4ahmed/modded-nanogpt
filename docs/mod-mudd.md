# Mixture of Depths with the last MUDD gate

**Status (2026-12-24)** The RTX 5090 probe missed the loss criterion.
Gate selection beat random skipping on both seeds. The mean loss penalty
against full layer 10 execution was +0.0386008, 19.3 times the limit.
The launcher skipped the sparse training pairs.

## Acceptance criteria

Use the single RTX 5090 port of #422 at f369135. Leave MoE, attention,
the layer 10 residual, the final MUDD mix, copy head, data, schedule,
validation tokens and loss intact. The default `RTX_MOD_MUDD=off`
uses the original path. Require a startup line naming the active mode.

1. `probe` trains the dense model. For each of seeds 999 and 1000 compare
   dense validation with two interventions on the exact same final weights
   and batches. Pack 75% of rows for the final MLP, once with the existing
   absolute post-MLP coefficient and once with a seeded random control.
   Recompute downstream loss on every token. The reported standard loss
   remains the dense result. These are quality diagnostics only.
2. `sparse` uses physical packing in FP8 training and bf16 validation.
   Run separately against fresh frozen controls with reversed order on
   seed 1000. Require proof of the route, count and full training length.

Check causal prefix invariance, the exact quarter budget, score separation,
gradient parity with a masked fp64 reference, tie behavior, zeroing of
skipped outputs, reset, and both launchers. Use a two-update gate before
full training. Screen for lower loss cost than random on both seeds and at
most +0.002 mean loss against dense before spending a full training batch.
An ablation on dense weights cannot predict adaptation during training.

## Routing

This tests the existing MUDD gate, separate from a future n-gram predictor.
The router sees the magnitude of the final MLP coefficient before the
MLP runs. It skips small values and preserves the signed coefficient
on every retained output. The cutoff is the first quartile from the
last microbatch of the preceding training update. Calibration stays
on the GPU. Validation holds the last training cutoff fixed. The first
update starts at the initial gate magnitude of 1, with deterministic
position-based tie breaking. Warmup scores and cutoff are reset.

Each consecutive group of 1,024 positions has 256 skip slots and 768
compute slots. Once either quota fills, the remaining tokens take the
other path. This depends on the current and earlier scores only. The
quota spans packed document boundaries within a block and restarts at
the next block. The `forced_fraction` is the share of **all** tokens
whose decision the budget reversed. Check this and the mean gate
magnitudes on skipped and kept tokens. A large forced fraction can
weaken the quality of the selection.

The 16,384 training positions become 12,288 final MLP rows before
quantization, and 65,536 validation positions become 49,152 rows.
All tokens retain the residual path, all attention and the original
final mix. The MLP output is zero at skipped positions. No gradient
flows through the hard decision. Gradients still flow through the
signed multiplier for kept tokens. Sorting, packing and restoring
rows cost time. Skipping 25% of this MLP removes about 3.67% of total
MLP matrix work in the idealized unpadded calculation, with unknown
end-to-end savings.

## Running on one allocated RTX 5090

From the experiment checkout in an activated nanogpt environment, run

```bash
set -o pipefail && mkdir -p logs && python -u tools/run_mod_probe.py --pair-if-pass 2>&1 | tee "logs/mod-mudd-$(date -u +%Y%m%dT%H%M%SZ).txt"
```

Omit `--pair-if-pass` to run only the diagnostic. This first stage
smoke-tests the probe, then trains two fresh dense models on the
experiment branch, recording their gate values. The unmodified final
validation and both masked validations share weights, inputs and targets.
The random control samples 768 positions without replacement in each
block, with a private generator. Recomputing the full downstream loss
includes effects on later copy predictions. All 10,485,760 positions
count toward each loss. Logs include a two-update smoke probe, so
compare the two full `MOD_RESULT` lines and `MOD_SUMMARY`. JSON results
are local under `logs/mod-probe/`. Probe runtimes do not measure speedup.

The optional second stage starts only if gated loss beats random on
both seeds, skipped tokens have smaller mean absolute gates on both,
and the mean gated loss increase over dense is at most 0.002. This
screen is a heuristic. To run the training pairs separately use
`bash tools/run_phase4_pair.sh`. This checks the control and candidate
and performs four new runs. Seed 999 starts with frozen #422 and
seed 1000 starts with sparse training. Compare `PAIR_COMPLETE` and
`PAIRED_SUMMARY` from these runs only. The pair runner saves JSON
in `logs/pairs/` and attempts W&B uploads. Look for savings in both
pairs at no more than +0.002 mean loss before further testing.

## Checks

CPU tests cover a serial policy reference, suffix invariance, exact
counts, ties, packed MLP gradients, validation bookkeeping and launch
decisions. An RTX 3050 component test checked compiled routing at both
token counts, fp64 gradient parity and a reduced-width compiled bf16
forward and backward. Both launcher outcomes were simulated.

## RTX 5090 probe results (reported 2026-12-24)

The reported `MOD_RESULT` and `MOD_SUMMARY` lines correspond to the launch
above. The expected experiment commit is `4c29bd7` from #422 port `f369135`.
The excerpt omitted the launch SHA and absolute losses. For each seed,
the control ran the complete final MLP on the same weights and validation
tokens. Both interventions skipped 256 of every 1,024 positions in this
MLP only. Positive deltas mean worse loss than the control.

| Seed | Gated change | Random change | Random minus gated | Forced decisions | Mean gate magnitude, skipped / kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| 999 | +0.0353160 | +0.0390988 | +0.0037828 | 6.68% | 1.499472 / 1.828147 |
| 1000 | +0.0418856 | +0.0432971 | +0.0014115 | 5.59% | 1.647996 / 1.983348 |

| Loss difference | Mean | Sample SD | SE | Paired t |
| --- | ---: | ---: | ---: | ---: |
| Gated minus dense | +0.0386008 | 0.0046454 | 0.0032848 | 11.75 |
| Random minus dense | +0.0411979 | 0.0029686 | 0.0020991 | 19.63 |
| Random minus gated | +0.0025972 | 0.0016768 | 0.0011857 | 2.19 |

The first two means follow the runner. Other statistics use the displayed
seed values, which are rounded. With two seeds these are descriptive.

- Routing removed only 6.3% of the mean loss penalty from random skipping.
  The mean absolute gate of skipped tokens was still 82–83% of that of
  kept tokens. Gate magnitude alone cannot establish the value of an MLP output.
- The budget overrode the cutoff on 5.59–6.68% of all positions. This
  statistic combines forced skips and forced keeps. The logs cannot
  assign the loss penalty to either the cutoff or the quota separately.
- The +0.002 mean limit was the sole failed condition. The probe tests
  removal after training and says nothing direct about adaptation during
  sparse training or the original n-gram confidence idea. No matched
  training speed or sparse memory measurement resulted.
- Prioritize a short profile of the 16 × 768 MoE gradient accumulation
  and optimizer against #422 before spending more GPU time on this gate.
