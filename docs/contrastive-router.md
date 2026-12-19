# Contrastive routing on the RTX #422 control

Hypothesis. Removing the typical token's contribution from each expert score can improve
top-1 specialization and validation loss enough to justify the extra projection cost.
The control is pr422-moe-baseline f369135, the RTX #414 port with the #422 MoE kernels.

[CoRM paper, equations 1–6](https://arxiv.org/pdf/2609.01100) and
[authors' implementation](https://github.com/athena-ilsp/CoRM/blob/1684dc315dc4282be9d7c6c6cd43bb1507c49154/megatron/core/transformer/moe/router.py)
inform this adaptation. RTX_CORM defaults off. When enabled on the port, layers
1, 3, 5, 6 and 8 each learn one shared key, eight expert queries and a temperature.

* Apply parameter-free LayerNorm to the router input. Pack the key and query projections
  in one 768-to-576 BF16 multiplication. Each head has 64 channels.
* Score each expert with the normalized token key dotted against its normalized token
  query minus its normalized reference query. Divide by eight and multiply by the
  learned temperature clamped to [0.1, 10]. The live query weights receive both gradients.
* As in the authors' training script, projection standard deviation is 0.01 and base LR
  is 0.0005. The port retains its Adam schedule, 0.01 Switch loss, full softmax before
  selecting one expert, eight 1024-wide FP8 experts, data, validation and 1049 updates.
* The port uses the previous completed step's token-weighted reference for all its
  microbatches. Start at zero, seed with the first complete mean, then update with
  alpha 0.01. This avoids dependence on microbatch order or future tokens. Freeze
  during validation and restore all buffers after warmup. The authors update inside
  the training forward. An eight-rank port would need a global reference reduction.
* The FP8 expert path receives precomputed logits, keeps the gate and auxiliary
  gradients, and omits the original linear-router contribution to the input gradient.
  The router supplies its own input gradient through autograd. The extra computation
  and data movement can increase time. Report both metrics.

## Experiment

In a clean checkout of experiment/contrastive-router on one allocated RTX 5090,
run `bash tools/run_phase4_pair.sh` after fetching and fast-forwarding the branch.
It checks both arms, then runs control / CoRM on seed 999, followed by CoRM / control
on seed 1000. Each arm starts from scratch. Two smoke checks are outside the four timers.

The smoke gate checks forward scores and gradients, post-warmup reset, all key/query
and temperature updates, dispatch counts, and frozen validation state. CORM_USAGE
logs each layer's expert shares. Inspect any collapsed layer before interpreting loss.

Read PAIR_COMPLETE for each seed and PAIRED_SUMMARY for the averages and win counts.
Both deltas are candidate minus its own matched control. Each JSON and summary.json
are kept together under logs/pairs/. Look for both loss deltas below zero and a mean
below -0.002 before expanding. These two pairs are a screen. A wall-clock win at
matched quality needs a separate shorter-schedule experiment if this version costs time.
