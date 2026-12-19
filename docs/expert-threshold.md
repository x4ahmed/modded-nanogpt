# Expert Threshold Routing on the RTX 5090 port

Branch `experiment/expert-threshold` starts at `pr422-moe-baseline` (`f369135`).
The hypothesis is lower final validation loss by letting experts allocate work to different
tokens. Layer 8 already has a parallel 2816-wide dense MLP, so it remains useful for tokens
that miss every routed expert. Layers 1, 3, 5 and 6 keep top-1 softmax and Switch loss.

## What changes with RTX_ET=1

Adapted from [Expert Threshold Routing for Autoregressive Language Modeling](https://arxiv.org/abs/2603.11535)
and the [reference implementation](https://github.com/MasterGodzilla/Expert-Threshold-Routing/blob/534360cc08ae2d850c4d91646f5976381423a231/src/models/engines/engine.py).

- Keep all eight 1024-wide experts and the original router weights and optimizer. Use an independent
  sigmoid gate for each selected expert and sum the results. Remove the layer-8 Switch penalty.
  The parallel path, post multiplier, optimizer step count and data are unchanged.
- For a 16,384-token training microbatch the target is 2,048 tokens per expert. Steps 0 through
  199 use the highest 2,048 logits per expert. Each step averages that rank's logit across
  microbatches and updates a bias-corrected EMA for each expert. The 200-step warmup and
  decay 0.98 compress the original 4,000 steps and 0.999 decay for this 1,049-step run.
  Compilation warmup is reset along with the weights.
- From step 200, select scores strictly above the previous cutoff. When that count falls outside
  [1024, 3072], take the highest 1024 or 3072 scores respectively. Both initial ranking and
  this training safeguard compare tokens within a microbatch.
- Validation uses only the stored cutoffs. No quotas, ranking, minimum, maximum or state updates.
  Each token may use zero through eight experts. The dynamic BF16 computation runs off the
  training clock. The implementation is for one GPU.
- Training uses fixed 3072-row FP8 segments for each expert. The unused rows are zero-padded
  and still cost compute. Ranking, counters and summation add overhead. This is a loss experiment.
  Mean active experts per token alone does not measure runtime.

## Run after the previous pair finishes

On the clean, up-to-date candidate branch in one RTX 5090 allocation with the environment active,
run `bash tools/run_phase4_pair.sh`. This checks the pinned control and the candidate first,
then runs 999 control/candidate and 1000 candidate/control. All four training runs are fresh.
Validation length is 65536. Only the candidate receives RTX_ET=1.

Read both PAIR_COMPLETE lines and PAIRED_SUMMARY. Use final validation loss because the
training objective lost one Switch term. Check ET_USAGE for each phase, especially the zero
and multi-expert percentages, actual average assignments, per-expert load and the number
of routes dropped or added per token by training limits. ET_CUTOFF prints the final logits.
The pair JSON files under logs/pairs include usage lines. Look for replicated loss gains
and compare their cost against the matched times.
