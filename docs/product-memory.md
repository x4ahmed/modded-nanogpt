# Product-key memory on the #422 RTX control

RTX_PKM=1 adds a learned residual at layer 6 after the skip from layer 3 and
before the MoE. This layer has no attention. The normalized hidden state retrieves
content by context, so occurrences of the same token can select different rows.
The existing n-gram table, experts and router remain intact.

Two normalized 32-dimensional queries score two sets of 256 learned subkeys.
For additive scores the best four pairs are among the 16 combinations of each
side's four best keys, up to ties. Their softmax-weighted 256-dimensional values
are projected back to 768 channels. Training scores 512 subkeys and 16 combinations
per token. Validation tiles long sequences to bound peak allocations.

The 65,536 by 256 table and projections add 17,039,360 trainable parameters.
Reads are sparse. Accumulation and Adam use dense buffers on one GPU since even
the smallest two-step Adam window requests over a million rows including repeats.
The query and output projections use a quarter of the base Adam learning rate.
Subkeys and values use the full rate. The output starts
small and nonzero to train the address path immediately. Watch retrieval cost
and overlap with n-grams. A multi-GPU port should re-evaluate table communication.

## Evaluation

The switch defaults off. The candidate runs with 8 experts of width 1024 and
top-1 routing, the original schedule, validation and data. Each pair starts
with a fresh pr422-moe-baseline at f369135. Use one allocated RTX 5090.

```bash
bash tools/run_phase4_pair.sh
```

For all three separate pairs from a clean checkout after fetching origin, use

```bash
set -o pipefail
git show origin/experiment/canon-c:tools/run_arch_pairs.sh | bash
```

The smoke checks include a numerical reference and verify that the new parameters
receive gradients and change on the first Adam update. The batch checks the control
once and each candidate individually. Each timed arm must finish 1,049 updates.
Compare candidate minus paired control for validation loss and seconds. A seed-999
loss delta below -0.002 merits more seeds. Added time must be recovered in a later
matched-quality test before claiming any speed gain.
