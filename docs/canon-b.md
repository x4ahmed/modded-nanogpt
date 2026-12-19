# Canon-B on the #422 RTX control

Both late attention blocks read the same normalized layer-7 cache. Give each block
its own way to incorporate recent words into the query, key and value projections.
RTX_CANON_B=1 applies a four-position depthwise residual to all packed QKV channels
at layers 8 and 10, before QK normalization, rotary, SSMax and value injection.
These layers have 1,152 and 2,304 packed channels respectively. All 13,824 learned
coefficients start at zero. The filter resets at every packed segment boundary.
Earlier paired heads and XSA keep their original projections.

Training keeps the cached FP8 GEMM. Its custom backward produces a BF16 gradient
before the transpose of the filter. The filter backward writes both FP8 layouts
and partial tap gradients. Validation applies the same filter to BF16 projections.
Saving raw projections and the extra memory traffic can cost time. The hypothesis
is improved prediction from local context in late attention.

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
