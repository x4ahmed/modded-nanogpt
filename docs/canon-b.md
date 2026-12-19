# Canon-B on the #422 RTX control

**Status (2026-12-19).** Lower loss, slower. Only Canon-B cleared the quality screen in this batch.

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

## RTX 5090 evaluation (2026-12-19)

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

### Result (reported 2026-12-19, seed 999)

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| canon-b | 3.297791 / 712.887 | 3.295116 / 729.203 | -0.002675 | +16.316 s (+2.289%) |

Source is the reported `PAIR_COMPLETE` line. The runner pins the control to
`f369135`. Candidate `57d0501` is inferred from the launch branch because
the summary omits commit IDs. No per-step logs were supplied.

- The loss improvement exceeded the 0.002 screen by 0.000675. One seed cannot establish how reliably it repeats.
- The dual router improved its own pair by 0.002092 at a 19.567% time penalty. The 0.000583 difference between the two loss improvements is within typical single-seed variation.
- Recovering 16.316 s requires cutting 2.24% of Canon-B's runtime. At the observed mean cost per update, that is roughly 24 of 1,049 updates. Stage costs vary and the loss after shortening is unknown.
- Repeat unchanged on seeds 1000-1003 before testing a shorter schedule. Compare loss and time with a fresh control for each seed.
