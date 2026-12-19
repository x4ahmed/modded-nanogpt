# Canon-C on the #422 RTX control

**Status (2026-12-19).** Small loss decrease within typical single-seed variation. Training took longer.

Test whether local word order helps the feed-forward blocks choose and combine features.
At layers 6, 8 and 10 the normalized MLP input receives a four-position causal
depthwise residual. This changes the input seen by the router and experts at 6 and 8,
the parallel dense path at 8, and the dense MLP at 10. The last MLP input is also a
source for the original final MUDD mix. The attention projections stay unchanged.

RTX_CANON_C=1 enables 9,216 learned coefficients, initialized to zero for an exact
identity. Packed segments reset the filter. One Triton pass per direction plus a
reduction for tap gradients avoids expanding a sliding-window tensor. The main cost
is extra activation traffic. Loss at the same number of updates is the first test.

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
| canon-c | 3.297219 / 696.517 | 3.296316 / 723.524 | -0.000903 | +27.007 s (+3.877%) |

Source is the reported `PAIR_COMPLETE` line. The runner pins the control to
`f369135`. Candidate `b0f1643` is inferred from the launch branch because
the summary omits commit IDs. No per-step logs were supplied.

- The pre-MLP filter missed the 0.002 quality screen. This loss change is smaller than the roughly 0.001 variation seen on earlier single-seed runs.
- The QKV filter in Canon-B improved its own pair by 0.002675 with a smaller time penalty (+2.289%). The two trials also used different layer sets, so they cannot isolate placement alone.
