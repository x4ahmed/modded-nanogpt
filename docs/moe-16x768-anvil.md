# ANVIL for the square 16 x 768 expert bank

**Status (2026-12-24)** The t128 kernel was faster in both pairs. Its isolated timing explains only part of the end-to-end difference.

## Acceptance criteria

Both arms run from the same commit, independently based on pr422-moe-baseline
f369135 with the 16 x 768 code from d9d8237. The frozen control is untouched.
Use the same 1049 updates, data, validation and top-1 routing. Run fresh
pairs for 999 (control first) and 1000 (candidate first). Compare within
pairs only. Look for consistent savings with preserved validation quality.
Defaults are unchanged when the flags are unset. Run on one allocated 5090
with a clean checkout via `bash tools/run_phase4_pair.sh`.

Hold RTX_MOE_EXPERTS=16, RTX_MOE_HIDDEN=768 and RTX_MOE_FUSED_ACCUM=1
fixed. RTX_MOE_ANVIL defaults to off. Require a matching RTX_MOE_ANVIL
proof line for the selected kernel. Change only how the square expert
bank computes its symmetric products. Preserve every whitening map, both
momentum rails, rounding and update frequency. Test tile coverage and
flags on CPU. Compare all mutated optimizer tensors exactly on GPU before
training. Choose one validated configuration before both pairs.

## Implementation

Only the expert bank uses the new kernel. The stock optimizer already skips
some symmetric work. The new launch covers the lower triangle directly
using square tiles that divide 768, without masked edge loads. Each
off-diagonal tile also writes its transpose. One tile per row strip copies
the input from registers for the next batched matrix multiply, eliminating
the separate copy blocks. The matrix arithmetic, normalization, four
polynomial maps, momentum and decay stay in the same order.

The 5090 launcher compares three tiles (t64, t128, t64k128) with stock
ANVIL on all 160 matrices. Each must match the weights, low bits, lane
energy and velocities byte for byte after two successive synthetic updates
to qualify. If none qualify the launcher stops. CUDA events time complete
warmed updates, alternating order for 20 samples. The fastest eligible
tile goes through a separate 30-sample comparison against stock. Positive
ANVIL_PROFILE saved_us_per_update favors the candidate. A slower timing is
reported too. The same selected tile is used for both training seeds.

The control has no RTX_MOE_ANVIL override. The candidate log must confirm
the tile. The same commit appears in each arm. Negative paired time change
favors the candidate. Treat any unexpected loss difference as a reason to
check numerical agreement and nondeterminism.

## Verification

All three variants matched two complete optimizer updates for four matrices
on an RTX 3050. All nine kernel specializations compiled offline for SM120.

## Combined batch

Run `git fetch origin` and start on experiment/moe-fused-shapes.
`bash tools/run_moe_followups.sh` runs both comparisons on one GPU in
sequence and saves a single timestamped log in logs/. It checks the
frozen reference and both remote-tracking branches first. If interrupted
after the first comparison, switch to experiment/moe-16x768-anvil and
use `bash tools/run_phase4_pair.sh` for the second alone.

## RTX 5090 results (2026-12-24)

The user supplied both pair lines and the batch summary. The launch commit
`9e51dbe` is inferred from the branch. Both arms use that branch.
The protocol puts the control first for 999 and the candidate first for 1000.
Means and statistics use the printed arm values. Two pairs give one degree of
freedom, so treat these as screening results.

```bash
bash tools/run_moe_followups.sh
```

| Seed | Stock ANVIL loss / s | t128 loss / s | Loss change | Time change |
| --- | --- | --- | --- | --- |
| 999 | 3.296588 / 719.543 | 3.297574 / 707.210 | +0.000986 | -12.333 s (-1.714%) |
| 1000 | 3.294823 / 716.469 | 3.294029 / 708.433 | -0.000794 | -8.036 s (-1.122%) |
| Mean | 3.2957055 / 718.006 | 3.2958015 / 707.8215 | +0.000096 | -10.1845 s (-1.418%) |

| Paired change | Sample SD | SE | Paired t |
| --- | --- | --- | --- |
| Loss | 0.001259 | 0.000890 | +0.11 |
| Seconds | 3.038 | 2.149 | -4.74 |
| Percentage points | 0.419 | 0.296 | -4.79 |

- Both arms used fused 16 x 768. The runner printed -10.185 s. The mean
  time saving fell short of 2%. Loss moved in opposite directions.
- All three tiles matched the stock optimizer state byte for byte in two
  synthetic updates across 160 matrices. Selection medians in us were
  14038.40 stock, 13688.51 t64, 13161.81 t128 and 13695.57 t64k128.
- A separate confirmation measured 14057.18 vs 13181.38 us per update
  (6.23% faster). The reported 875.81 us saving projects to 0.919 s
  over 1,049 updates. Roughly 9.27 s of the full-run gap remains unexplained.
- Stock fused 16 x 768 averaged 706.2835 s in the [shape batch](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-fused-shapes/docs/moe-fused-shapes.md)
  and 718.006 s here. This 11.72 s spread is a timing warning. The
  separate batches cannot rank t128 against fused 8 x 1024. Inspect the
  timed step windows and compare those two configurations directly before
  adopting a new baseline. The square kernel cannot run on 1024 x 768 weights.
