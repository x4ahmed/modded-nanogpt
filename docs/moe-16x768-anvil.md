# ANVIL for the square 16 x 768 expert bank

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
The full-size 5090 check and training results are pending.

## Combined batch

Run `git fetch origin` and start on experiment/moe-fused-shapes.
`bash tools/run_moe_followups.sh` runs both comparisons on one GPU in
sequence and saves a single timestamped log in logs/. It checks the
frozen reference and both remote-tracking branches first. If interrupted
after the first comparison, switch to experiment/moe-16x768-anvil and
use `bash tools/run_phase4_pair.sh` for the second alone.
