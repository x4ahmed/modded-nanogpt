# Fused architecture comparison

## Acceptance criteria

Both arms run from the same commit, independently based on pr422-moe-baseline
f369135 with the 16 x 768 code from d9d8237. The frozen control is untouched.
Use the same 1049 updates, data, validation and top-1 routing. Run fresh
pairs for 999 (control first) and 1000 (candidate first). Compare within
pairs only. Look for consistent savings with preserved validation quality.
Defaults are unchanged when the flags are unset. Run on one allocated 5090
with a clean checkout via `bash tools/run_phase4_pair.sh`.

Both arms use RTX_MOE_FUSED_ACCUM=1. Compare RTX_MOE_EXPERTS=8 and
RTX_MOE_HIDDEN=1024 with 16 and 768. Require RTX_MOE and
RTX_MOE_FUSED_ACCUM proof lines and exact reference agreement at both
shapes, including empty experts and 8/24 microbatch windows. Check flags
and the matched runner on CPU before dispatch.

## Interpretation

The previous comparison with frozen #422 changed both architecture and
gradient accumulation. Here both arms run on the same branch with the
same BF16 rounding and direct FP32 accumulation. The control activates one
of 8 experts of width 1024. The candidate activates one of 16 of width
768 at each of the same five sites. Both use the stock ANVIL optimizer.
The matched control is distinct from the original frozen #422 timing.

The 5090 profile compares both shapes against their own unfused gradient
references. MOE_PROFILE reports fused 16 minus fused 8 for weight-gradient
time only. Negative favors 16. The two smoke checks and four full runs
follow automatically. Read PAIR_COMPLETE and PAIRED_SUMMARY for the
end-to-end result. Both arms should print the same commit.

## Verification

The local suite checks both direct buffer shapes, reset, gradient release,
configuration, log validation and run order. Both FP8 input orders for
eight experts compiled offline for SM120. Full RTX 5090 execution is pending.

## Combined batch

Run `git fetch origin` and start on experiment/moe-fused-shapes.
`bash tools/run_moe_followups.sh` runs both comparisons on one GPU in
sequence and saves a single timestamped log in logs/. It checks the
frozen reference and both remote-tracking branches first. If interrupted
after the first comparison, switch to experiment/moe-16x768-anvil and
use `bash tools/run_phase4_pair.sh` for the second alone.
