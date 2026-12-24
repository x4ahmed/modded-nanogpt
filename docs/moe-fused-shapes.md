# Fused architecture comparison

**Status (2026-12-24)** Fused 8 x 1024 was faster in both pairs. Loss split by seed.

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
eight experts compiled offline for SM120.

## Combined batch

Run `git fetch origin` and start on experiment/moe-fused-shapes.
`bash tools/run_moe_followups.sh` runs both comparisons on one GPU in
sequence and saves a single timestamped log in logs/. It checks the
frozen reference and both remote-tracking branches first. If interrupted
after the first comparison, switch to experiment/moe-16x768-anvil and
use `bash tools/run_phase4_pair.sh` for the second alone.

## RTX 5090 results (2026-12-24)

The user supplied both pair lines and the batch summary. The launch commit
`170a1b9` is inferred from the branch. Both arms use that branch.
The protocol puts the control first for 999 and the candidate first for 1000.
Means and statistics use the printed arm values. Two pairs give one degree of
freedom, so treat these as screening results.

```bash
bash tools/run_moe_followups.sh
```

| Seed | Fused 8 x 1024 loss / s | Fused 16 x 768 loss / s | Loss change | Time change |
| --- | --- | --- | --- | --- |
| 999 | 3.296584 / 701.730 | 3.296851 / 702.577 | +0.000267 | +0.847 s (+0.121%) |
| 1000 | 3.296055 / 703.238 | 3.295360 / 709.990 | -0.000695 | +6.752 s (+0.960%) |
| Mean | 3.2963195 / 702.484 | 3.2961055 / 706.2835 | -0.000214 | +3.7995 s (+0.540%) |

| Paired change | Sample SD | SE | Paired t |
| --- | --- | --- | --- |
| Loss | 0.000680 | 0.000481 | -0.44 |
| Seconds | 4.175 | 2.953 | +1.29 |
| Percentage points | 0.594 | 0.420 | +1.29 |

- The runner printed +3.799 s. Fused 16 x 768 missed the speed target
  on both seeds and the loss difference was smaller than its SE.
- Weight-gradient computation favored 16 x 768 by 146.05 us per
  microbatch. This projects to a 2.57 s saving over 17,620 microbatches,
  offset by other costs in the full runs. The profile does not isolate those costs.
- The [earlier 2.151% saving](https://github.com/x4ahmed/modded-nanogpt/blob/experiment/moe-16x768-fast/docs/moe-16x768-fast.md)
  compared fused 16 x 768 with unfused #422. The equally fused comparison
  gives no evidence that changing shape alone saved time. Prefer fused
  8 x 1024 as the working reference. A same-shape pair would isolate fusion.
- Both tracebacks before the first PAIR_COMPLETE came from the W&B
  initialization call in tools/upload_wandb.py. The log parser had
  succeeded and the timed training and validation had already finished.
  The pasted excerpt stopped at `raise error`, before the exception message.
  Check the following lines before choosing a fix. To recover failed imports,
  use `tools/retry_pair_uploads.py` on the pair directory. It verifies
  saved metrics and skips arms already marked as uploaded.
