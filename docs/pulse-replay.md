# Same-state pulse replay on the single-GPU #422 port

## Plan and acceptance criteria

Branch directly from pr422-moe-baseline f369135. RTX_PULSE_REPLAY defaults
to off. This is a local training diagnostic. Leave ordinary training,
validation, data, schedule, stage boundaries and optimizer rules unchanged.
Use fresh seeds 1003 and 1004. On each unchanged trajectory, look for the
first four-sample reversal per pilot window (361–410, 518–567, 609–658).
Mean consecutive gradient cosine must be below −0.80 and mean share of
dense MLP squared gradient norm above 55%. Reserve the last update for
the second pulse step. Record misses. Also test fixed update 386, merging
identical starts. All updates here are one-based.

Pause after the triggering backward, before any optimizer work. Snapshot
the weights, FP8 buffers, optimizer and table state, pending gradients,
sampled-softmax cursor and RNG to host memory. Cache future batches once.
Run two unmodified controls and three two-update pulses (0.90×, 0.75×,
1.10×) on layer 10 dense input matrix 6, including gated decay. Reverse
the treatment order for seed 1004. Restore the checkpoint for each replay
and for the continuation. Check restored bytes, trigger gradient, actual
matrix rates, recovery and sampled cursor. Never cross a stage boundary.

Measure the next 16 per-token training losses, excluding the trigger batch.
Primary diagnostic is next-eight mean versus the two-control mean at
reversal events. Also inspect 4 and 16 batches, gradient cosine, the gap
between duplicate controls and fixed timing separately. A difference
within control variation is inconclusive. Require consistent direction
across seeds before considering full pairs. No timing or validation claims.
Test state restoration, branch isolation, order, thresholds, missing and
overlapping windows, and bundling. Require RTX_PULSE_REPLAY startup,
an early real replay smoke check, and completion records for both seeds.

## Run on one allocated RTX 5090

```bash
source ~/venvs/nanogpt/bin/activate &&
cd ~/speed-run/modded-nanogpt &&
git fetch origin &&
git switch experiment/pulse-replay &&
git pull --ff-only &&
mkdir -p logs &&
set -o pipefail &&
python -u tools/run_pulse_replay.py 2>&1 | tee "logs/pulse-replay-$(date -u +%Y%m%dT%H%M%SZ).txt"
```

The launcher checks the pinned ancestor and runs tests/check_rtx5090.py
with replay off, then two partial training trajectories with replay on.
Each does a small five-arm replay at update 4 to test the actual training
path. It is excluded from summaries. The trajectory continues with
original settings to the last trigger or update 657. A missed window
is logged as 0. No earlier ZIP or checkpoint file is needed.

Each checkpoint lives in CPU RAM until its branches finish. Allow roughly
15 GiB of extra host memory for a snapshot of the single-GPU port. The
REPLAY_CHECKPOINT line reports the actual tensor payload. The trainer
reuses the next 16 batches, including their CPU target arrays, in all
arms and the continuing run. The first control uses the live state.
The second control checks restored tensor bytes against the saved copy.
The trainer checks the first gradient in every arm, reads the high and
low bits of the updated weights and checks the first update norm against
the requested multiplier. Later gradients can diverge. The local reports
record actual rates, update norms, sampler offsets, gradient signals and
losses. The ZIP intentionally contains no model weights or tokens.

REPLAY_RESULT shows next-eight loss change for each event. Negative
favors the pulse. control_gap is the absolute gap between the two
unchanged controls over the same horizon. REPLAY_SUMMARY averages within
each seed, then across seeds. If a reversal coincides with update 386,
the same event contributes to both categories. Interpret comparisons
with fixed timing descriptively. A coincident event adds no independent
evidence. A seed with no reversal leaves that summary inconclusive.
REPLAY_BUNDLE gives the ZIP path. No W&B upload.

## Verification

The 64 local tests passed, including a small synthetic CPU and CUDA
optimizer, real bank scalar staging for 16×2816×768 synthetic CUDA
gradients, schedule and data checks, and a simulated two-seed launcher.
The full compiled #422 optimizer and memory footprint require the 5090.

The first RTX attempt (20261225T181357Z, seed 1003) finished warmup
but stopped before update 1. Replay omitted num_buckets when building
the prefix table. Both paths now use the same single-bucket initializer.
The regression reproduced the original TypeError and checks the model
and sampler tables on a small vocabulary. Rerun the whole launcher.
