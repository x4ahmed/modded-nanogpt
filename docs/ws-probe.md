# ws-probe: window ceiling probe (Phase 3, gate for the chunk-summary stream)

**Status (2026-11-30): CLOSED by the pre-registered Stage P rule.** Every layer at 2,560 tokens of reach
(`ws-probe-cap`, seed 999) came out +1.623 mnat worse (+7.757% time, recorded only). A gain under 3 mnat or a
worse loss closes the chunk-summary idea, so Stages S and B do not run. Result: "Stage P result" below.

Branch `experiment/ws-probe` from `baseline` 5be1ba0, plus the pair runner (bd254c4) and the gate's allocator
fix (dc97aff), the same two commits experiment/hc-delta carries. One idea; knob off = the record's masks.

## Idea (researcher, user-approved 2026-11-30)
How much loss could longer attention reach recover? If a lot, a cheap chunk-summary stream that carries
far context is worth building; if little, the idea closes before any build. Loss only: the probe pays
the full attention cost of the longer windows, so its time is recorded, not judged.

The record's reach (tokens) on the port:
| layers | mask | training (stages 0..4) | final validation |
| --- | --- | --- | --- |
| 0, 2, 5 (paired heads) | paired short, window ws_short in doubled positions | 64, 192, 320, 320, 384 | 384 |
| 1, 8 | normal short | 128, 384, 640, 640, 768 | 768 |
| 3, 10 | normal long | 384, 896, 1408, 1408, 1664 | 2560 |
The loader cuts documents into 2560-token attention segments (VIRTUAL_SEQ_CAP) in stages 2-4; validation
documents are not cut.

## Implementation (track_1_short/portable/attention.py)
`probe_windows(probe, ws_short, ws_long)` gives the three masks' windows; `build_window_masks` uses it
(probe=None reads RTX_WS_PROBE). Nothing else changes.
| RTX_WS_PROBE | short (1, 8) | long (3, 10) | paired (0, 2, 5), doubled positions |
| --- | --- | --- | --- |
| off (default) | ws_short | ws_long | ws_short (the record, bit for bit) |
| long | ws_long | ws_long | 2 ws_long |
| cap | 2560 | 2560 | 5120 |
Every stage and the final validation. Untouched (and tested): the YaRN tables and attn_scale (they still
follow ws_short / ws_long), bm_size (FA3 path only; the port reads the masks), the window schedule, the
capture plan (not used on the port), the data and the document cut. Unknown values fail at import
(`portable/config.py`).

Proof line (startup, probe on only), reach in tokens per stage:
- `RTX_WS_PROBE=cap mask_reach short=2560 long=2560 paired=2560 stages=all val=2560 yarn=record`
- `RTX_WS_PROBE=long mask_reach short=384,896,1408,1408,1664 long=384,896,1408,1408,1664 paired=384,896,1408,1408,1664 stages=all val=2560 yarn=record`

GPU gate (tests/check_rtx5090.py) keeps RTX_WS_PROBE through its RTX_* wipe and fails without the proof line.

## Tests (tests/test_ws_probe.py, 16; suite 49/49)
off = the baseline's build_window_masks (git show 5be1ba0) bit for bit, every BlockMask tensor and the token
mask, 6 cu_seqlens layouts x 6 window pairs; long / cap token masks (block lists + mask_mod) equal the
reference "same document, causal, q - k <= reach", paired masks in token units (both halves of every key
token closer than reach, none beyond); cap reaches exactly 2560 in a 3072-token document; no mode crosses a
document or the 2560 cut, or sees a future token; the trainer's schedule run step by step gives the same
Yarn.apply calls, rotary tables, attn_scale and forward windows in every mode; unknown values rejected; the
knob reaches build_window_masks; the gate keeps the knob; the protected files equal the baseline's.
Mutation-checked: a non-doubled paired window, a paired window off by one, a changed off window and a mask
leaking across documents each fail the tests.

## Commands (Sarmata 5090, inside the allocation, in tmux)
Smoke (both, for the step-time ratio):
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/ws-probe && git pull --ff-only
TORCH_LOGS=recompiles RTX_WS_PROBE=cap python -u tests/check_rtx5090.py --seed 999 2>&1 | tee logs/smoke-ws-probe-cap.console.txt
TORCH_LOGS=recompiles python -u tests/check_rtx5090.py --seed 999 2>&1 | tee logs/smoke-ws-probe-off.console.txt
grep -E "RTX_WS_PROBE=|MEMORY verdict|step:[12]/2|Recompil|RTX5090_CHECK" logs/smoke-ws-probe-*.console.txt
```
Pass: the cap proof line above; `RTX5090_CHECK status=pass updates=2 final_val_loss=<finite>`; MEMORY
verdict headroom >= 1.5 GiB; no recompile line between `Resetting model` and `step:2/2 val_loss`;
step:2/2 train_time cap / off recorded (two stage-0 steps only, documents <= 896 tokens: a lower bound on
the full-run cost).

Stage P pair:
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/ws-probe && git pull --ff-only && (git show-ref --verify --quiet refs/heads/baseline || git branch baseline origin/baseline) && python -u tools/run_pair.py --seeds 999 --label ws-probe-cap --candidate-env RTX_WS_PROBE=cap 2>&1 | tee logs/pair-ws-probe-cap-seed-999.console.txt
```
Seed 1000: `--seeds 1000`, same label, console `...-seed-1000.console.txt`. Stage S: label `ws-probe-long`,
`--candidate-env RTX_WS_PROBE=long`, seeds 999 and 1000.

## Rules (user-approved 2026-11-30, before any run)
Loss is judged; time is recorded, not judged. mnat = paired loss delta x 1000 (negative = better).
- **Stage P** (`ws-probe-cap`, seed 999): a gain under 3 mnat (delta worse than -3) or a worse loss closes
  the chunk-summary idea; -3 or better runs seed 1000; a two-seed mean of -5 or better goes to Stage S;
  anything else closes the idea.
- **Stage S** (`ws-probe-long`, seeds 999 and 1000): keeps >= 60% of the cap gain -> build a lean chunk
  summary on layer 8; otherwise back to review.
- **Stage B** (the lean build, seed 999): Go if the loss improves by >= 2 mnat and time% <= 0.43 x |mnat|;
  Kill if it improves by < 1 mnat; in between, the user decides.

## Stage P result (2026-11-30, seed 999, 67e0598)
Sarmata 5090, label `ws-probe-cap`, `--candidate-env RTX_WS_PROBE=cap`, pair log
`logs/pairs/20261130T185026Z/seed-999.json`; W&B `baseline-for-ws-probe-cap-1gpu-seed-999`,
`ws-probe-cap-1gpu-seed-999`. Smoke passed (user).

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| cap (all layers 2560, paired 5120) | 3.295146 / 843.819 | 3.296769 / 909.274 | +0.001623 (+1.62 mnat) | +65.5 s (+7.757%) |

- **Rule:** worse loss, so the chunk-summary idea closes; Stages S and B do not run. Time is recorded, not judged.
- **Noise:** one seed; same-seed reruns vary ~1 mnat and cross-pair SD is ~0.6-1.9 mnat, so +1.6 is about
  1-2 SD from zero. "No gain" is the robust reading; "it hurts" is weak.
- **Against the estimate:** the researcher expected -1 to -3 mnat; the result sits above that range.
- **Likely reason:** layers 3 and 10 already reach 1,664 tokens in training and 2,560 at validation, only 2.2%
  of tokens sit beyond 2,560, the earlier eval sweep found that wider windows at validation hurt, and upstream
  tuned the windows (#71, #131). The record already takes what far context is worth at this scale; giving the
  short layers long reach costs locality or bias.
- Not checked: the pair logs' proof line and step-time profile were not pasted (the smoke had the proof line).
