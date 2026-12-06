# Paired-layer window cap (reach 128 tokens) on PR #414: 8xH100 test kit

Not a record write-up yet: the node kit for the same-node test of this branch (`experiment/paired-window-h100`)
against PR #414 (`5df6c16`, 29.8578 s, val 3.27869 +/- 0.00144, n=16).

## The change
Layers 0, 2 and 5 use paired-head attention: two interleaved copies of the stream, so their FA3 window counts
doubled positions and they reach ws_short / 2 tokens back. A trained model puts 85-89% of these layers' attention
within 64 tokens. This branch caps their reach at 128 tokens: FA3 window min(ws_short, 256), every stage and the
final validation, forward and backward; their SSMax visible-key cap follows. Rotary tables, attention scale and the
other layers keep PR #414's windows.

| | Stage 1 | Stage 2 | Stage 3 | Taper | Extension | Validation |
| --- | --- | --- | --- | --- | --- | --- |
| PR #414 reach (tokens) | 64 | 192 | 320 | 320 | 384 | 384 |
| This branch | 64 | 128 | 128 | 128 | 128 | 128 |

The paired layers' backward becomes exact (the cap is at most #414's truncated backward window). `PAIRED_REACH`
(default 128 on this branch) sets the reach; `PAIRED_REACH=0` restores #414.

RTX 5090 port of #414 (8 pairs, seeds 1000-1003 twice): +0.40 +/- 0.18 mnat, -1.91% (-14.4 s of ~710 s).

## Files
- `node.sh smoke | pool <candidate> <baseline>`: stack check (torch 2.10.0+cu128, Triton 3.6.0 with Gluon,
  tiktoken, 8x H100, driver >= 580), data, offline FA3 cache, then `gpu_check.py` + one run, or the pool.
- `run_pool.sh`: interleaved legs (about 2 candidate per baseline), this branch vs #414 at `5df6c16` from
  `../modded-nanogpt-record-414`; logs land in `this_pr/` and `baseline/`. Planned: `pool 24 12`.
- `pool_statistics.py`: every log counts; checks the proof line
  (`PAIRED_REACH=128 paired_reach stages=64,128,128,128,128 val=128 ...`), rule 2 (one-sided p < 0.01 under 3.28)
  and rule 4 (Welch).
- `fa3_profile.py` (`node.sh profile`): FA3 seconds per attention layer and stage over the run, PR #414 vs
  window caps (paired, layers 1/8, long layers); an isolated kernel benchmark on one GPU.
- `gpu_check.py`: the pinned FA3 at the paired layers' shapes with window 256 against an fp32 reference (output,
  dq, dk, dv), and that the output differs from the uncapped window's, on every GPU.
