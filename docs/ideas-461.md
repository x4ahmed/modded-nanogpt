# Ideas on top of PR #461 (screen, 2026-12-30)

**Status:** screen only, nothing built. User rules for this screen: no more H100 time until an idea has a clear
go from the 5090; a PR needs at least 0.3 s; skip anything our earlier experiments already answered.

## Where #461's 24.87 s goes (its 16 candidate logs, ms per step)
| Stage | Steps | Tokens/rank/step | ms/step | Seconds | Share |
| --- | --- | --- | --- | --- | --- |
| 0 (seq 896) | 0-416 | 16k | 9.5 | 3.95 | 16% |
| 1 (seq 2048) | 416-883 | 32k | 15.8 | 7.4 | 30% |
| 2 (seq 3072) | 883-1439 | 48k | 22.6 | 12.6 | 51% |
| taper + extension | 1439-1495 | 40k / 16k | 20 / 12 | 0.95 | 4% |
- Fit: ~2.2 ms per step that does not grow with tokens (optimizer, comms, launches; ~3.3 s of the run) plus
  ~0.42 us per token (~21.5 s). Final on-clock tail ~0.11 s (already small; #456's overlap idea gives little here).
- Price of a step: 16.8 ms and 0.18 mnat (#435) -> **1 mnat buys ~93 ms**. 0.3 s net needs a free gain of
  **~3.2 mnat**, or ~4.3 mnat if it costs 0.1 s. Chorus lean on #422: -3.3 mnat for +0.26 s: not enough.
- Kernel work (the other road) needs H100 profiles: blocked by the no-H100 rule.

## Ideas (ranked)
| # | Idea (source) | What changes | Evidence | Our estimate on #461 | Time cost | 5090 test | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Damp upper-layer Q/K early (arXiv 2605.10504) | lr x0.25 on upper attention Q/K (layers 8, 10; maybe 5) for the first ~4% of steps, ramp to 1 over 1% | 270M / 2.5B tokens: -18.7 mnat, 13% fewer tokens; gain gone with GLU MLPs (ours is relu^2: fits) | -1 to -5 mnat (guess; strong base, short windows) = 0.1-0.45 s | none (a learning-rate value) | small build, seed 999 pair | **first** |
| 2 | Token superposition early (arXiv 2605.06546) | stage 0 trains on bags of s=4-8 tokens (averaged inputs, multi-hot loss), then normal training | 270M / 42B tokens: -70 mnat at equal FLOPs; robust for s 4-8, r 0.2-0.4; never tested on short runs | wide: -10 to +10 mnat | none per step, but stage 0 reads s x more tokens | large build (n-gram hashes, copy head, sampled softmax use token ids) | second, after a rules check |
| 3 | Eval-time: retune #461's suffix backoff, add a document-local hidden-state cache | weight curve fit per match length (up to 32), cache over earlier positions of the same document | #461's curve was set by hand; CPLM already copies | +0.3 to +1.5 mnat = 0.03-0.14 s | none (validation is off the clock) | offline on a saved port model | too small alone |
| 4 | Cheaper Chorus (ours) | fuse the layer-8 read into existing kernels | -3.3 mnat measured on #422 | at zero cost ~0.3 s; realistic cost 0.1 s -> ~0.2 s | 0.26 s now | port cannot measure H100 cost (forecast was 0.13-0.23, real 0.26) | parked |
| 5 | Variance-adaptive Muon / Muon+ (2601.14603, 2602.21545) | per-element variance or extra normalization after the polar step | 1.33x fewer steps at 1.2B vs Muon | small: ANVIL already has the NorMuon lane-variance equalizer and normalization | elementwise per step | - | mostly covered |
| 6 | Exogenous anchors (2601.08131) | Q/K/V/gate mixed with projections of the input embedding | 450M+: 1.5x fewer tokens than gated attention | overlaps #461's x0 / value-embedding injections | +8-15% latency in the paper | - | dropped |

Already answered by our runs (not repeated): window and reach changes (upstream took ours), AttnRes, mHC, MoE
shapes and routers, Canon, product memory, n-gram table init from counts, snapshot ensembles, eval temperature
and window sweeps, ProRes warmup, value gate, context-demand / SSMax, LR pulses, dropping layer-0 attention, MoD.

## Plan
1. Idea 1 on the #422 port: time-varying per-matrix Q/K learning rate (ANVIL already has per_matrix_lr_mul),
   seed 999 pair; go to seeds 1000-1003 at < -2 mnat; H100 only if 5 seeds give <= -3.2 mnat at ~0 time.
   Open choices for the user (the paper is a 270M AdamW model): which layers are "upper" (8, 10 or 5, 8, 10),
   the factor (0.25), a fixed release at ~4% of steps instead of the paper's diagnostic trigger.
2. Idea 2 only after the user decides whether reading s x more tokens in stage 0 is within rule 1 (no data
   pipeline changes); if yes, a port prototype on stage 0 with s=4, r=stage 0.
3. Idea 3 only as an add-on measurement (no training runs).
</content>
</invoke>
<invoke name="Bash">
<parameter name="command">R="/c/Users/Ahmed/Desktop/HHU REPOs/speed-run/modded-nanogpt"; C:/Users/Ahmed/anaconda3/python.exe - <<'EOF'
p = r"C:\Users\Ahmed\Desktop\HHU REPOs\speed-run\modded-nanogpt\AGENTS.md"
s = open(p, "rb").read().decode("utf-8")
old = "Third screen 2026-12-27 in docs/phase5.md:"
assert s.count(old) == 1
s = s.replace(old, "IDEAS ON #461 SCREEN 2026-12-30 (user: no H100 until a clear 5090 go; PR needs >= 0.3 s) in docs/ideas-461.md: 1 mnat buys ~93 ms on #461 (0.3 s = ~3.2 mnat free); first pick upper-layer Q/K early lr damping (2605.10504), then token superposition in stage 0 (2605.06546, rules check first); nothing built. " + old)
open(p, "wb").write(s.encode("utf-8"))
EOF
wc -l "$R/AGENTS.md"; git -C "$R" add AGENTS.md docs/ideas-461.md && git -C "$R" commit -q -m "Ideas on #461: step-time map, ranked screen, plan" && git -C "$R" push -q origin HEAD 2>&1 | tail -1; git -C "$R" log --oneline -1