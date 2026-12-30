# Chorus n-gram value read on PR #422, 8xH100 (branch experiment/chorus-h100)

**Status (2026-12-30):** built `CHORUS=lean` (now the branch default; not yet run on 8xH100): layer 8 only, fp8, no
pad, static e4m3 gradient scale. Port: -2.85 +/- 0.37 mnat (5/5) at 21% of fp8's GPU work; est. 8xH100 cost
0.13-0.23 s, net +0.11 to +0.21 s at 120 ms/mnat. Kit: `records/track_1_short/2026-12-30_ChorusL8On422/`.
**Earlier (2026-12-29):** the two-layer fp8 read ran on 8xH100. Real gain, but it does not pay: -4.90 mnat for
+0.797 s (+2.85%); the pre-registered rule printed NO CUT after pool 1, so no pool 2. Base:
upstream PR #422 `fc772cf` (27.837 s, val 3.277981 +/- 0.001874, n=16; built on #416). Logs (laptop):
`speed-run/h100-logs/chorus-422/`. Node kit: `records/track_1_short/2026-12-28_ChorusOn422/`.

## Lean read (2026-12-30, user: "Build it for H100" after the port's layer-8 run passed its GO rule)
- `CHORUS=lean` = port `RTX_CHORUS=fp8 RTX_CHORUS_LAYERS=8 RTX_CHORUS_NARROW=1 RTX_CHORUS_SCALE=static` (port commit
  e034b69): P [384, 768] and gate [1, 6, 12] on layer 8, 294,984 parameters, zero start.
- No pad: `chorus.value_add` returns layer 8's aux_v 64 wide per head; `attention.py` views aux_v per head with
  `-1`, then keeps the leading v_dim channels (the same math as the padded add).
- Static scale (own choice, labelled): the gradient goes to e4m3 at the fixed 2/448 (#422's attention gradient scale
  1/448 times the gate bound 2); no amax pass; the fp8 transposes use #422's `glue_fp8_t`. z and P keep amax scales.
- Proof lines: `CHORUS mode=lean layers=8 heads=6 params=294984`, `CHORUS_CHECK learned=1 mode=lean layers=8`.
- Kit `2026-12-30_ChorusL8On422/`: the 2026-12-28 kit's pools and pre-registered rules (step cut at 120 ms/mnat,
  12-run rule-2 bar), arm folders `lean/` and `lean_cut/`; `gpu_check.py` checks lean's aux_v and all gradients
  against the CPU emulation (2%) and the exact read (6%/10%), and zero P against #422 exactly.
- What pays: pool 1 must show the gain (about -2.5 mnat or better) at under ~0.3 s; then the stats print a cut.

## Evidence before the node (RTX 5090 port of #422, branch experiment/chorus, docs/chorus.md there)
- proj, 5 seeds: -3.90 +/- 0.81 mnat, 5/5 lower; profiled GPU work +0.711 ms per 16k-token microbatch (1.79% of the run).
- fp8, 5 seeds: -4.48 +/- 0.99 mnat, 5/5 lower; GPU work +0.558 ms per microbatch (1.39%).
- Port wall time (+3.9% proj, +6.2% fp8) is mostly host-side idle: the port runs without CUDA graphs; a compile-log
  check found 0 graph breaks and the control's recompiles in every mode, so nothing blocks #422's CUDA graphs.
- The port is #414 + #422's MoE kernels; upstream #422 also carries #416's changes (stratified CPLM, stage-4 LR
  cooldown). The model topology Chorus plugs into (value-embedding layers 2 and 8, their gate, z) is the same.

## What runs
- `track_1_short/chorus.py`: the port's proj and fp8 reads, unchanged in math (lowrank, identity and stacked dropped).
  P_2 [768, 768], P_8 [384, 768], gate [2, 6, 12], all bf16, zero start, 884,880 parameters, no RNG draw.
  fp8: e4m3 z and P, e5m2 gradient, per-tensor amax scales, `torch._scaled_mm` (custom op `nanogpt::chorus_f8_mm`);
  z's fp8 copies once per forward. The fp8 read also runs in validation, as on the 5090 (own choice, labelled:
  #422's own fp8 is training-only).
- `track_1_short/config.py`: `CHORUS` = fp8 (branch default) | proj | off (= #422).
- `model/gpt.py`: init after CPLM (the last RNG draw), read added to aux_v of layers 2 and 8 next to the gated value
  embedding (the port's hook, line for line).
- `training.py`: chorus_gate as ve_gate_bank, chorus_proj as mudd_w1, both replicated Adam (one flat all-reduce
  and one fused Adam with #422's other replicated parameters).
- `train_gpt.py`: rank 0 prints `CHORUS mode=<m> layers=2,8 heads=6 params=884880` at startup and, after the final
  result line (off the clock), `CHORUS_CHECK learned=1 mode=<m> layers=2,8` (raises if P stayed zero or went nonfinite).

## Tests (CPU, `C:/Users/Ahmed/anaconda3/python.exe -m unittest discover -s tests -p 'test_*.py'`)
24 tests (8 for lean: shapes, params and proof lines, forward equal to fp8's and gradients no farther from exact,
no amax in the static backward, one-graph trace, its kit's files, gpu_check, pools and statistics), plus stage_time on synthetic logs, chorus_bench plumbing, gpu_check end to end at 256 tokens, knob (fresh interpreter), zero start and no RNG draw, proj vs fp64, quantize, fp8 emulation vs fp64 with
gradients, gradients at step 0, end check, one-graph trace (fullgraph=True) in both modes, wiring in gpt.py /
training.py / train_gpt.py, kit files, both pools' legs (seeds, order, env, resume) and refusals (inherited CHORUS
or NUM_SCHEDULED_ITERATIONS, bad step counts), pool statistics on synthetic logs (gain, step cut, pool 2 verdict,
no-cut case, refusals). Not covered on CPU: `_scaled_mm` and `glue_fp8_t` on H100 (gpu_check.py), #422's compile and
CUDA-graph capture with the new op (the smoke run).

## Node plan (pre-registered 2026-12-29, two node-hours in all)
1. `node.sh smoke` (~30 min with the Docker build): gpu_check on all 8 GPUs, one fp8 run (seed 99, in no pool; it
   warms the compile cache). Pass: the run finishes, prints both CHORUS lines, val loss finite.
2. `node.sh pool1` (~30 min): seeds 0-3, #422 and fp8 at 1049 steps each, alternating order: 8 runs.
   The statistics print the paired gain and time cost and the step cut:
   - predicted pool-2 mean = pool-1 fp8 mean + k x step_ms / 120 (mnat; the conservative end of 120-250 ms/mnat);
   - k = the largest cut keeping it one SE of the fp8 mean under the rule-2 bar of 12 runs
     (3.28 - t(0.99, 11) x max(1.3 mnat, SD) / sqrt(12) = 3.27898 at 1.3 mnat);
   - no cut (stop) if k = 0 or k x step_ms does not exceed fp8's time cost.
3. `node.sh pool2 <scheduled>` (~50 min): 12 fp8 runs at the cut + 3 #422 runs (pool 1's 4 count too).
   Time left at the end: `node.sh pool2 <scheduled> <n> 12` adds n runs, decided by the clock, never by the losses;
   every finished run counts.
4. Record candidate: pool 2 passes rule 2 (one-sided p < 0.01 under 3.28) and is faster than #422 (Welch, p < 0.01).
5. Forecast: pool 1 loss -3 to -4.5 mnat, time +0.15 to +0.25 s; a cut of ~15-20 steps; pool 2 -0.2 to -0.4 s.

## Result (2026-12-29, Nebius 8x H100 80GB HBM3, one session)
| Run | #422 loss / s | Chorus loss / s | Loss change | Time change |
| --- | --- | --- | --- | --- |
| fp8, seed 0 | 3.2770 / 27.964 | 3.2724 / 28.732 | -4.6 mnat | +0.768 s |
| fp8, seed 1 | 3.2759 / 27.909 | 3.2707 / 28.735 | -5.2 mnat | +0.826 s |
| fp8, mean of 2 | 3.27645 / 27.936 | 3.27155 / 28.733 | -4.90 +/- 0.42 mnat | +0.797 s (+2.85%) |
| proj, seed 0 | 3.2770 / 27.964 | 3.2721 / 29.019 | -4.9 mnat | +1.055 s (+3.77%) |
| fp8 smoke, seed 99 | - | 3.2744 / 28.744 | - | - |

- The gain transfers from the 5090 (-4.48 mnat there). The cost does not shrink: +2.85% of the H100 run against
  fp8's 1.39% GPU-work share on the 5090, about twice it (earlier ideas: 0.23-0.62x).
- Net at 120/164/250 ms per mnat: -209 / +7 / +428 ms. The best cut (28 steps) nets -30 ms: NO CUT.
- Where it goes (`stage_time.py`): fp8 +0.326 ms per 16k tokens per rank and +0.078 ms per step: 0.72 s from
  tokens, 0.08 s fixed. proj: +0.358 ms per 16k tokens + 0.25 ms per step (one run). It scales with tokens: the read
  itself, not a launch or sync cost.
- The read alone on one H100 (`chorus_bench.py`, 48k tokens, forward + backward, compiled): proj 0.82 ms (GEMM 0.45,
  elementwise 0.35), fp8 1.26 ms (elementwise 0.49, amax 0.40, GEMM 0.37). The GEMMs are only a third to a half;
  the rest is memory-bound work on [tokens, 768] tensors (gate multiply, layer 8's pad to 128, the add into the
  values and their backward, and fp8's amax passes). In the full compiled model fp8 still beats proj (+0.80 vs
  +1.06 s), so the bench's fusions differ from the model's; it is a ranking of components, not of modes.
- Why the share doubles: per 16k tokens the read costs 0.33 ms on H100 against 0.56 ms on the 5090 (1.7x faster),
  while #422 as a whole runs about 3x faster per GPU there. Memory-bound elementwise work gains least on H100.
- Targets for the 5090 (cut the cost by about half; at -4.9 mnat that pays even at 120 ms per mnat):
  1. No padded, gated copies: fold the gate and layer 8's 64-wide write into one fused add into the values
     (forward and backward);
  2. fp8 without amax passes on activations and gradients (delayed or fixed scales);
  3. fewer read tokens or narrower output (e.g. one layer, or a lower rank at the same gain).

## Commands, lean kit (the user's SSH session on the node; Docker as in the earlier kits)
```bash
git clone -b experiment/chorus-h100 https://github.com/x4ahmed/modded-nanogpt.git && cd modded-nanogpt && sudo docker build -t modded-nanogpt . && sudo docker run --rm --name run --gpus all --ipc=host --ulimit memlock=-1:-1 -v $(pwd)/..:/work -w /work/modded-nanogpt modded-nanogpt bash records/track_1_short/2026-12-30_ChorusL8On422/node.sh smoke 2>&1 | tee smoke.log
```
Then, inside tmux (`tmux new -s pool`), pool 1; pool 2 with the `node.sh pool2 <scheduled>` line it prints:
```bash
cd ~/modded-nanogpt && sudo docker run --rm --name run --gpus all --ipc=host --ulimit memlock=-1:-1 -v $(pwd)/..:/work -w /work/modded-nanogpt modded-nanogpt bash records/track_1_short/2026-12-30_ChorusL8On422/node.sh pool1 2>&1 | tee pool1.log
```
