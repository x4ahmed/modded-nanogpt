# Chorus n-gram value read on PR #422, 8xH100 (branch experiment/chorus-h100)

**Status (2026-12-28):** built, CPU-tested (16/16), not yet run on a GPU. Base: upstream PR #422 `fc772cf` (27.837 s,
val 3.277981 +/- 0.001874, n=16; built on #416). proj and fp8 are both built (user 2026-12-28); the node plan pools
fp8 only, in two pools within two node-hours (user 2026-12-29: max two hours in all; proj dropped).
Node kit: `records/track_1_short/2026-12-28_ChorusOn422/`.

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
16 tests: stage_time on synthetic logs, chorus_bench plumbing, gpu_check end to end at 256 tokens, knob (fresh interpreter), zero start and no RNG draw, proj vs fp64, quantize, fp8 emulation vs fp64 with
gradients, gradients at step 0, end check, one-graph trace (fullgraph=True) in both modes, wiring in gpt.py /
training.py / train_gpt.py, kit files, both pools' legs (seeds, order, env, resume) and refusals (inherited CHORUS
or NUM_SCHEDULED_ITERATIONS, bad step counts), pool statistics on synthetic logs (gain, step cut, pool 2 verdict,
no-cut case, refusals). Not covered on CPU: `_scaled_mm` on H100 (gpu_check.py), #422's compile and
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

## Commands (the user's SSH session on the node; Docker as in the earlier kits)
```bash
git clone -b experiment/chorus-h100 https://github.com/x4ahmed/modded-nanogpt.git && cd modded-nanogpt && sudo docker build -t modded-nanogpt . && sudo docker run --rm --name run --gpus all --ipc=host --ulimit memlock=-1:-1 -v $(pwd)/..:/work -w /work/modded-nanogpt modded-nanogpt bash records/track_1_short/2026-12-28_ChorusOn422/node.sh smoke 2>&1 | tee smoke.log
```
Then, inside tmux (`tmux new -s pool`), pool 1; pool 2 with the `node.sh pool2 <scheduled>` line it prints:
```bash
cd ~/modded-nanogpt && sudo docker run --rm --name run --gpus all --ipc=host --ulimit memlock=-1:-1 -v $(pwd)/..:/work -w /work/modded-nanogpt modded-nanogpt bash records/track_1_short/2026-12-28_ChorusOn422/node.sh pool1 2>&1 | tee pool1.log
```
