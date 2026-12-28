# Chorus n-gram value read on PR #422, 8xH100 (branch experiment/chorus-h100)

**Status (2026-12-28):** built, CPU-tested (13/13), not yet run on a GPU. Base: upstream PR #422 `fc772cf` (27.837 s,
val 3.277981 +/- 0.001874, n=16; built on #416). Arms: #422, `CHORUS=proj`, `CHORUS=fp8` (user 2026-12-28: "build fp8
and original proj for H100 ... a pool of runs that has 422, fp8 and proj so at the end we can clearly see who wins").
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
13 tests: knob (fresh interpreter), zero start and no RNG draw, proj vs fp64, quantize, fp8 emulation vs fp64 with
gradients, gradients at step 0, end check, one-graph trace (fullgraph=True) in both modes, wiring in gpt.py /
training.py / train_gpt.py, kit files, pool leg order and refusal of an inherited CHORUS, pool statistics on
synthetic logs (numbers and refusals). Not covered on CPU: `_scaled_mm` on H100 (gpu_check.py), #422's compile and
CUDA-graph capture with the new op (the smoke run).

## Node plan (pre-registered 2026-12-28)
1. `node.sh smoke`: gpu_check on all 8 GPUs, then one fp8 run (seed 0, not in the pool). Pass: the run finishes,
   prints both CHORUS lines, val loss finite.
2. `node.sh pool 8`: seeds 0-7, each runs #422 (`fc772cf` checkout), proj and fp8 with that TRAIN_SEED, order
   rotating (BPF, PFB, FBP, ...): 24 runs, every one counts. About 2-3 node-hours with setup (estimate).
3. Reading, per candidate, paired by seed against #422:
   - Gain real: mean loss change < 0 with paired p < 0.05.
   - Net value at the H100 price of a millinat (#92 write-up: 164 ms central, 120-250 band) = gain x price - time
     cost. Winner: the larger net at 164 ms. Record-PR candidate: net > 0 at 120 ms and rule 2 (mean < 3.28,
     one-sided p < 0.01).
   - Kill: net < 0 even at 250 ms.
   - fp8 vs proj on loss (a 0.6 mnat difference on the 5090) is not resolvable with 8 seeds; their time difference is
     (run SD ~0.02 s).
4. Forecast: loss -3 to -4.5 mnat if the port's gain transfers; time +0.15 to +0.25 s (the port's GPU-work share,
   1.4-1.8%, times the past port-to-H100 time ratios 0.23-0.62x, median 0.46x); net about +0.3 to +0.6 s at 164 ms.

## Commands (the user's SSH session on the node; Docker as in the earlier kits)
```bash
git clone -b experiment/chorus-h100 https://github.com/x4ahmed/modded-nanogpt.git && cd modded-nanogpt && sudo docker build -t modded-nanogpt . && sudo docker run --rm --name run --gpus all --ipc=host --ulimit memlock=-1:-1 -v $(pwd)/..:/work -w /work/modded-nanogpt modded-nanogpt bash records/track_1_short/2026-12-28_ChorusOn422/node.sh smoke 2>&1 | tee smoke.log
```
Then, inside tmux (`tmux new -s pool`):
```bash
cd ~/modded-nanogpt && sudo docker run --rm --name run --gpus all --ipc=host --ulimit memlock=-1:-1 -v $(pwd)/..:/work -w /work/modded-nanogpt modded-nanogpt bash records/track_1_short/2026-12-28_ChorusOn422/node.sh pool 8 2>&1 | tee pool.log
```
