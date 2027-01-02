# FP8 overhead on the #466 port (analysis/fp8-overhead-466)

Branch `analysis/fp8-overhead-466` from `experiment/rtx-466` at 82ef865. A hardware diagnostic, not an idea: the
architecture stays #466's dense Q/K/V everywhere; only how the Q/K/V projection executes changes, behind a default-off
knob. No full training run.

## Why

The shared-QK study (analysis/shared-qk-466) changed precision and architecture at the same time:

| Variant | CUDA graph s/run | Compiled s/run |
|---|---|---|
| orig FP8 | 58.43 | 104.85 |
| shared FP8 r128 | 54.14 | 128.42 |
| shared BF16 r128 | 58.75 | 62.85 |
| shared BF16 r192 | 67.17 | 70.96 |

In CUDA graphs fp8 was at least as fast; compiled, bf16 was ~42 s faster. Questions: is FP8 faster than BF16 on the
port's hardware and in its training step, where the compiled overhead comes from, and whether FP8 can keep its speed
without it.

## What selected_lt does on the port (read from the code)

Every fp8 GEMM spelled `selected_mm` (Q/K/V, dense MLP, lm_head, sampled head) is the custom op
`nanogpt::selected_lt` -> `selected_lt.run`. For a shape in its H100-tuned table (and row-major a, column-major b) it
builds a cuBLASLt plan on every call (MatmulDesc, 4 layouts, a preference, `MatmulAlgoGetHeuristic` for up to 96
algorithms through ctypes), launches the table's index, then destroys it all; other shapes fall back to
`torch._scaled_mm`. If the table's index is not offered on this card, it plans, then falls back (unlogged). The bf16
output projection's `projection_lt` plans the same way. CUDA graphs replay the launched kernel and skip all of this;
torch.compile without graphs pays it on every call.

Port Q/K/V GEMMs that plan (tests/test_fp8_overhead.py `test_port_inventory`): T=16384 forward of all three shapes
and the half-V dW (768x512x16384). T=20480 and 24576, every dX, and the narrow and wide dW use `torch._scaled_mm`.

## Knobs (all default off)

- `RTX_QKV_IMPL` = `orig` (default, #466 unchanged) | `direct` | `cached` | `bf16` (`portable/qkv_impl.py`):
  - direct: PackedFP8QKVFunction line for line, every GEMM a direct `torch._scaled_mm` (same e4m3 operands, scales,
    layouts, fast accumulation, fused backward kernel); no custom op, no planning.
  - cached: the same, with selected_lt's own algorithm from a plan built once per shape and alignment
    (`fp8ovh::cached_lt`, `portable/qkv_impl_gpu.py`) where selected_lt would plan.
  - bf16: dense bf16 forward and a real bf16 backward: the fused norm/rotary/SSMax backward kernel's own arithmetic
    storing bf16 instead of e4m3, then `torch.mm` for dW and dX. No x quantize, no attention fp8 cache refresh.
  - Proof line in the trainer log when not orig: `QKV_IMPL impl=<x> step_bench=<0|1>`.
- `RTX_STEP_BENCH=1` (`portable/step_bench.py`): after the trainer's warmup, real training steps timed per arm on
  every distinct workload of the schedule instead of the trials, then exit. `RTX_STEP_BENCH_ARMS` (default
  `orig,direct,cached,bf16,noplan`), `_ROUNDS` (5), `_PRIME` (24 priming steps), `_CLASSES` (`all` | `per-stage`, the
  smoke), `_SEED`, `_PROFILE_STAGES` (1,2), `_KEEP_TRACES`.
  - noplan (step bench only): orig's model with every `selected_lt.run` call sent to `torch._scaled_mm` without
    planning (Q/K/V, MLP, lm_head, sampled head; `portable/lt_audit.py`). Bitwise the same result, as run() only
    keeps an algorithm that matched `torch._scaled_mm` byte for byte.

## Investigations and files

1. Root cause: `portable/lt_audit.py` wraps `selected_lt.run` / `plan` and classifies every call (planned,
   planned_first, missing, rejected, capture_skip, untuned, long) with its host time and planning time, by shape and
   model site (qkv / mlp / lm_head). Run once per workload class in the step bench (weighted by its steps), and per
   case in the microbenchmark.
2. Microbenchmark of the original projection (`tools/fp8_overhead_bench.py`): 3 shapes x T in {16384, 20480, 24576} x
   4 implementations, random interleaved rounds. Per case: CUDA-graph GPU time (fwd+bwd, fwd alone, eager under
   graph), compiled fullgraph and eager launched (wall and host issue time), fwd and bwd apart, peak memory and
   memory held for the backward, kernels per iteration and GPU busy/idle (`portable/trace_stats.py`: device
   activities only, interval union, idle in [0, 1]), selected_lt paths. Also the x quantize alone, and the isolated
   GEMMs: `torch._scaled_mm`, the same behind a pass-through custom op, `selected_mm`, the cached op and a bf16
   `torch.mm` of the same values, per Q/K/V GEMM shape: host us per call, GPU us per call, compiled marginal host us.
3. Real training steps (`portable/step_bench.py`, via `run_rtx.sh`), each the trainer's own `train_step` (8 rank
   slices of microbatches, accumulation, optimizer, table events, fp8 cache refresh).
   - Workloads: every one of the 1,463 steps falls in one of 39 classes by stage, sampled width P and stratified or
     not, Adam or not, table event or not, embed untied or not, attention windows, and fp8 bootstrap (the first 15
     steps' exact-scale refresh). One representative step (the class's middle step) is timed per class; seconds per
     run = each class's median ms x its steps. This covers the 217 stratified steps (181 in stage 2), the table events
     of every stage, the split step and the untied final stage.
   - State: each class's step runs from the state the real schedule reaches there. From the trial reset the trainer
     runs (orig, untimed) the 24 real steps before it, or continues the previous class's chain (13 resets, 386
     priming steps in all); the bootstrap classes start at step 0. So delayed fp8 scaling is active (or, for the
     bootstrap classes, still exact), the embed is untied after the split step, table gradients have their period
     behind them, and the optimizer has state. Checked at each snapshot: the fp8 refresh counter and the embed split
     agree with the class. Then one snapshot of the whole training state (`portable/state_snapshot.py`: every
     reachable tensor storage byte for byte in place, references, Python scalars, numpy arrays, generator and RNG
     states); every run of every arm starts from it.
   - Per class: the primed state's own step (the fidelity sample), each other arm once untimed, then 5 rounds in random
     arm order (restore, synchronize, time the step, synchronize; gc off). Each sample is the loss plus an exact
     fingerprint of the result (fp64 sum and sum of squares over all parameters and the n-gram table). Then the
     selected_lt audit on orig, and for stages 1 and 2 one profiled step per arm. The weight-cache refresh is timed
     alone at the end.
   - Limits: the weights are the initial weights plus the priming steps, not a trained model's (no full training run).
     A step's work does not depend on the weight values except through data-dependent routing (MoE loads), which a
     trained model may spread differently. The data are the first training batches.
4. Wider inventory: the audit's per-site rows (MLP and lm_head GEMMs go through the same op) and noplan, which removes
   planning model-wide; MoE experts use Triton grouped GEMMs (not selected_lt), the output projection is bf16
   (`projection_lt`, same planning scheme, counted by caller in the audit).

## Correctness

- `tests/check_fp8_overhead.py` (GPU, all shapes and sizes): direct and cached give orig's bytes on every output and
  gradient, eager and compiled; compiled vs eager reported; the bf16 backward kernel's output cast to e4m3 by the
  original expression equals the original kernel's bytes (both layouts) and its SSMax gradient meets the bounds
  below; bf16
  within 4 bf16 roundings of fp64 on q, k, v, dX, dW and no less accurate than orig anywhere; pass-through and cached
  GEMM ops give `torch._scaled_mm`'s bytes. Compile failures fail.
- `tests/check_rtx5090.py --env RTX_QKV_IMPL=<x>` for all four: 2 real updates and full validation, finite losses,
  gradients and updates, and the proof line (none for orig).
- Step bench (a failure fails the run): finite losses, parameters and table; no graph compiled inside the clock; new
  graphs for direct/cached/bf16 and none for noplan; the fp8 counter and embed split agree with each class.
  Comparison per class and component (loss, parameter sum and sum of squares, table sum and sum of squares),
  `step_bench.compare`: where orig reproduces a component bitwise over its 5 rounds the arm must match it bitwise;
  elsewhere the arm must lie inside orig's noise band (orig's min/max widened by 3x its range). The class is `pass`
  (no failure, at least one bitwise-testable component), `fail`, or `inconclusive` (orig reproduced nothing bitwise;
  reported as such, never counted as a pass). Applied to direct, cached and noplan against orig (any `fail` fails
  the run), and to the snapshot itself (the primed state's own step against the restored runs). bf16's loss must
  differ from orig's; its differences are reported in units of orig's noise, not judged.
- SSMax slope gradient of the bf16 backward kernel: it is a reduction the recompiled kernel may order differently
  (offline SM120 builds of both kernels lay it out differently), so it passes bit equality or both of the shared-QK
  study's bounds (6aa4ecc): within two fp32 summation orders of the original kernel's, and within the fp64 accuracy
  bound (`qkv_impl.ssmax_grad_verdict`); both ratios are reported. The e4m3 gradient bytes stay bit-for-bit.
- `tests/test_fp8_overhead.py` (CPU, 40 tests): knob, emulated projections vs fp64, the SSMax verdict (reference vs
  autograd, reordered sums pass, 100x the accuracy bound fails), the port's planned-shape inventory from
  selected_lt's tables, the audit against selected_lt.run's real source, trace accounting, the step-bench workload
  classes on the real schedule (every step in one class; stratified, event, untied and bootstrap counts), chains
  (bootstrap from step 0, delayed scaling, untie reached; too-short priming raises), the comparison rules (bitwise,
  noise band, inconclusive, non-finite), the snapshot round trip on CPU, summary weighting, wiring.

## Run (one 5090, inside the allocation)

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin \
  && git switch analysis/fp8-overhead-466 && git pull --ff-only
bash tools/run_fp8_overhead_466.sh 2>&1 | tail -n 200
```

Stages check -> smoke -> full -> summary (`FP8OVH_STAGES` picks a subset); any failure stops the run. Output in
`logs/fp8ovh-466-<stamp>/`: `launcher.txt`, `check.json`, `rtx5090-*.txt`, `smoke/`, `bench.json`, `step/step_bench.json`,
`step/console.txt`, `summary.md`, `summary.json`. Estimated 4-5 h (check ~1 h: four trainer checks with their
compiles; smoke ~1 h: 5 classes, 120 priming steps; full ~2-2.5 h: 39 classes, ~1,600 steps, about 1,200 snapshot
restores, and the compiles of every step graph for direct, cached and bf16).

## Results

Pending the GPU run.
