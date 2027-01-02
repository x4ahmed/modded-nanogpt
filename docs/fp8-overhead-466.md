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
- `RTX_STEP_BENCH=1` (`portable/step_bench.py`): after the trainer's warmup, timed blocks of real training steps per
  arm instead of the trials, then exit. `RTX_STEP_BENCH_ARMS` (default `orig,direct,cached,bf16,noplan`),
  `_ROUNDS` (5), `_BLOCK` (4 steps), `_SEED`, `_PROFILE_STAGES` (1,2), `_KEEP_TRACES`.
  - noplan (step bench only): orig's model with every `selected_lt.run` call sent to `torch._scaled_mm` without
    planning (Q/K/V, MLP, lm_head, sampled head; `portable/lt_audit.py`). Bitwise the same result, as run() only
    keeps an algorithm that matched `torch._scaled_mm` byte for byte.

## Investigations and files

1. Root cause: `portable/lt_audit.py` wraps `selected_lt.run` / `plan` and classifies every call (planned,
   planned_first, missing, rejected, capture_skip, untuned, long) with its host time and planning time, by shape and
   model site (qkv / mlp / lm_head). Run once per stage in the step bench, and per case in the microbenchmark.
2. Microbenchmark of the original projection (`tools/fp8_overhead_bench.py`): 3 shapes x T in {16384, 20480, 24576} x
   4 implementations, random interleaved rounds. Per case: CUDA-graph GPU time (fwd+bwd, fwd alone, eager under
   graph), compiled fullgraph and eager launched (wall and host issue time), fwd and bwd apart, peak memory and
   memory held for the backward, kernels per iteration and GPU busy/idle (`portable/trace_stats.py`: device
   activities only, interval union, idle in [0, 1]), selected_lt paths. Also the x quantize alone, and the isolated
   GEMMs: `torch._scaled_mm`, the same behind a pass-through custom op, `selected_mm`, the cached op and a bf16
   `torch.mm` of the same values, per Q/K/V GEMM shape: host us per call, GPU us per call, compiled marginal host us.
3. Real training steps (`portable/step_bench.py`, via `run_rtx.sh`): one block of 4 consecutive steps from the middle
   of each of the 5 stages (two Adam, two non-Adam), each the trainer's own `train_step` (8 rank slices of
   microbatches, accumulation, optimizer, table events, fp8 cache refresh). The same prefetched batches for every
   arm and round; the trial loop's reset before every block (the same model, optimizer, tables, caches and RNG);
   every arm warmed on every block untimed; then 5 rounds in random arm order, synchronized wall time per block,
   gc off. After: the selected_lt audit on orig, the weight-cache refresh timed alone, one profiled step per arm.
   Seconds per run: each stage's median ms/step x its steps.
4. Wider inventory: the audit's per-site rows (MLP and lm_head GEMMs go through the same op) and noplan, which removes
   planning model-wide; MoE experts use Triton grouped GEMMs (not selected_lt), the output projection is bf16
   (`projection_lt`, same planning scheme, counted by caller in the audit).

## Correctness

- `tests/check_fp8_overhead.py` (GPU, all shapes and sizes): direct and cached give orig's bytes on every output and
  gradient, eager and compiled; compiled vs eager reported; the bf16 backward kernel's output cast to e4m3 by the
  original expression equals the original kernel's bytes (both layouts) and its SSMax gradient bit for bit; bf16
  within 4 bf16 roundings of fp64 on q, k, v, dX, dW and no less accurate than orig anywhere; pass-through and cached
  GEMM ops give `torch._scaled_mm`'s bytes. Compile failures fail.
- `tests/check_rtx5090.py --env RTX_QKV_IMPL=<x>` for all four: 2 real updates and full validation, finite losses,
  gradients and updates, and the proof line (none for orig).
- Step bench: finite losses and parameters; new graphs compiled for direct/cached/bf16 and none for noplan; direct,
  cached and noplan give orig's loss bitwise at every step where orig reproduces itself bitwise (steps where orig
  itself varies are reported against orig's range, not judged); bf16's first step differs from orig's.
- `tests/test_fp8_overhead.py` (CPU, 29 tests): knob, emulated projections vs fp64, the port's planned-shape
  inventory from selected_lt's tables, the audit against selected_lt.run's real source, trace accounting, step-bench
  protocol, summary weighting, wiring (the original PackedFP8QKV branch verbatim; the step reset is the trial reset).

## Run (one 5090, inside the allocation)

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin \
  && git switch analysis/fp8-overhead-466 && git pull --ff-only
bash tools/run_fp8_overhead_466.sh 2>&1 | tail -n 200
```

Stages check -> smoke -> full -> summary (`FP8OVH_STAGES` picks a subset); any failure stops the run. Output in
`logs/fp8ovh-466-<stamp>/`: `launcher.txt`, `check.json`, `rtx5090-*.txt`, `smoke/`, `bench.json`, `step/step_bench.json`,
`step/console.txt`, `summary.md`, `summary.json`. Estimated 3-4 h (check ~1 h: four trainer checks with their
compiles; smoke ~45 min; full ~1.5-2 h).

## Results

Pending the GPU run.
