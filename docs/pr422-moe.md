# RTX 5090 control for Phase 4

Branch `pr422-moe-baseline` starts at `pr-baseline` (69b98a8). It imports only the MoE changes
from [#422 at fc772cf](https://github.com/KellerJordan/modded-nanogpt/pull/422), including the MoE
cache write optimization inherited from #416. It keeps #414's 1,049 updates, data, validation,
optimizer, dense MLPs and attention. The full #422 H100 time does not describe this port.

- Eight top-1 experts of width 1024 at layers 1, 3, 5, 6 and 8. Layer 8 keeps its parallel 2816-wide MLP.
- Fused routing, gate backward, routed input gradient, grouped weight-gradient launch and Gluon tile order.
  The SM120 path keeps the pointer-store fix and Triton fallback. Input-gradient tile count follows the
  actual expert width, with shared-memory stage retry. The production dot kernel is checked directly
  against the unfused reference. The intermediate H100 comparison kernel was omitted.
- Local quantization skips the column write. The trainer rebuilds columns after gathering row weights.
  Full quantization initializes both caches at startup and after reset.
- Startup checks random nonzero gradients against the previous operations and PyTorch. Expect
  `RTX_MOE pr=422 experts=8 hidden=1024 topk=1`, passing kernel checks and finite training and validation.
  From a clean checkout on one allocated GPU, run `python -u tests/check_rtx5090.py --seed 999`
  before the first full pair. A CPU pass cannot verify the GPU kernels.
