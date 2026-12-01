"""GPU self-check of the column-weighted CPLM CE kernel on every GPU of the node, before any timed run.

    python records/track_1_short/2026-12-01_StratifiedX11136On414/gpu_check.py     (from the repository root)

The same check main() runs on each rank at start-up (track_1_short/perf/kernels/stratified_cplm.py
check_weighted_kernel), here on more rows and on every visible GPU:
1. with every column log weight 0, the weighted kernel reproduces PR #414's plain CPLM kernel at the same width
   (13184) byte for byte: losses, e5m2 gradient bytes, d p_copy, d a_sink;
2. with a weighted tail (w = 19.125), its losses and e5m2 logit gradient match the weighted mixture NLL written out
   in fp64 torch (autograd for the gradient), within the fp16 / e5m2 rounding the kernel applies.
Exits non-zero on any mismatch: do not start a run then.
"""
import os
import sys

sys.path[0] = os.getcwd()  # the repository root, not this folder (its files must not shadow the stdlib)
import torch

from track_1_short.perf.kernels import stratified_cplm
from track_1_short.stratified_softmax import ENABLED, EXACT_IDS, TAIL_IDS, WIDTH


def main() -> int:
    assert ENABLED, "STRATIFIED_SOFTMAX=0: nothing to check"
    failures = 0
    for index in range(torch.cuda.device_count()):
        torch.cuda.set_device(index)
        stratified_cplm.KERNEL = None  # compile on this device
        stratified_cplm.init()
        problem = stratified_cplm.check_weighted_kernel(n_rows=2048)
        failures += problem is not None
        print(f"GPU {index} ({torch.cuda.get_device_name(index)}): P={WIDTH} ({EXACT_IDS} exact + {TAIL_IDS} tail) "
              f"{'ok' if problem is None else 'MISMATCH: ' + problem}")
    print(f"GPU CHECK {'PASSED' if failures == 0 else 'FAILED'} on {torch.cuda.device_count()} GPUs")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
