"""Compare two RTX_PROFILE_STEPS runs of the nested block (portable/nested_profile.py, docs/nested-464.md).

    python tools/profile_nested_464.py <control profile.json> <candidate profile.json>

Prints ms per step (8 virtual ranks, 16 microbatches at 24,576 rows) for each measure, both runs and the difference.
"""
import json
import sys
from pathlib import Path

ROWS = [
    ("step wall time (clean window)", ("clean", "wall_ms")),
    ("  host: candidate construction", ("clean", "host_ms", "build")),
    ("  host: upload (copies wait for the GPU)", ("clean", "host_ms", "upload")),
    ("  host: forward call", ("clean", "host_ms", "forward")),
    ("  host: backward call", ("clean", "host_ms", "backward")),
    ("  host: rest of the step", ("clean", "host_ms", "rest")),
    ("GPU: upload + row gather", ("clean", "gpu_ms", "upload")),
    ("GPU: forward", ("clean", "gpu_ms", "forward")),
    ("GPU: backward", ("clean", "gpu_ms", "backward")),
    ("GPU busy (kernels, copies)", ("kernels", "busy_ms")),
    ("GPU idle = wall - busy (waits for the CPU)", ("clean", "gpu_idle_ms")),
    ("lm_head: logit GEMM", ("kernels", "lm_head_ms", "logit_gemm")),
    ("lm_head: dX GEMM", ("kernels", "lm_head_ms", "dx_gemm")),
    ("lm_head: dW GEMM (sampled rows)", ("kernels", "lm_head_ms", "dw_gemm")),
    ("lm_head: dW op (sample + GEMM + densify)", ("kernels", "lm_head_ms", "dw_op")),
    ("lm_head: weighted CE kernel", ("kernels", "lm_head_ms", "weighted_ce")),
    ("lm_head: row gather kernel", ("kernels", "lm_head_ms", "row_gather")),
    ("host blocked in CUDA syncs (profiled)", ("kernels", "host_sync_ms")),
    ("step wall time (profiled window)", ("kernels", "wall_ms")),
]
CALLS = ("logit_gemm", "dx_gemm", "dw_gemm", "dw_op", "weighted_ce", "row_gather")


def get(report, path):
    value = report
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def arm_name(report):
    arm = report.get("arm") or {}
    return f"nested{arm.get('width')}" if arm.get("nested") else "control"


def compare(base, cand):
    names = (arm_name(base), arm_name(cand))
    lines = [f"steps clean {base['clean_steps']}, profiled {base['kernel_steps']}; candidate counts "
             f"{base.get('width')} vs {cand.get('width')}; microbatches per step "
             f"{base['microbatches_per_step']} vs {cand['microbatches_per_step']}",
             f"{'ms per step':44s} {names[0]:>12s} {names[1]:>12s} {'difference':>11s}"]
    for label, path in ROWS:
        a, b = get(base, path), get(cand, path)
        cells = [f"{x:12.2f}" if x is not None else f"{'-':>12s}" for x in (a, b)]
        diff = f"{b - a:+11.2f}" if a is not None and b is not None else f"{'-':>11s}"
        lines.append(f"{label:44s} {cells[0]} {cells[1]} {diff}")
    calls = [f"{k}={get(base, ('kernels', 'calls_per_step', k))}/{get(cand, ('kernels', 'calls_per_step', k))}"
             for k in CALLS]
    lines.append("calls per step (control/candidate, expect 16): " + " ".join(calls))
    return "\n".join(lines)


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    base, cand = (json.loads(Path(p).read_text(encoding="utf-8")) for p in argv)
    print(compare(base, cand))


if __name__ == "__main__":
    main(sys.argv[1:])
