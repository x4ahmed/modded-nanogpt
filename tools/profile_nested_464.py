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
    ("step wall time (profiled window)", ("kernels", "wall_ms")),
    ("GPU busy (profiled window)", ("kernels", "busy_ms")),
    ("GPU uncovered time (profiled window)", ("kernels", "uncovered_ms")),
    ("lm_head: logit GEMM", ("kernels", "lm_head_ms", "logit_gemm")),
    ("lm_head: dX GEMM", ("kernels", "lm_head_ms", "dx_gemm")),
    ("lm_head: dW GEMM (sampled rows)", ("kernels", "lm_head_ms", "dw_gemm")),
    ("lm_head: dW op (sample + GEMM + densify)", ("kernels", "lm_head_ms", "dw_op")),
    ("lm_head: weighted CE kernel", ("kernels", "lm_head_ms", "weighted_ce")),
    ("lm_head: row gather kernel", ("kernels", "lm_head_ms", "row_gather")),
    ("lm_head: sum (dW GEMM inside dW op)", ("kernels", "head_sum_ms")),
    ("host blocked in CUDA syncs (profiled)", ("kernels", "host_sync_ms")),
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


def derived(report):
    # 952b872 stored a cross-window difference in clean.gpu_idle_ms. Never use that field.
    k = report["kernels"]
    wall, busy = k["wall_ms"], k["busy_ms"]
    uncovered = wall - busy if 0 < busy <= wall else None
    head = k["lm_head_ms"]
    parts = ("logit_gemm", "dx_gemm", "dw_op", "weighted_ce", "row_gather")
    total = sum(head[p] for p in parts) if all(p in head for p in parts) else None
    return dict(report, kernels=dict(k, uncovered_ms=uncovered, head_sum_ms=total))


def row(label, a, b):
    cells = [f"{x:12.2f}" if x is not None else f"{'-':>12s}" for x in (a, b)]
    diff = f"{b - a:+11.2f}" if a is not None and b is not None else f"{'-':>11s}"
    return f"{label:44s} {cells[0]} {cells[1]} {diff}"


def compare(base, cand):
    base, cand = derived(base), derived(cand)
    names = (arm_name(base), arm_name(cand))
    lines = [f"steps clean {base['clean_steps']}, profiled {base['kernel_steps']}; candidate counts "
             f"{base.get('width')} vs {cand.get('width')}; microbatches per step "
             f"{base['microbatches_per_step']} vs {cand['microbatches_per_step']}",
             f"{'ms per step':44s} {names[0]:>12s} {names[1]:>12s} {'difference':>11s}"]
    for label, path in ROWS:
        lines.append(row(label, get(base, path), get(cand, path)))
    calls = [f"{k}={get(base, ('kernels', 'calls_per_step', k))}/{get(cand, ('kernels', 'calls_per_step', k))}"
             for k in CALLS]
    lines.append("calls per step (control/candidate, expect 16): " + " ".join(calls))
    lines.append("Uncovered time includes tracing overhead. Clean-window GPU idle time is unknown.")
    # Each file saves only its 30 largest groups. Absence from a list gives no reliable duration.
    a, b = (dict(r["kernels"].get("top_kernels_ms", ())) for r in (base, cand))
    shared = sorted(a.keys() & b.keys(), key=lambda key: (-abs(b[key] - a[key]), key))
    if shared:
        lines.append("Largest changes among kernel groups in both top 30 lists (profiled ms/step)")
        lines.extend(row(key, a[key], b[key]) for key in shared[:10])
    return "\n".join(lines)


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    base, cand = (json.loads(Path(p).read_text(encoding="utf-8")) for p in argv)
    print(compare(base, cand))


if __name__ == "__main__":
    main(sys.argv[1:])
