"""Compare two kernel profiles (track_1_short/portable/profile_window.py), per microbatch.

Usage: python tools/profile_compare.py logs/profile-control.json logs/profile-proj.json [--top 30]

Prints each profile's kernel and wall time per microbatch, the difference, then the kernel groups that
changed most: only in the candidate (new work), only in the control (fusions the change broke or
replaced), and in both with a different time. Inductor's kernel numbers are stripped, so a kernel that
moved within the graph is still matched. Reads only the two files.
"""
import argparse
import json
from pathlib import Path


def per_microbatch(report):
    n = report["microbatches"]
    return {k: (v["calls"] / n, v["us"] / n / 1000) for k, v in report["kernels"].items()}  # calls, ms


def compare(control, candidate):
    c, d = per_microbatch(control), per_microbatch(candidate)
    rows = []
    for name in set(c) | set(d):
        cc, cm = c.get(name, (0.0, 0.0))
        dc, dm = d.get(name, (0.0, 0.0))
        kind = "new" if name not in c else "gone" if name not in d else "both"
        rows.append(dict(name=name, kind=kind, control_ms=cm, candidate_ms=dm, delta_ms=dm - cm,
                         control_calls=cc, candidate_calls=dc))
    rows.sort(key=lambda r: -abs(r["delta_ms"]))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args(argv)
    control, candidate = (json.loads(p.read_text()) for p in (args.control, args.candidate))
    if control["steps"] != candidate["steps"] or control["microbatches"] != candidate["microbatches"]:
        raise SystemExit(f"windows differ: {control['steps']} x{control['microbatches']} vs "
                         f"{candidate['steps']} x{candidate['microbatches']}")
    rows = compare(control, candidate)
    n = control["microbatches"]
    k_c = sum(r["control_ms"] for r in rows); k_d = sum(r["candidate_ms"] for r in rows)
    w_c, w_d = control["wall_ms"] / n, candidate["wall_ms"] / n
    print(f"PROFILE_COMPARE steps={control['steps'][0]}:{control['steps'][1]} microbatches={n} "
          f"control={control['chorus']} candidate={candidate['chorus']}")
    print(f"kernel ms/microbatch: control {k_c:.3f}, candidate {k_d:.3f}, delta {k_d - k_c:+.3f}")
    print(f"wall ms/microbatch:   control {w_c:.3f}, candidate {w_d:.3f}, delta {w_d - w_c:+.3f}")
    for kind in ("new", "gone", "both"):
        part = [r for r in rows if r["kind"] == kind]
        print(f"{kind:>4}: {len(part)} kernel groups, delta {sum(r['delta_ms'] for r in part):+.3f} ms/microbatch")
    print(f"\n| Kernel group | Kind | Control ms/mb | Candidate ms/mb | Delta ms/mb | Calls/mb control -> candidate |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in rows[:args.top]:
        name = r["name"] if len(r["name"]) <= 90 else r["name"][:87] + "..."
        print(f"| {name} | {r['kind']} | {r['control_ms']:.4f} | {r['candidate_ms']:.4f} | {r['delta_ms']:+.4f} | "
              f"{r['control_calls']:.1f} -> {r['candidate_calls']:.1f} |")


if __name__ == "__main__":
    main()
