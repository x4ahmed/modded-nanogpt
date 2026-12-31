"""Results of the one-seed idea pool on the #464 port (tools/run_ideas_464.sh: ideas 2, 1, A), against pr464_s<seed>.

    python tools/ideas_464_results.py [--seed 1400] [dirs ...]
Reads every SCREEN_RESULT line in <dir>/logs/rtx461-*/console.txt; the default dirs are the four worktrees.
Bars: GO by loss at <= -0.003; GO by speed at <= +0.001 and >= 1% faster; borderline gets a 2nd seed.
"""
import argparse
import glob
import json
import os

HOME = os.path.expanduser("~/speed-run")
DIRS = [f"{HOME}/modded-nanogpt-multirate-461", f"{HOME}/modded-nanogpt-tst-464", f"{HOME}/modded-nanogpt-qk-damp-464",
        f"{HOME}/modded-nanogpt-freeze-464"]
BASE_461 = {1400: 3.299039}  # #461 local baseline seed 1400 (7170b28), for reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1400)
    ap.add_argument("dirs", nargs="*", default=DIRS)
    args = ap.parse_args()
    rows = {}
    for d in args.dirs:
        for path in sorted(glob.glob(os.path.join(d, "logs", "rtx461-*", "console.txt"))):
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("SCREEN_RESULT "):
                        r = json.loads(line[len("SCREEN_RESULT "):])
                        if r["seed"] == args.seed:
                            rows[r["label"]] = r  # a rerun replaces an earlier one (files sort by time stamp)
    base = rows.get(f"pr464_s{args.seed}")
    if base is None:
        print(f"no pr464_s{args.seed} result yet; found: {sorted(rows)}")
        return
    print(f"baseline pr464_s{args.seed}: loss {base['nll']:.6f}, {base['ms'] / 1000:.1f} s"
          + (f"  (#461 port s{args.seed}: {BASE_461[args.seed]:.6f}, "
             f"#464 change {base['nll'] - BASE_461[args.seed]:+.6f})" if args.seed in BASE_461 else ""))
    print(f"{'run':28s} {'loss':>9s} {'change':>10s} {'time s':>8s} {'time %':>8s}  verdict")
    others = [r for k, r in rows.items() if k != base["label"] and not k.startswith(("pr464", "base"))]
    for r in sorted(others, key=lambda r: r["nll"]):
        d = r["nll"] - base["nll"]
        t = 100 * (r["ms"] - base["ms"]) / base["ms"]
        if d <= -0.003:
            verdict = "GO by loss: 5 seeds (check time)"
        elif d <= 0.001 and t <= -1.0:
            verdict = "GO by speed: 5 seeds"       # same loss, >= 1% faster (idea A, idea 2 same-tokens)
        elif d <= -0.002 or (d <= 0.003 and t <= -1.0):
            verdict = "borderline: 2nd seed"
        else:
            verdict = "kill"
        print(f"{r['label']:28s} {r['nll']:9.6f} {d:+10.6f} {r['ms'] / 1000:8.1f} {t:+7.2f}%  {verdict}")
    print(f"{len(others)} runs. Time is one run each, same session: drift up to ~15 s.")


if __name__ == "__main__":
    main()
