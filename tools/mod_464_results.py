"""Results of the MoD batch on the #464 port (tools/run_mod_464.sh), with the verdicts pre-registered in docs/mod-464.md.

    python tools/mod_464_results.py [--dir .]
Reads every SCREEN_RESULT line in <dir>/logs/rtx461-mod-*/console.txt. Per seed, each MoD arm is compared with the mean
of that seed's mod-off runs in the same batch (loss and time), then priced on 8xH100:
  H100 time change  = 0.62 x port time change (the one port-to-H100 transfer we have, PR #403) x 24.937 s (#464)
  H100 loss price   = 93 ms per millinat (#461: what a step cut buys)
  net               = time change + 93 ms x loss change in millinats; negative pays
Verdicts: net <= -0.3 s GO (5 seeds, 1400-1404); -0.3 < net <= 0 borderline (2nd seed); net > 0 kill.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict
from statistics import mean

RECORD_S = 24.937          # #464 on 8xH100
TRANSFER = 0.62            # port -> 8xH100 time-saving ratio (PR #403)
MS_PER_MNAT = 93.0         # #461: 1 mnat buys ~93 ms
GO_S, KILL_S = -0.3, 0.0
PR464_LOCAL = (3.298781, 0.000937)  # the #464 port's 5-seed baseline (seeds 1400-1404), for the off-run sanity line


def read(directory):
    runs = defaultdict(list)   # (label, seed) -> [result]
    diags = {}
    for path in sorted(glob.glob(os.path.join(directory, "logs", "rtx461-mod-*", "console.txt"))):
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        for line in text.splitlines():
            if line.startswith("SCREEN_RESULT "):
                r = json.loads(line[len("SCREEN_RESULT "):])
                label = re.sub(r"_s\d+$", "", r["label"])
                runs[(label, r["seed"])].append(r)
                last = [d for d in text.splitlines() if "MOD_DIAG" in d]
                if last:
                    diags[(label, r["seed"])] = last[-1]
    return runs, diags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()
    runs, diags = read(args.dir)
    seeds = sorted({seed for _, seed in runs})
    if not seeds:
        print("no MoD batch results yet (logs/rtx461-mod-*/console.txt)")
        return
    for seed in seeds:
        offs = runs.get(("mod-off", seed), [])
        if not offs:
            print(f"seed {seed}: no mod-off run yet")
            continue
        off_nll, off_ms = mean(r["nll"] for r in offs), mean(r["ms"] for r in offs)
        listed = ", ".join("%.6f/%.1fs" % (r["nll"], r["ms"] / 1000) for r in offs)
        print(f"seed {seed}: mod-off x{len(offs)} loss {off_nll:.6f} time {off_ms / 1000:.1f} s (runs: {listed}; "
              f"#464 port 5-seed {PR464_LOCAL[0]:.6f} +/- {PR464_LOCAL[1]:.6f})")
        if len(offs) > 1:
            spread = 100 * (max(r["ms"] for r in offs) - min(r["ms"] for r in offs)) / off_ms
            print(f"  off-run time spread {spread:.2f}% (drift inside the batch); loss spread "
                  f"{1000 * (max(r['nll'] for r in offs) - min(r['nll'] for r in offs)):.2f} mnat")
        print(f"  {'arm':9s} {'loss':>9s} {'d mnat':>8s} {'time s':>8s} {'d time':>8s} {'H100 dt':>8s} "
              f"{'loss cost':>9s} {'net s':>7s}  verdict")
        for label in ("mod-k50", "mod-k25", "mod-alt25"):
            for r in runs.get((label, seed), []):
                d_mnat = 1000 * (r["nll"] - off_nll)
                d_pct = 100 * (r["ms"] - off_ms) / off_ms
                h100_dt = TRANSFER * d_pct / 100 * RECORD_S
                cost = MS_PER_MNAT * d_mnat / 1000
                net = h100_dt + cost
                verdict = ("GO: seeds 1401-1404" if net <= GO_S else
                           "borderline: 2nd seed" if net <= KILL_S else "kill")
                print(f"  {label:9s} {r['nll']:9.6f} {d_mnat:+8.2f} {r['ms'] / 1000:8.1f} {d_pct:+7.2f}% "
                      f"{h100_dt:+7.2f}s {cost:+8.2f}s {net:+6.2f}s  {verdict}")
                if (label, seed) in diags:
                    print(f"    {diags[(label, seed)].split('MOD_DIAG ')[-1][:240]}")
    print("Time: one run each in one batch; the port's time saving may not transfer at 0.62 (gather/scatter costs differ "
          "on H100 with CUDA graphs).")


if __name__ == "__main__":
    main()
