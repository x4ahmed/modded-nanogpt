"""Two fresh dense #422 trainings with matched validation interventions. No speed claims."""
import argparse
from datetime import datetime, timezone
import os
import json
import math
from statistics import mean

import run_pair as pair

BRANCH = "experiment/mod-mudd"
SEEDS = (999, 1000)


def parse(text, reference):
    lines = [line for line in text.splitlines() if line.startswith("MOD_PROBE ")]
    if len(lines) != 1:
        raise RuntimeError("Expected exactly one completed gate probe")
    row = {k: float(v) for k, v in (s.split("=") for s in lines[0].split()[1:])}
    if row["tokens"] != 10485760 or row["skipped"] != 2621440:
        raise RuntimeError("Unexpected validation length or skip budget")
    if not all(math.isfinite(v) for v in row.values()) or abs(row["dense"] - reference) > 1e-5:
        raise RuntimeError("Probe disagrees with official validation")
    for key, x, y in (("gated_delta", "gated", "dense"), ("random_delta", "random", "dense"),
                      ("advantage", "random", "gated")):
        if abs(row[key] - (row[x] - row[y])) > 2e-7:
            raise RuntimeError(f"Inconsistent probe result for {key}")
    return row


def main(pair_if_pass=False):
    pair.require_clean()
    commit = pair.git("rev-parse", "HEAD")
    if pair.git("branch", "--show-current") != BRANCH or pair.git(
            "merge-base", commit, pair.BASELINE_COMMIT) != pair.BASELINE_COMMIT:
        raise RuntimeError(f"Start on {BRANCH} descended from {pair.BASELINE_COMMIT}")
    folder = pair.ROOT / "logs" / "mod-probe" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    print(f"MOD_RUN {folder} commit={commit} base={pair.BASELINE_COMMIT}", flush=True)
    flags = {"RTX_MOD_MUDD": "probe"}
    if pair_if_pass:
        if pair.git("rev-parse", "origin/" + pair.BASELINE) != pair.BASELINE_COMMIT:
            raise RuntimeError("Unexpected origin control")
    pair.smoke(SEEDS[0], pair.run_env(SEEDS[0]) | flags)
    rows = []
    for seed in SEEDS:
        arm = pair.run_arm(BRANCH, commit, seed, pair.run_env(seed) | flags)
        text = (pair.ROOT / arm["console_log"]).read_text(errors="replace")
        row = parse(text, arm["final_val_loss"])
        rows.append(row)
        path = folder / f"seed-{seed}.json"
        path.write_text(json.dumps(dict(dense_run=arm, probe=row), indent=2) + "\n")
        print(f"MOD_RESULT seed={seed} gated_delta={row['gated_delta']:+.7f} "
              f"random_delta={row['random_delta']:+.7f} advantage={row['advantage']:+.7f} "
              f"forced_fraction={row['forced_fraction']:.4f} "
              f"skip_abs_mu={row['skip_abs_mu']:.6f} keep_abs_mu={row['keep_abs_mu']:.6f}", flush=True)
    cost = mean(row["gated_delta"] for row in rows)
    wins = sum(row["advantage"] > 0 for row in rows)
    separated = all(row["skip_abs_mu"] < row["keep_abs_mu"] for row in rows)
    passed = wins == len(rows) and cost <= 0.002 and separated
    (folder / "summary.json").write_text(json.dumps(dict(seeds=SEEDS, commit=commit, mean_gated_delta=cost,
                                                           wins=wins, separated=separated, passed=passed), indent=2)
                                         + "\n")
    print(f"MOD_SUMMARY seeds=999,1000 mean_gated_delta={cost:+.7f} "
          f"mean_random_delta={mean(r['random_delta'] for r in rows):+.7f} "
          f"beats_random={wins}/{len(rows)} separated={separated} screen={'PASS' if passed else 'MISS'}",
          flush=True)

    if passed and pair_if_pass:
        pair.require_clean()
        if pair.git("rev-parse", "HEAD") != commit or pair.git("branch", "--show-current") != BRANCH:
            raise RuntimeError("Experiment changed during probe")
        # Replace this process before the runner switches checkouts.
        os.chdir(pair.ROOT)
        os.execlp("bash", "bash", "tools/run_phase4_pair.sh")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-if-pass", action="store_true", help="Run two new #422/sparse pairs on PASS.")
    main(parser.parse_args().pair_if_pass)
