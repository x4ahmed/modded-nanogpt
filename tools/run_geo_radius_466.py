"""Paired RTX 5090 runs of Geo's asymmetric radial gains on the #466 port (docs/geo-radius-466.md): per seed a fresh
#466 control (rtx466) and both variants (balanced, reverse: RTX_GEO_RADIUS) in the same allocation. The arm order
rotates with the seed (seed % 3), so each arm takes every position.

    python -u tools/run_geo_radius_466.py --seeds 1400 1401 1402 1403 1404

Each arm is one run_rtx.sh process. A run is accepted only with the #464 cadence line, #466's GEO run line for the
1,463-step schedule with the arm's step-64 gains, the final validation, one SCREEN_RESULT and its result file, and
(variants) the GEO_RADIUS line; the control must have none. Per seed: logs/pairs/georadius466-<UTC>-<pid>/seed-<seed>.json
and one PAIR_COMPLETE line per variant.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# Use run_rtx.sh's frozen defaults even in a shell used for other screens.
OVERRIDES = """TRAIN_SEED NUM_SCHEDULED_ITERATIONS THREE_MAP_BANKS TAPER_BATCH_UNITS MLP_TANGENT_GAIN
PR416_PARALLEL_RANK PR416_PARALLEL_RELU PR416_FACTOR_LR SPEC_LARGE SPEC_SMALL FILTER_POWER FILTER_BANKS
SPECTRUM_SOURCE POLAR_MODE MOE_MARGIN_OVERRIDE""".split()
CONTROL = "rtx466"
ARMS = {CONTROL: None, "balanced": (0.1875, 0.375), "reverse": (0.3125, 0.125)}  # label -> (up, down) radial gains
STEPS, TOKENS = 1463, 401342464


def arm_order(seed):
    arms = list(ARMS)
    shift = seed % len(arms)
    return arms[shift:] + arms[:shift]


def read_result(out, arm, seed):
    label = f"{arm}_s{seed}"
    log = (out / "console.txt").read_text(encoding="utf-8")
    lines = re.findall(r"^SCREEN_RESULT (.+)$", log, re.M)
    if len(lines) != 1 or "MULTIRATE run (PR #464 cadence)" not in log or f"step:{STEPS}/{STEPS} val_loss:" not in log:
        raise ValueError(f"{label}: missing #464 cadence, final validation or single result")
    up, down = ARMS[arm] or (0.25, 0.25)
    geo = re.findall(r"^GEO run \(#466\) .+$", log, re.M)
    if len(geo) != 1 or f"step 64 {[up, 0.7, down, 0.7]} " not in geo[0] or not geo[0].endswith(f"steps {STEPS}"):
        raise ValueError(f"{label}: missing or wrong GEO run line")
    radius = re.findall(r"^GEO_RADIUS .+$", log, re.M)
    if ARMS[arm]:
        if len(radius) != 1 or not radius[0].startswith(f"GEO_RADIUS run {arm} up={up} down={down} "):
            raise ValueError(f"{label}: missing GEO_RADIUS proof")
    elif radius:
        raise ValueError(f"{label}: radial variant enabled on control")
    result = json.loads(lines[0])
    if (result != json.loads((out / f"{label}.json").read_text(encoding="utf-8"))
            or result["label"] != label or result["seed"] != seed or result["steps"] != STEPS
            or result["tokens"] != TOKENS or result["env"]["gains"] != [0.25, 1]
            or not all(math.isfinite(result[k]) and result[k] > 0 for k in ("ms", "nll"))):
        raise ValueError(f"{label}: invalid or mismatched run")
    return result


def run_seed(folder, seed):
    order = arm_order(seed)
    base_env = {k: v for k, v in os.environ.items()
                if not k.startswith(("RTX_", "SCREEN_", "TRACK1_", "SPEEDRUN_")) and k not in OVERRIDES}
    base_env.setdefault("DATA_PATH", str(Path.home() / "speed-run" / "modded-nanogpt"))
    results = {}
    for arm in order:
        out = folder / f"seed-{seed}" / arm
        out.mkdir(parents=True, exist_ok=False)
        # A fresh environment per arm: nothing of one arm's knobs reaches the next.
        env = dict(base_env, RTX_SEEDS=str(seed), RTX_LABEL=arm, TRACK1_OUTPUT_DIR=str(out))
        if ARMS[arm]:
            env["RTX_GEO_RADIUS"] = arm
        print(f"PAIR_START seed={seed} arm={arm} out={out}", flush=True)
        subprocess.run(["bash", "run_rtx.sh"], cwd=ROOT, env=env, check=True)
        results[arm] = read_result(out, arm, seed)
    base = results[CONTROL]
    deltas = {arm: dict(loss_delta=results[arm]["nll"] - base["nll"],
                        time_change_percent=100 * (results[arm]["ms"] / base["ms"] - 1))
              for arm, gains in ARMS.items() if gains}
    with (folder / f"seed-{seed}.json").open("x", encoding="utf-8") as file:
        json.dump(dict(seed=seed, order=order, runs=results, deltas=deltas), file, indent=2)
    for arm, d in deltas.items():
        print(f"PAIR_COMPLETE seed={seed} arm={arm} loss_delta={d['loss_delta']:+.6f} "
              f"time_change_percent={d['time_change_percent']:+.3f} dir={folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1400])
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative seeds.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = ROOT / "logs" / "pairs" / f"georadius466-{stamp}-{os.getpid()}"
    folder.mkdir(parents=True, exist_ok=False)
    for seed in args.seeds:
        run_seed(folder, seed)


if __name__ == "__main__":
    main()
