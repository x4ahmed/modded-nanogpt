"""Paired RTX 5090 runs of nested stage-2 sampling (docs/nested-464.md): per seed a fresh #464 control (pr464) and
the candidate (nested464, RTX_NESTED=1) in the same allocation, order alternating by seed parity.

    python -u tools/run_nested_464.py --seeds 1400 1401 1402 1403 1404

Each arm is one run_rtx.sh process. A run is accepted only with the #464 cadence line, the final validation, one
SCREEN_RESULT and its result file, and (candidate) the three NESTED proof lines; the control must have none.
Per seed: logs/pairs/nested464-<UTC>-<pid>/seed-<seed>.json and a PAIR_COMPLETE line.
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


def read_result(out, arm, seed):
    label = f"{arm}_s{seed}"
    log = (out / "console.txt").read_text(encoding="utf-8")
    lines = re.findall(r"^SCREEN_RESULT (.+)$", log, re.M)
    if len(lines) != 1 or "MULTIRATE run (PR #464 cadence)" not in log or "step:1495/1495 val_loss:" not in log:
        raise ValueError(f"{label}: missing #464 cadence, final validation or single result")
    proofs = re.findall(r"^NESTED .+$", log, re.M)
    if arm == "nested464":
        if (len(proofs) != 3 or proofs[0] != "NESTED run parent=14336 width=8192 steps=883-1253 lut=pass"
                or not re.fullmatch(r"NESTED warmup chunks=[1-9]\d*", proofs[1])
                or not re.fullmatch(r"NESTED complete chunks=5936 grown=\d+", proofs[2])):
            raise ValueError(f"{label}: missing nested proof")
    elif proofs:
        raise ValueError(f"{label}: nested sampling enabled on control")
    result = json.loads(lines[0])
    if (result != json.loads((out / f"{label}.json").read_text(encoding="utf-8"))
            or result["label"] != label or result["seed"] != seed or result["steps"] != 1495
            or result["tokens"] != 409993216 or result["env"]["gains"] != [0.25, 1]
            or not all(math.isfinite(result[k]) and result[k] > 0 for k in ("ms", "nll"))):
        raise ValueError(f"{label}: invalid or mismatched run")
    return result


def run_pair(folder, seed):
    order = ["pr464", "nested464"]
    if seed % 2:
        order.reverse()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("RTX_", "SCREEN_", "TRACK1_", "SPEEDRUN_")) and k not in OVERRIDES}
    env.setdefault("DATA_PATH", str(Path.home() / "speed-run" / "modded-nanogpt"))
    results = {}
    for arm in order:
        out = folder / f"seed-{seed}" / arm
        out.mkdir(parents=True, exist_ok=False)
        env.update(RTX_NESTED=str(int(arm == "nested464")), RTX_SEEDS=str(seed),
                   RTX_LABEL=arm, TRACK1_OUTPUT_DIR=str(out))
        print(f"PAIR_START seed={seed} arm={arm} out={out}", flush=True)
        subprocess.run(["bash", "run_rtx.sh"], cwd=ROOT, env=env.copy(), check=True)
        results[arm] = read_result(out, arm, seed)
    base, candidate = results["pr464"], results["nested464"]
    loss_delta = candidate["nll"] - base["nll"]
    time_pct = 100 * (candidate["ms"] / base["ms"] - 1)
    summary = dict(seed=seed, order=order, runs=results, loss_delta=loss_delta, time_change_percent=time_pct)
    with (folder / f"seed-{seed}.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"PAIR_COMPLETE seed={seed} loss_delta={loss_delta:+.6f} time_change_percent={time_pct:+.3f} "
          f"dir={folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1400])
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative seeds.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = ROOT / "logs" / "pairs" / f"nested464-{stamp}-{os.getpid()}"
    folder.mkdir(parents=True, exist_ok=False)
    for seed in args.seeds:
        run_pair(folder, seed)


if __name__ == "__main__":
    main()
