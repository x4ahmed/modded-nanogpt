"""The two pools of Chorus lean against PR #461, in #461's own protocol (its runner.py, derived from #459/#453).

    python records/track_1_short/2026-12-30_ChorusL8On461/runner.py <work> poolA
    python records/track_1_short/2026-12-30_ChorusL8On461/runner.py <work> poolB --scheduled <N>

<work> holds base/ (#461 at 6a5a4e7) and cand/ (this branch), built by node.sh. Each block is one process (`sh run.sh`
in that tree) that trains 8 seeds in a row (SCREEN_SETTINGS trials; #461's sampled-head counter carries across
seeds, so both arms keep the same block layout). ABBA order:
    poolA: base 1400-1407, cand 1400-1407, cand 1408-1415, base 1408-1415; both at NUM_SCHEDULED_ITERATIONS=1455
    poolB: base 1416-1423, cand 1416-1423, cand 1424-1431, base 1424-1431; cand at <N> (the cut), base at 1455
Every run counts. Blocks land in <work>/<pool>/block<k>/ (stdout, the log, one JSON per trial); a block whose `exit`
file says 0 is kept and skipped on a rerun, so a stopped pool resumes. runs.csv collects every trial.
Each block's log is checked for the arm's proof lines: cand prints `CHORUS mode=lean layers=8 heads=4
params=131120` once and `CHORUS_CHECK learned=1 mode=lean layers=8` once per seed; base prints neither.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

BASE_SCHEDULED = 1455
EXTRA_STEPS = 40            # 20 growth + 20 extension: 1455 -> 1495 steps
FULL_TOKENS = 409993216     # #461's tokens at 1495 steps
PROOF = "CHORUS mode=lean layers=8 heads=4 params=131120"
CHECK = "CHORUS_CHECK learned=1 mode=lean layers=8"
SERIES = "ps3_64_512w_merged"
# #461's track1_env.sh: run.sh must supply its own hyperparameters, whatever this shell carries. CHORUS too: the
# cand tree runs its default (lean), the base tree has no such knob.
UNSET = ("TRAIN_SEED NUM_SCHEDULED_ITERATIONS THREE_MAP_BANKS TAPER_BATCH_UNITS MLP_TANGENT_GAIN PR416_PARALLEL_RANK "
         "PR416_PARALLEL_RELU PR416_FACTOR_LR SPEC_LARGE SPEC_SMALL FILTER_POWER FILTER_BANKS SPECTRUM_SOURCE POLAR_MODE "
         "MOE_MARGIN_OVERRIDE MLP_MARGIN_OVERRIDE SCREEN_SERIES SCREEN_SETTINGS TRACK1_OUTPUT_DIR SPEC_RECORD EXACT_LEVERS "
         "EVEN_ANVIL_LR ODD_ANVIL_LR SPEEDRUN_GLOBAL_LR SPEEDRUN_ADAM_LR SPEEDRUN_NGRAM_LR SPEEDRUN_COMPONENT_RATES "
         "SPEEDRUN_LR_GROUP SPEEDRUN_GROUP_GAIN PYTHONOPTIMIZE CHORUS").split()


def plan(pool):
    first = {"poolA": 1400, "poolB": 1416}[pool]
    a, b = list(range(first, first + 8)), list(range(first + 8, first + 16))
    return [("base", a), ("cand", a), ("cand", b), ("base", b)]


def code_hash(root):
    files = [root / "run.sh", root / "train_gpt.py", *sorted((root / "track_1_short").rglob("*.py")),
             *sorted((root / "track_1_short").rglob("*.npy"))]
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def gpus():
    return subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,power.limit",
                                    "--format=csv,noheader"], text=True)


def check_proof(arm, log_text, seeds):
    lines = log_text.splitlines()
    proof, checks = lines.count(PROOF), lines.count(CHECK)
    if arm == "cand":
        assert proof == 1 and checks == len(seeds), f"cand log: {proof} proof and {checks} check lines for {len(seeds)} seeds"
    else:
        assert not any(l.startswith("CHORUS") for l in lines), "a Chorus line in the #461 log"


def done(out, steps=None):
    """A finished block (at this step count, when given): kept on a rerun."""
    ok = (out / "exit").exists() and (out / "exit").read_text().strip() == "0"
    return ok and (steps is None or (out / "steps").read_text().strip() == str(steps))


def run_block(work, pool, k, arm, seeds, scheduled, dry):
    src, out = work / arm, work / pool / f"block{k}"
    steps = scheduled + EXTRA_STEPS
    if done(out, steps):
        print(time.strftime("%H:%M:%S"), "KEEP", pool, k, arm, seeds[0], "..", seeds[-1], flush=True)
        return
    if out.exists():
        shutil.rmtree(out)          # a block stopped part-way runs again whole (same process boundaries)
    settings = [dict(name=f"{arm}_s{s}", gains=[0.25, 1], seed=s) for s in seeds]
    env = {k_: v for k_, v in os.environ.items() if k_ not in UNSET} | dict(
        TRAIN_SEED=str(seeds[0]), NUM_SCHEDULED_ITERATIONS=str(scheduled), SCREEN_SETTINGS=json.dumps(settings),
        SCREEN_SERIES=SERIES, NPROC_PER_NODE="8", TRACK1_OUTPUT_DIR=str(out))
    print(time.strftime("%H:%M:%S"), "BEGIN", pool, k, arm, f"seeds {seeds[0]}..{seeds[-1]}", f"scheduled {scheduled}",
          flush=True)
    if dry:
        return
    out.mkdir(parents=True)
    logs = src / "logs"
    old = set(logs.glob("*.txt"))
    with (out / "stdout.txt").open("xb") as console:
        rc = subprocess.call(["sh", "run.sh"], cwd=src, env=env, stdin=subprocess.DEVNULL, stdout=console,
                             stderr=subprocess.STDOUT)
    new = sorted(set(logs.glob("*.txt")) - old)
    for log in new:
        shutil.copy(log, out / log.name)
    if rc:
        raise SystemExit(f"block {k} ({arm}) exited {rc}: see {out / 'stdout.txt'}")
    assert len(new) == 1, f"block {k}: {len(new)} new logs"
    check_proof(arm, new[0].read_text(errors="replace"), seeds)
    for trial in settings:
        r = json.loads((out / (trial["name"] + ".json")).read_text())
        assert (r["label"], r["seed"], r["source"], r["steps"], r["env"], r["series"]) == (
            trial["name"], trial["seed"], arm, steps, trial, SERIES), r
        if scheduled == BASE_SCHEDULED:
            assert r["tokens"] == FULL_TOKENS, r     # #461's runner asserts the same
        assert math.isfinite(r["nll"]) and r["ms"] > 0
    (out / "steps").write_text(f"{steps}\n")
    (out / "exit").write_text("0\n")
    print(time.strftime("%H:%M:%S"), "END", pool, k, arm, flush=True)


def collect(work, pool):
    rows = []
    for k, (arm, seeds) in enumerate(plan(pool), 1):
        out = work / pool / f"block{k}"
        if not done(out):
            continue
        for s in seeds:
            r = json.loads((out / f"{arm}_s{s}.json").read_text())
            rows.append([pool, k, arm, s, r["steps"], r["tokens"], r["ms"], repr(r["nll"])])
    with (work / pool / "runs.csv").open("w") as sheet:
        writer = csv.writer(sheet, lineterminator="\n")
        writer.writerow("pool block arm seed steps tokens ms nll".split())
        writer.writerows(rows)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("pool", choices=("poolA", "poolB"))
    ap.add_argument("--scheduled", type=int, default=BASE_SCHEDULED, help="poolB: the cut arm's NUM_SCHEDULED_ITERATIONS")
    ap.add_argument("--dry-run", action="store_true", help="print the blocks only")
    args = ap.parse_args(argv)
    work = args.work.resolve()
    if args.pool == "poolA" and args.scheduled != BASE_SCHEDULED:
        raise SystemExit("poolA runs both arms at 1455")
    if args.pool == "poolB" and not (1300 <= args.scheduled < BASE_SCHEDULED and (BASE_SCHEDULED - args.scheduled) % 4 == 0):
        raise SystemExit("poolB: --scheduled must be below 1455 by a multiple of 4 (the schedule's mod-4 parity) and >= 1300")
    if not args.dry_run:
        machine = gpus()
        assert len(machine.splitlines()) == 8 and all("H100" in l for l in machine.splitlines()), machine
        (work / args.pool).mkdir(parents=True, exist_ok=True)
        manifest = work / args.pool / f"manifest-{time.strftime('%Y%m%dT%H%M%S')}.json"
        manifest.write_text(json.dumps({"gpu": machine, "scheduled": args.scheduled, "blocks": plan(args.pool),
                                        "code": {a: code_hash(work / a) for a in ("base", "cand")}}, indent=2))
    for k, (arm, seeds) in enumerate(plan(args.pool), 1):
        scheduled = args.scheduled if arm == "cand" else BASE_SCHEDULED
        run_block(work, args.pool, k, arm, seeds, scheduled, args.dry_run)
        if not args.dry_run:
            collect(work, args.pool)
    if not args.dry_run:
        (work / args.pool / "complete").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")


if __name__ == "__main__":
    main()
