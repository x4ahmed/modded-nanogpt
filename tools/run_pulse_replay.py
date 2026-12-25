"""One allocated RTX 5090. No checkout switches, benchmark times or W&B uploads."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
BASE = "f369135afcb9e1f794864d23b57ec15376379075"
SEEDS = (1003, 1004)
TIMING_SEEDS = (1005, 1006)
WINDOW_STARTS = (361, 518, 609)
TREATMENTS = ("dip", "deep", "boost")
RATES = dict(control_a=1., control_b=1., dip=.9, deep=.75, boost=1.1)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def settings(seed):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RTX_") and
           k not in ("NUM_SCHEDULED_ITERATIONS", "EXACT_LEVERS")}
    env.update(TRAIN_SEED=str(seed), PORTABLE="1", RTX_WANDB_UPLOAD="0",
               RTX_MICROBATCH_TOKENS="16384", RTX_NGRAM_DIVISOR="32", RTX_WARMUP_MICROBATCHES="2",
               RTX_MIN_HEADROOM_GIB="1.5", RTX_EVAL_CE_SLAB_ROWS="4096", RTX_VAL_SEQ_LEN="65536")
    return env


def compare(row, horizon, start=0):
    means = {k: mean(arm["loss"][start:horizon]) for k, arm in row["arms"].items()}
    a, b = means["control_a"], means["control_b"]
    return dict(control_gap=abs(a-b), **{k: means[k]-(a+b)/2 for k in TREATMENTS if k in means})


def validate(row, seed, timing=False):
    t = row["t"]
    n = 2 if t == 4 else 16
    arms = row["arms"]
    require(row["seed"] == seed and math.isfinite(row["trigger_loss"]), "Invalid seed or trigger loss")
    expected = {"control_a", "control_b", "deep"} if timing else set(RATES)
    require(set(arms) == expected, "Incomplete intervention set")
    require(row["fixed"] == (not timing and t == 386), "Fixed timing mismatch")
    if timing:
        kind = "smoke" if t == 4 else "reversal" if row["reversal"] else "outside"
        require(row["condition"] == kind and (t != 4 or not row["reversal"]), "Incorrect timing condition")
        if kind == "outside":
            h = row["history"]
            require(len(h) == 4 and all(x[2] == 1 for x in h) and mean(x[0] for x in h) >= -.6,
                    "Comparison checkpoint has a strong reversal")
    if row["reversal"]:
        h = row["history"]
        require(len(h) == 4 and all(x[2] == 1 for x in h) and mean(x[0] for x in h) < -.8
                and mean(x[1] for x in h) > .55, "Invalid trigger")
    for mode, a in arms.items():
        require(len(a["loss"]) == len(a["signals"]) == len(a["cursor"]) == n and
                all(map(math.isfinite, a["loss"])), "Missing or non-finite observations")
        require(a["cursor"] == arms["control_a"]["cursor"] and a["base"] == arms["control_a"]["base"],
                "Unmatched sampler or base rates")
        require(len(a["base"]) == len(a["applied"]) == n+1, "Incomplete rate trace")
        for i, (lr, applied) in enumerate(zip(a["base"], a["applied"])):
            require(math.isfinite(lr) and lr > 0 and math.isclose(applied, lr*(RATES[mode] if i<2 else 1.),
                    rel_tol=2e-7), "Incorrect effective LR")
    if t != 4:
        row["deltas"] = {str(h): compare(row, h) for h in (4, 8, 16)}
        label = "both" if row["fixed"] and row["reversal"] else "fixed" if row["fixed"] else "reversal"
        if timing:
            row["deltas"]["9-16"] = compare(row, 16, 8)
            label = row["condition"]
        print(f"REPLAY_RESULT seed={seed} t={t} kind={label} next8 "
              + " ".join(f"{k}={v:+.7f}" for k, v in row["deltas"]["8"].items()), flush=True)


def timing_pairs(rows, seed):
    pairs = {first: {} for first in WINDOW_STARTS}
    for row in rows[1:]:
        t, kind = row["t"], row["condition"]
        first = next((f for f in WINDOW_STARTS if f+3 <= t <= f+48), None)
        require(first is not None, "Checkpoint outside pilot windows")
        pair = pairs[first]
        require(kind not in pair, "Duplicate condition")
        if pair:
            distance = t-next(iter(pair.values()))
            require(distance >= 20 and distance % 4 == 0, "Overlapping or unmatched follow-ups")
        elif t < first+11:
            require((kind == "reversal") == bool(seed % 2), "Wrong first condition")
        pair[kind] = t
    return list(pairs.values())


def run_seed(seed, folder, commit, timing=False):
    env = settings(seed)
    env["RTX_PULSE_REPLAY"] = "timing" if timing else "1"
    command = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
               "--nproc_per_node=1", "train_gpt_rtx.py"]
    rows, markers = [], []
    with (folder / f"seed-{seed}.txt").open("x") as log, subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            errors="replace") as job:
        for line in job.stdout:
            log.write(line)
            if line.startswith("REPLAY_DATA "):
                rows.append(json.loads(line.removeprefix("REPLAY_DATA ")))
                log.flush()
            else:
                print(line, end="", flush=True)
                if line.startswith(("RTX_PULSE_REPLAY ", "REPLAY_DONE ", "REPLAY_SMOKE ", "RTX_MOE ")):
                    markers.append(line.strip())
        require(job.wait() == 0, f"Replay failed on seed {seed}, see {log.name}")
    times = [r["t"] for r in rows]
    require(times and times == sorted(set(times)) and times[0] == 4, "Missing or duplicate checkpoint")
    for row in rows:
        validate(row, seed, timing)
    if timing:
        starts = timing_pairs(rows, seed)
        slots = ",".join(f"{p.get('reversal',0)}/{p.get('outside',0)}" for p in starts)
        done = f"REPLAY_DONE seed={seed} pairs={slots} mode=timing"
    else:
        starts = []
        for first in WINDOW_STARTS:
            hits = [r["t"] for r in rows if r["reversal"] and first+3 <= r["t"] <= first+48]
            require(len(hits) <= 1, "Multiple triggers in a window")
            starts.append(hits[0] if hits else 0)
        require(set(times) == {4, 386, *filter(bool, starts)} and
                sum(r["reversal"] for r in rows) == sum(map(bool, starts)), "Unexpected checkpoint")
        done = f"REPLAY_DONE seed={seed} starts={','.join(map(str,starts))} fixed=386"
    suffix = " mode=timing scale=0.75" if timing else ""
    require(markers == ["RTX_MOE pr=422 experts=8 hidden=1024 topk=1",
                        f"RTX_PULSE_REPLAY seed={seed} layer=10 matrix=6 duration=2 horizon=16 validation=off{suffix}",
                        f"REPLAY_SMOKE seed={seed} restore=exact rates=pass",
                        done],
            f"Missing or inconsistent training confirmation {markers}")
    report = dict(seed=seed, commit=commit, baseline=BASE, starts=starts, checkpoints=rows,
                  settings={k:v for k,v in env.items() if k.startswith("RTX_") or k=="TRAIN_SEED"})
    (folder / f"seed-{seed}.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    return report


def summarize(reports):
    results = {}
    for kind in ("reversal", "fixed"):
        groups = [[x for x in r["checkpoints"] if x[kind]] for r in reports]
        # Equal seed weights. Events within a trajectory are correlated.
        if not all(groups):
            print(f"REPLAY_SUMMARY kind={kind} inconclusive=missing_seed")
            results[kind] = None
            continue
        results[kind] = {}
        for h in ("4", "8", "16"):
            by_seed = [{k:mean(x["deltas"][h][k] for x in g) for k in ("control_gap", *TREATMENTS)}
                       for g in groups]
            avg = {k:mean(r[k] for r in by_seed) for k in by_seed[0]}
            results[kind][h] = dict(by_seed=by_seed, means=avg)
            print(f"REPLAY_SUMMARY kind={kind} events={sum(map(len,groups))} next={h} "
                  + " ".join(f"{k}={v:+.7f}" for k,v in avg.items()), flush=True)
    return results


def timing_summary(reports):
    """Compare two within-checkpoint changes. Keep unpaired observations only in the raw reports."""
    groups = []
    for r in reports:
        data = {x["t"]: x["deltas"] for x in r["checkpoints"] if x["t"] != 4}
        group = []
        for first, starts in zip(WINDOW_STARTS, r["starts"], strict=True):
            if len(starts) != 2:
                print(f"TIMING_MISS seed={r['seed']} window={first} starts={starts}", flush=True)
                continue
            a, b = data[starts["reversal"]], data[starts["outside"]]
            group.append((a,b))
            print(f"TIMING_PAIR seed={r['seed']} window={first} reversal={starts['reversal']} "
                  f"outside={starts['outside']} next8_diff={a['8']['deep']-b['8']['deep']:+.7f}", flush=True)
        groups.append(group)
    counts = [len(g) for g in groups]
    result = dict(seeds=[r["seed"] for r in reports], pair_counts=counts)
    if not all(counts):
        print(f"TIMING_SUMMARY pairs={counts} inconclusive=missing_seed", flush=True)
        return result
    for h in ("4","8","9-16","16"):
        by_seed = []
        for group in groups:
            rev = mean(a[h]["deep"] for a,b in group)
            out = mean(b[h]["deep"] for a,b in group)
            by_seed.append(dict(reversal=rev, outside=out, difference=rev-out,
                                reversal_gap=mean(a[h]["control_gap"] for a,b in group),
                                outside_gap=mean(b[h]["control_gap"] for a,b in group)))
        avg = {k:mean(d[k] for d in by_seed) for k in by_seed[0]}
        result[h] = dict(by_seed=by_seed, means=avg)
        print(f"TIMING_SUMMARY pairs={sum(counts)} batches={h} "
              + " ".join(f"{k}={v:+.7f}" for k,v in avg.items()), flush=True)
    return result


def main(timing=False):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    require(git("branch", "--show-current") == "experiment/pulse-replay" and not git("status", "--porcelain"),
            "Run on clean experiment/pulse-replay checkout")
    commit = git("rev-parse", "HEAD")
    require(git("merge-base", "HEAD", BASE) == BASE and commit != BASE, "Wrong #422 ancestry")
    seeds = TIMING_SEEDS if timing else SEEDS
    prefix = "pulse-timing-" if timing else "pulse-replay-"
    folder = ROOT / "logs" / (prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True, exist_ok=False)
    print(f"REPLAY_BATCH folder={folder} commit={commit} base={BASE}", flush=True)
    subprocess.run([sys.executable, "-u", "tests/check_rtx5090.py", "--seed", str(seeds[0])],
                   cwd=ROOT, env=settings(seeds[0]), check=True)
    reports = []
    for seed in seeds:
        require(git("rev-parse", "HEAD") == commit and not git("status", "--porcelain"), "Checkout changed")
        reports.append(run_seed(seed, folder, commit, timing))
    summary = timing_summary(reports) if timing else summarize(reports)
    (folder / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    bundle = folder.with_suffix(".zip")
    with ZipFile(bundle, "x", ZIP_DEFLATED) as out:
        for path in sorted(folder.glob("*.json")):
            out.write(path, path.name)
    print(f"REPLAY_BUNDLE {bundle}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", action="store_true", help="Compare 25%% LR reductions inside and outside reversal triggers.")
    main(parser.parse_args().timing)
