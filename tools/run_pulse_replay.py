"""One allocated RTX 5090. No checkout switches, benchmark times or W&B uploads."""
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


def compare(row, horizon):
    means = {k: mean(arm["loss"][:horizon]) for k, arm in row["arms"].items()}
    a, b = means["control_a"], means["control_b"]
    return dict(control_gap=abs(a-b), **{k: means[k]-(a+b)/2 for k in TREATMENTS})


def validate(row, seed):
    t = row["t"]
    n = 2 if t == 4 else 16
    arms = row["arms"]
    require(row["seed"] == seed and math.isfinite(row["trigger_loss"]), "Invalid seed or trigger loss")
    require(set(arms) == set(RATES), "Incomplete intervention set")
    require(row["fixed"] == (t == 386), "Fixed timing mismatch")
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
        print(f"REPLAY_RESULT seed={seed} t={t} kind={label} next8 "
              + " ".join(f"{k}={v:+.7f}" for k, v in row["deltas"]["8"].items()), flush=True)


def run_seed(seed, folder, commit):
    env = settings(seed)
    env["RTX_PULSE_REPLAY"] = "1"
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
    require(times and times == sorted(set(times)) and times[0] == 4 and 386 in times, "Missing or duplicate checkpoint")
    starts = []
    for first in (361, 518, 609):
        hits = [r["t"] for r in rows if r["reversal"] and first+3 <= r["t"] <= first+48]
        require(len(hits) <= 1, "Multiple triggers in a window")
        starts.append(hits[0] if hits else 0)
    require(set(times) == {4, 386, *filter(bool, starts)} and
            sum(r["reversal"] for r in rows) == sum(map(bool, starts)), "Unexpected checkpoint")
    require(markers == ["RTX_MOE pr=422 experts=8 hidden=1024 topk=1",
                        f"RTX_PULSE_REPLAY seed={seed} layer=10 matrix=6 duration=2 horizon=16 validation=off",
                        f"REPLAY_SMOKE seed={seed} restore=exact rates=pass",
                        f"REPLAY_DONE seed={seed} starts={','.join(map(str,starts))} fixed=386"],
            f"Missing or inconsistent training confirmation {markers}")
    for row in rows:
        validate(row, seed)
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


def main():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    require(git("branch", "--show-current") == "experiment/pulse-replay" and not git("status", "--porcelain"),
            "Run on clean experiment/pulse-replay checkout")
    commit = git("rev-parse", "HEAD")
    require(git("merge-base", "HEAD", BASE) == BASE and commit != BASE, "Wrong #422 ancestry")
    folder = ROOT / "logs" / ("pulse-replay-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True, exist_ok=False)
    print(f"REPLAY_BATCH folder={folder} commit={commit} base={BASE}", flush=True)
    subprocess.run([sys.executable, "-u", "tests/check_rtx5090.py", "--seed", str(SEEDS[0])],
                   cwd=ROOT, env=settings(SEEDS[0]), check=True)
    reports = []
    for seed in SEEDS:
        require(git("rev-parse", "HEAD") == commit and not git("status", "--porcelain"), "Checkout changed")
        reports.append(run_seed(seed, folder, commit))
    summary = summarize(reports)
    (folder / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    bundle = folder.with_suffix(".zip")
    with ZipFile(bundle, "x", ZIP_DEFLATED) as out:
        for path in sorted(folder.glob("*.json")):
            out.write(path, path.name)
    print(f"REPLAY_BUNDLE {bundle}", flush=True)


if __name__ == "__main__":
    main()
