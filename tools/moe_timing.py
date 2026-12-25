"""Inspect matched RTX step windows from local pair reports. No GPU or network needed."""
import argparse
import json
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ("moe-16x768", "moe-16x768-fast", "moe-fused-shapes", "moe-16x768-anvil")
CURRENT = ("moe-8x1024-fusion", "moe-8x1024-anvil")
STAGES = [(0, 280, 8), (280, 595, 16), (595, 970, 24), (970, 1029, 20), (1029, 1049, 8)]
STEPS = [0, *range(25, 1026, 25), 1049]
TRAIN = re.compile(r"^step:(\d+)/1049 train_loss_per_token:\S+ train_time:(\d+)ms", re.M)
FINAL = re.compile(r"^final_val_loss=(\S+) training_time_ms=(\d+)", re.M)


def read_arm(arm):
    path = (ROOT / arm["console_log"]).resolve()
    if not path.is_relative_to((ROOT / "logs").resolve()):
        raise ValueError(f"unexpected log location {path}")
    text = path.read_text(errors="replace")
    # Fold the extra 1048 print into the last 24-update window.
    checkpoints = [(int(k), int(v)) for k, v in TRAIN.findall(text) if k != "1048"]
    finals = FINAL.findall(text)
    if [k for k, _ in checkpoints] != STEPS[1:] or len(finals) != 1:
        raise ValueError(f"missing or repeated checkpoints in {path.name}")
    loss, end = finals[0]
    if float(loss) != arm["final_val_loss"] or int(end) / 1000 != arm["training_seconds"]:
        raise ValueError(f"metrics disagree with {path.name}")
    times = dict([(0, 0), *checkpoints])
    if any(times[i] > times[j] for i, j in zip(STEPS, STEPS[1:])) or int(end) < times[1049]:
        raise ValueError(f"non-monotone times in {path.name}")
    return times, int(end)


def windows(b, c):
    for lo, hi in zip(STEPS, STEPS[1:]):
        n = sum(max(0, min(hi, end) - max(lo, start)) * mb for start, end, mb in STAGES)
        delta = (c[hi] - c[lo]) - (b[hi] - b[lo])
        yield lo + 1, hi, delta, n


def analyze(report, label, seed):
    if (report["label"] != label or report["seed"] != seed or report["status"] != "complete"
            or any(report[k]["seed"] != seed for k in ("baseline", "candidate"))
            or int(report["settings"]["RTX_MICROBATCH_TOKENS"]) != 16384):
        raise ValueError("unexpected seed, settings or status")
    b, bt = read_arm(report["baseline"])
    c, ct = read_arm(report["candidate"])
    rows = list(windows(b, c))
    final = (ct - c[1049]) - (bt - b[1049])
    if sum(r[2] for r in rows) + final != ct - bt or abs(report["seconds_delta"] * 1000 - (ct - bt)) > 0.51:
        raise ValueError("inconsistent time totals")
    lo, hi, largest, _ = max(rows, key=lambda x: abs(x[2]))
    faster = sum(delta < 0 for _, _, delta, _ in rows)
    per_mb = median(1000 * delta / n for _, _, delta, n in rows)
    per_step = median(1000 * delta / (j - i + 1) for i, j, delta, _ in rows)
    details = [f"MOE_WINDOWS label={label} seed={seed} first={report['order'][0]} "
               f"total_s={(ct-bt)/1000:+.3f} faster={faster}/{len(rows)} median_us_mb={per_mb:+.1f} "
               f"median_us_update={per_step:+.1f} largest={lo}-{hi}:{largest/1000:+.3f}s "
               f"excluding_largest_s={(ct-bt-largest)/1000:+.3f} final_ms={final:+d}"]
    for start, end in [(1, 275), (276, 600), (601, 975), (976, 1049)]:
        group = [r for r in rows if start <= r[0] <= end]
        details.append(f"MOE_RANGE seed={seed} steps={start}-{end} "
                       f"delta_s={sum(r[2] for r in group)/1000:+.3f} "
                       f"faster={sum(r[2]<0 for r in group)}/{len(group)}")
    return details


def report_drift(saved):
    # Diagnostics only. A difference across batches is not a matched experiment.
    for seed in (999, 1000):
        for label1, arm1, label2, arm2, name in [
            ("moe-fused-shapes", "candidate", "moe-16x768-anvil", "baseline", "stock-fused-16x768"),
            (CURRENT[0], "baseline", CURRENT[1], "baseline", "original-422"),
        ]:
            if (label1, seed) not in saved or (label2, seed) not in saved:
                continue
            left, right = saved[label1, seed], saved[label2, seed]
            if left["settings"] != right["settings"]:
                print(f"MOE_TIMING_WARNING seed={seed} unmatched_settings={name}")
                continue
            left_env = left.get("candidate_env" if arm1 == "candidate" else "control_env", {})
            right_env = right.get("control_env", {})
            if left_env != right_env or (name == "original-422" and left[arm1]["commit"] != right[arm2]["commit"]):
                print(f"MOE_TIMING_WARNING seed={seed} unmatched_control={name}")
                continue
            a, at = read_arm(left[arm1])
            b, bt = read_arm(right[arm2])
            rows = list(windows(a, b))
            lo, hi, largest, _ = max(rows, key=lambda x: abs(x[2]))
            print(f"MOE_DRIFT setup={name} seed={seed} second_minus_first_s={(bt-at)/1000:+.3f} "
                  f"slower_windows={sum(r[2] > 0 for r in rows)}/{len(rows)} "
                  f"largest={lo}-{hi}:{largest/1000:+.3f}s")


def summarize(labels):
    saved = {}
    pending = set(labels)
    for path in sorted((ROOT / "logs/pairs").glob("*/summary.json"), reverse=True):
        try:
            summary = json.loads(path.read_text())
            label = summary.get("label")
            if label not in pending or summary.get("seeds") != [999, 1000]:
                continue
            pending.remove(label)
            print(f"MOE_REPORT label={label} folder={path.parent.name}")
            for seed in (999, 1000):
                report = json.loads((path.parent / f"seed-{seed}.json").read_text())
                print(*analyze(report, label, seed), sep="\n")
                saved[label, seed] = report
        except (ValueError, KeyError, TypeError, OSError) as exc:
            print(f"MOE_TIMING_WARNING folder={path.parent.name} reason={exc}")
        if not pending:
            break
    try:
        report_drift(saved)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"MOE_TIMING_WARNING drift={exc}")
    for label in sorted(pending):
        print(f"MOE_TIMING_WARNING label={label} reason=no_completed_two_seed_batch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=PREVIOUS + CURRENT)
    parser.add_argument("--previous", action="store_true")
    parser.add_argument("--current", action="store_true")
    args = parser.parse_args()
    summarize([args.label] if args.label else PREVIOUS if args.previous else CURRENT if args.current else PREVIOUS + CURRENT)
