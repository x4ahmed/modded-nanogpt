"""Read the Canon-B fast paired console logs. Run at the repo root, no GPU needed."""
import json
from pathlib import Path
import re
from statistics import median

# Bounds and batch sizes for the original 1,049-update schedule at 16,384 tokens.
STAGES = [(0, 280, 8), (280, 595, 16), (595, 970, 24), (970, 1029, 20), (1029, 1049, 8)]
STEPS = [0, *range(25, 1026, 25), 1049]
TRAIN = re.compile(r"^step:(\d+)/1049 train_loss_per_token:\S+ train_time:(\d+)ms", re.M)
FINAL = re.compile(r"^final_val_loss=(\S+) training_time_ms=(\d+)", re.M)


def read_arm(arm):
    path = Path(arm["console_log"])
    text = path.read_text(errors="replace")
    matches = [(int(k), int(v)) for k, v in TRAIN.findall(text)]
    # The extra step 1048 print belongs to the final 24-step window.
    matches = [(k, v) for k, v in matches if k != 1048]
    finals = FINAL.findall(text)
    if [k for k, _ in matches] != STEPS[1:] or len(finals) != 1:
        raise ValueError(f"{path}: missing checkpoints or multiple runs")
    loss, ms = finals[0]
    if float(loss) != arm["final_val_loss"] or int(ms) / 1000 != arm["training_seconds"]:
        raise ValueError(f"{path}: result does not match the saved pair")
    return {0: 0, **dict(matches)}, int(ms)


def windows(b, c):
    for lo, hi in zip(STEPS, STEPS[1:]):
        n = sum(max(0, min(hi, end) - max(lo, start)) * mb for start, end, mb in STAGES)
        delta = (c[hi] - c[lo]) - (b[hi] - b[lo])
        yield lo + 1, hi, delta, 1000 * delta / n


def summarize(report):
    b, b_ms = read_arm(report["baseline"])
    c, c_ms = read_arm(report["candidate"])
    rows = list(windows(b, c))
    final = (c_ms - c[1049]) - (b_ms - b[1049])
    assert sum(r[2] for r in rows) + final == c_ms - b_ms
    print(f"seed {report['seed']}  total {(c_ms-b_ms)/1000:+.3f}s  final increment {final:+d}ms")
    for start, end in [(1, 275), (276, 600), (601, 975), (976, 1049)]:
        group = [r for r in rows if start <= r[0] <= end]
        worst = max(group, key=lambda r: r[2])
        slower = sum(r[2] > 0 for r in group)
        print(f"  {start:4}-{end:4}  slower {slower:2}/{len(group):2}  "
              f"median {median(r[3] for r in group):+6.0f} us/microbatch  "
              f"largest delta {worst[0]}-{worst[1]} {worst[2]/1000:+.3f}s")


def main():
    for path in sorted(Path("logs/pairs").glob("*/summary.json"), reverse=True):
        summary = json.loads(path.read_text())
        if summary.get("label") != "canon-b-fast" or set(summary["seeds"]) != {999, 1000}:
            continue
        reports = [json.loads((path.parent / f"seed-{s}.json").read_text()) for s in (999, 1000)]
        if any(r["status"] != "complete" or r["label"] != summary["label"]
               or r["seed"] != seed or not r["candidate"]["commit"].startswith("049e12f")
               or not r["baseline"]["commit"].startswith("f369135")
               or r["candidate_env"].get("RTX_CANON_B_FAST") != "both"
               for seed, r in zip((999, 1000), reports)):
            continue
        print(path.parent)
        for report in reports:
            summarize(report)
        return
    raise SystemExit("No completed 049e12f vs f369135 Canon-B fast batch found under logs/pairs")


if __name__ == "__main__":
    main()
