"""Where a candidate's extra training time goes, by training stage, from finished pairs' console logs.

Usage (repo root; pass the pair JSONs that tools/run_pair.py printed as PAIR_RESULT):
    python tools/stage_time.py logs/pairs/<UTC>/seed-999.json logs/pairs/<UTC>/seed-1000.json ...
    python tools/stage_time.py logs/pairs/<UTC>          # every complete seed-*.json in the folder

Each arm's log prints its cumulative training time every 25 steps (`step:N/T ... train_time:Xms`).
The script differences these into windows of steps and compares candidate with baseline per window:
  - per stage: extra ms per step and per microbatch (16,384-token microbatches: 8/16/24/20/8 per step),
    from the windows that lie inside one stage, scaled up to the whole stage;
  - a fit over every window of every seed: extra = a * microbatches + b * steps. a (ms per microbatch)
    is a cost in the forward and backward; b (ms per step) is a cost in the optimizer or other per-step work.
The step lines read the host clock without a device sync, so a window can carry a little of its
neighbour's time; the stage sums and the fit average this out. Reads only the logs; runs nothing.
"""
import argparse
import json
import re
import sys
from itertools import accumulate
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from track_1_short import config  # noqa: E402  (torch-free)

STEP_LINE = re.compile(r"^step:(\d+)/(\d+) .*?train_time:(\d+)ms")
STAGE_NAMES = ["1 (batch 8)", "2 (batch 16)", "3 (batch 24)", "4 (taper 20)", "5 (extension 8)"]


def stage_bounds(scheduled=None, extension=None):
    """[(start, end)) per stage, the formula of schedule.TrainingSchedule without torch."""
    hp = config.Hyperparameters()
    scheduled = hp.num_scheduled_iterations if scheduled is None else scheduled
    extension = hp.num_extension_iterations if extension is None else extension
    stages = config.TRAINING_STAGES
    total = scheduled + config.SCHEDULE_GROWTH_STEPS + extension
    ends = [0, *[round(c * scheduled) for c in accumulate(s.duration for s in stages[:-1])], total]
    g = config.SCHEDULE_GROWTH_STAGE
    ends[g + 1:-1] = [e + config.SCHEDULE_GROWTH_STEPS for e in ends[g + 1:-1]]
    return list(zip(ends[:-1], ends[1:]))


def microbatches_per_step(microbatch_tokens=16384):
    return [s.batch_size // microbatch_tokens for s in config.TRAINING_STAGES]


def read_times(log):
    """{steps done: cumulative training ms}, from the periodic and the final validation lines."""
    times = {0: 0.0}
    for line in Path(log).read_text(errors="replace").splitlines():
        m = STEP_LINE.match(line)
        if m:
            times[int(m.group(1))] = float(m.group(3))
    return times


def windows(base, cand, bounds, mbs):
    """[(start, end, stage or None, microbatches, base ms, cand ms)] over the step counts both logs print."""
    marks = sorted(set(base) & set(cand))
    stage_of = [i for i, (s, e) in enumerate(bounds) for _ in range(s, e)]
    out = []
    for a, b in zip(marks, marks[1:]):
        stages = {stage_of[k] for k in range(a, b)}
        out.append((a, b, stages.pop() if len(stages) == 1 else None,
                    sum(mbs[stage_of[k]] for k in range(a, b)), base[b] - base[a], cand[b] - cand[a]))
    return out


def fit(rows):
    """Least squares extra_ms = a * microbatches + b * steps, over (microbatches, steps, extra_ms)."""
    sxx = sum(m * m for m, s, _ in rows); sxy = sum(m * s for m, s, _ in rows); syy = sum(s * s for m, s, _ in rows)
    sxz = sum(m * z for m, _, z in rows); syz = sum(s * z for _, s, z in rows)
    det = sxx * syy - sxy * sxy
    return (sxz * syy - syz * sxy) / det, (syz * sxx - sxz * sxy) / det


def pair_files(paths):
    files = []
    for p in map(Path, paths):
        files.extend(sorted(p.glob("seed-*.json")) if p.is_dir() else [p])
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pairs", nargs="+", help="pair JSONs, or folders of them")
    parser.add_argument("--root", type=Path, default=ROOT, help="where the JSONs' console_log paths start")
    args = parser.parse_args(argv)

    bounds, mbs = stage_bounds(), microbatches_per_step()
    per_stage = {i: [0, 0.0, 0.0] for i in range(len(bounds))}  # steps, base ms, cand ms (whole-stage windows)
    rows, seeds = [], []
    for path in pair_files(args.pairs):
        report = json.loads(path.read_text())
        if report.get("status") != "complete":
            print(f"skip {path}: status {report.get('status')}")
            continue
        base = read_times(args.root / report["baseline"]["console_log"])
        cand = read_times(args.root / report["candidate"]["console_log"])
        last = bounds[-1][1]
        if last not in base or last not in cand:
            raise SystemExit(f"{path}: a log has no step:{last} line")
        seeds.append((report["seed"], (cand[last] - base[last]) / 1000, report["order"][0]))
        for a, b, stage, m, tb, tc in windows(base, cand, bounds, mbs):
            rows.append((m, b - a, tc - tb))
            if stage is not None:
                per_stage[stage][0] += b - a
                per_stage[stage][1] += tb
                per_stage[stage][2] += tc
    if not seeds:
        raise SystemExit("no complete pairs")

    n = len(seeds)
    print(f"STAGE_TIME pairs={n} seeds={','.join(str(s) for s, _, _ in seeds)}")
    for seed, extra, first in seeds:
        print(f"  seed {seed}: extra {extra:+.3f} s ({first} first)")
    print("\n| Stage | Steps | Microbatches/step | Base ms/step | Extra ms/step | Extra ms/microbatch | Extra s (whole stage) |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    total = 0.0
    for i, (s, e) in enumerate(bounds):
        steps, tb, tc = per_stage[i]
        if not steps:
            print(f"| {STAGE_NAMES[i]} | {e - s} | {mbs[i]} | - | - | - | no whole windows |")
            continue
        extra_step = (tc - tb) / steps
        stage_s = extra_step * (e - s) / 1000
        total += stage_s
        print(f"| {STAGE_NAMES[i]} | {e - s} | {mbs[i]} | {tb / steps:.2f} | {extra_step:+.2f} | "
              f"{extra_step / mbs[i]:+.3f} | {stage_s:+.2f} |")
    measured = sum(x for _, x, _ in seeds) / n
    print(f"\nStage sum {total:+.2f} s vs measured mean {measured:+.2f} s per run "
          f"(windows across a stage boundary are left out of the stage rows)")
    a, b = fit(rows)
    steps = bounds[-1][1]
    micro = sum((e - s) * mbs[i] for i, (s, e) in enumerate(bounds))
    print(f"FIT extra_ms = {a:+.4f} ms/microbatch * microbatches {b:+.4f} ms/step * steps "
          f"-> {a * micro / 1000:+.2f} s from microbatches ({micro}), {b * steps / 1000:+.2f} s from steps ({steps})")


if __name__ == "__main__":
    main()
