"""Where a Chorus arm's extra time goes on 8xH100, by training stage, from the logs (baseline_422/ vs fp8/ or proj/,
paired by seed).

    python records/track_1_short/2026-12-28_ChorusOn422/stage_time.py [fp8|proj]   (repository root; no GPU, no scipy)

Each log prints its cumulative training time every 25 steps (`step:N/1049 train_time:Xms`); the stage boundaries are
read from the log's own `stage boundaries=[...]` line. The windows between printed steps are compared per seed:
  - per stage: extra ms per step, and per 16k tokens per rank (8xH100 ranks see 16k/32k/48k/40k/16k tokens per step
    in stages 1-5; the RTX 5090 port's microbatch is 16k tokens, so this column compares with its +0.558 ms);
  - a fit over every window: extra = a x (16k-token units per rank) + b x steps. a is a cost in forward and backward
    that scales with tokens (the GEMMs and elementwise work); b is a fixed cost per step (optimizer, communication,
    launches, quantizing the weights).
The step lines read the host clock without a device sync, so a window can carry a little of its neighbour's time; the
stage sums and the fit average this out. Reads only the logs; runs nothing.
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from track_1_short import config  # noqa: E402  (torch-free)

KIT = Path(__file__).parent
STEP_LINE = re.compile(r"^step:(\d+)/(\d+) .*?train_time:(\d+)ms", re.M)
BOUNDS_RE = re.compile(r"stage boundaries=(\[[0-9(), ]*\])")
SEED_RE = re.compile(r"^\[config\] steps .* = \d+; seed (\d+);", re.M)
STAGE_NAMES = ["1 (batch 8)", "2 (batch 16)", "3 (batch 24)", "4 (taper 20)", "5 (extension 8)"]
UNITS = [s.batch_size / 8 / 16384 for s in config.TRAINING_STAGES]  # 16k-token units per rank per step


def read_log(path):
    """(seed, stage bounds, {steps done: cumulative training ms})."""
    text = path.read_text(errors="replace")
    seed = SEED_RE.findall(text)
    bounds = BOUNDS_RE.findall(text)
    assert len(seed) == 1 and bounds, f"{path}: no seed or stage boundaries line"
    times = {0: 0.0}
    for m in STEP_LINE.finditer(text):
        times[int(m.group(1))] = float(m.group(3))  # the final validation line comes last and wins
    return int(seed[0]), [tuple(b) for b in ast.literal_eval(bounds[-1])], times


def fit(rows):
    """Least squares extra_ms = a * units + b * steps, over (units, steps, extra_ms)."""
    sxx = sum(u * u for u, s, _ in rows); sxy = sum(u * s for u, s, _ in rows); syy = sum(s * s for u, s, _ in rows)
    sxz = sum(u * z for u, _, z in rows); syz = sum(s * z for _, s, z in rows)
    det = sxx * syy - sxy * sxy
    return (sxz * syy - syz * sxy) / det, (syz * sxx - sxz * sxy) / det


def main(arm="fp8", kit=KIT):
    base = {s: (b, t) for s, b, t in map(read_log, sorted((kit / "baseline_422").glob("*.txt")))}
    cand = {s: (b, t) for s, b, t in map(read_log, sorted((kit / arm).glob("*.txt")))}
    seeds = sorted(set(base) & set(cand))
    if not seeds:
        raise SystemExit(f"no seed has both a #422 and a {arm} log")
    bounds = base[seeds[0]][0]
    assert len(bounds) == len(UNITS) and all(base[s][0] == bounds == cand[s][0] for s in seeds), "stage boundaries differ"
    stage_of = [i for i, (a, b) in enumerate(bounds) for _ in range(a, b)]
    last = bounds[-1][1]
    per_stage = {i: [0, 0.0, 0.0] for i in range(len(bounds))}
    rows, extras = [], []
    for seed in seeds:
        tb, tc = base[seed][1], cand[seed][1]
        assert last in tb and last in tc, f"seed {seed}: a log has no step:{last} line"
        extras.append((seed, (tc[last] - tb[last]) / 1000))
        marks = sorted(set(tb) & set(tc))
        for a, b in zip(marks, marks[1:]):
            stages = {stage_of[k] for k in range(a, b)}
            rows.append((sum(UNITS[stage_of[k]] for k in range(a, b)), b - a, (tc[b] - tc[a]) - (tb[b] - tb[a])))
            if len(stages) == 1:
                i = stages.pop()
                per_stage[i][0] += b - a
                per_stage[i][1] += tb[b] - tb[a]
                per_stage[i][2] += tc[b] - tc[a]
    print(f"STAGE_TIME_H100 arm={arm} pairs={len(seeds)} seeds={','.join(map(str, seeds))}")
    for seed, extra in extras:
        print(f"  seed {seed}: {arm} extra {extra:+.3f} s")
    print("\n| Stage | Steps | Tokens/rank/step | #422 ms/step | Extra ms/step | Extra ms per 16k tokens/rank | Extra s (stage) |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    total = 0.0
    for i, (s, e) in enumerate(bounds):
        steps, b_ms, c_ms = per_stage[i]
        if not steps:
            print(f"| {STAGE_NAMES[i]} | {e - s} | {UNITS[i] * 16:g}k | - | - | - | no whole windows |")
            continue
        extra = (c_ms - b_ms) / steps
        total += extra * (e - s) / 1000
        print(f"| {STAGE_NAMES[i]} | {e - s} | {UNITS[i] * 16:g}k | {b_ms / steps:.2f} | {extra:+.3f} | "
              f"{extra / UNITS[i]:+.3f} | {extra * (e - s) / 1000:+.3f} |")
    print(f"\nStage sum {total:+.3f} s vs measured mean {sum(x for _, x in extras) / len(extras):+.3f} s per run "
          f"(windows across a stage boundary are left out of the stage rows)")
    a, b = fit(rows)
    units = sum(UNITS[i] * (e - s) for i, (s, e) in enumerate(bounds))
    print(f"FIT extra_ms = {a:+.4f} ms per 16k tokens/rank * units {b:+.4f} ms/step * steps -> "
          f"{a * units / 1000:+.3f} s from tokens ({units:g} units), {b * last / 1000:+.3f} s from steps ({last})")


if __name__ == "__main__":
    main(*sys.argv[1:2])
