"""Statistics of the two pools (runner.py's runs.csv in <work>/poolA and <work>/poolB). Every run counts.

    python records/track_1_short/2026-12-30_ChorusL8On461/pool_stats.py <work>

Pool A (both arms at 1495 steps, paired by seed): lean's loss change and time cost, then the pre-registered step cut:
the largest k (a multiple of 4: the schedule's mod-4 parity) whose predicted lean mean, plus one standard error, stays
under the 16-run rule-2 bar 3.28 - t(0.99, 15) SD / 4. Predicted mean = lean mean + k x 0.18 mnat (#435's measured
plain step-cut price on the 512-wide chain); SD = the lean runs' SD, at least 1.3 mnat. The cut is taken only if the
predicted time (lean mean - k x lean's mean step time) is below #461's mean: else NO CUT.
Pool B (lean at the cut vs #461 at 1495, paired by seed): rule 2 (one-sided one-sample t-test, mean < 3.28 at
p < 0.01) and the time against #461 (paired and Welch, one-sided). Both: RECORD CANDIDATE.
"""
import csv
import math
import sys
from pathlib import Path
from statistics import mean, stdev

from scipy import stats as st

GATE = 3.28
FULL_STEPS, SCHEDULED = 1495, 1455
MNAT_PER_STEP = 0.18e-3   # #435: plain step cut on #433 (8- and 12-step trims, n=8 each)
SD_FLOOR = 1.3e-3
RUNS = 16


def load(work, pool):
    path = Path(work) / pool / "runs.csv"
    if not path.exists():
        return {}
    arms = {"base": {}, "cand": {}}
    for r in csv.DictReader(path.open()):
        arms[r["arm"]][int(r["seed"])] = (float(r["nll"]), int(r["ms"]) / 1000, int(r["steps"]))
    return arms


def paired(arms):
    seeds = sorted(set(arms["base"]) & set(arms["cand"]))
    dl = [1000 * (arms["cand"][s][0] - arms["base"][s][0]) for s in seeds]
    dt = [arms["cand"][s][1] - arms["base"][s][1] for s in seeds]
    return seeds, dl, dt


def sd(xs):
    return stdev(xs) if len(xs) > 1 else float("nan")


def step_cut(cand):
    losses = [r[0] for r in cand.values()]
    s = max(sd(losses) if len(losses) > 1 else 0.0, SD_FLOOR)
    bar = GATE - st.t.ppf(0.99, RUNS - 1) * s / math.sqrt(RUNS)
    room = bar - (mean(losses) + s / math.sqrt(RUNS))
    k = max(0, int(room / MNAT_PER_STEP) // 4 * 4)
    step_s = mean(r[1] for r in cand.values()) / FULL_STEPS
    return k, bar, s, step_s


def main(work):
    A, B = load(work, "poolA"), load(work, "poolB")
    if not A and not B:
        raise SystemExit(f"no runs.csv under {work}")
    if A:
        seeds, dl, dt = paired(A)
        if len(seeds) >= 2:
            p = st.ttest_1samp(dl, 0, alternative="less").pvalue
            print(f"pool A, lean vs #461 (n={len(seeds)} paired seeds {seeds[0]}..{seeds[-1]}): loss {mean(dl):+.2f} +/- "
                  f"{sd(dl):.2f} mnat (lower on {sum(d < 0 for d in dl)}/{len(dl)}, one-sided p={p:.2g}); time "
                  f"{mean(dt):+.3f} +/- {sd(dt):.3f} s ({100 * mean(dt) / mean(A['base'][s][1] for s in seeds):+.2f}%)")
            base_l = [A["base"][s][0] for s in seeds]
            cand_l = [A["cand"][s][0] for s in seeds]
            print(f"  #461 {mean(base_l):.6f} +/- {1000 * sd(base_l):.2f} mnat, {mean(A['base'][s][1] for s in seeds):.3f} s; "
                  f"lean {mean(cand_l):.6f} +/- {1000 * sd(cand_l):.2f} mnat, {mean(A['cand'][s][1] for s in seeds):.3f} s")
            k, bar, s, step_s = step_cut({s_: A["cand"][s_] for s_ in seeds})
            pred_t = mean(A["cand"][s_][1] for s_ in seeds) - k * step_s
            base_t = mean(A["base"][s_][1] for s_ in seeds)
            print(f"  rule-2 bar for {RUNS} runs {bar:.6f} (SD {1000 * s:.2f} mnat); {1000 * step_s:.2f} ms and "
                  f"{1000 * MNAT_PER_STEP:.2f} mnat per cut step")
            if k and pred_t < base_t:
                print(f"CUT k={k} steps: NUM_SCHEDULED_ITERATIONS={SCHEDULED - k} ({FULL_STEPS - k} steps); predicted "
                      f"time {pred_t - base_t:+.3f} s vs #461, predicted mean {mean(cand_l) + k * MNAT_PER_STEP:.6f}")
                print(f"  pool B: node.sh poolB {SCHEDULED - k}")
            else:
                print(f"NO CUT: k={k}, predicted time {pred_t - base_t:+.3f} s vs #461 (the gain does not pay its cost)")
        else:
            print(f"pool A: {len(seeds)} paired seeds so far")
    if B:
        cut = B["cand"]
        steps = {r[2] for r in cut.values()}
        assert len(steps) <= 1, f"mixed step counts in pool B: {steps}"
        seeds, _, dt = paired(B)
        if len(cut) >= 2:
            losses = [r[0] for r in cut.values()]
            p2 = st.ttest_1samp(losses, GATE, alternative="less").pvalue
            print(f"pool B, lean at {steps.pop()} steps (n={len(cut)}): mean {mean(losses):.6f} +/- {1000 * sd(losses):.2f} "
                  f"mnat, {sum(l > GATE for l in losses)}/{len(losses)} above 3.28, rule 2 one-sided p={p2:.3g}")
        if len(seeds) >= 2:
            pt = st.ttest_1samp(dt, 0, alternative="less").pvalue
            pw = st.ttest_ind([B["cand"][s][1] for s in seeds], [B["base"][s][1] for s in seeds], equal_var=False,
                              alternative="less").pvalue
            print(f"  time vs #461 (n={len(seeds)} pairs): {mean(dt):+.3f} +/- {sd(dt):.3f} s, faster on "
                  f"{sum(d < 0 for d in dt)}/{len(dt)}, paired p={pt:.3g}, Welch p={pw:.3g}; #461 "
                  f"{mean(B['base'][s][1] for s in seeds):.3f} s, lean {mean(B['cand'][s][1] for s in seeds):.3f} s")
            if len(cut) >= RUNS and p2 < 0.01 and pt < 0.01:
                print("RECORD CANDIDATE: rule 2 at p < 0.01 and faster than #461 on the same node")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path.cwd().parent / "chorus461"))
