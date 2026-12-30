"""Statistics of the two pools: #422 (baseline_422/), Chorus lean at 1049 steps (lean/), lean with cut steps (lean_cut/).

The 2026-12-28 kit's statistics with the arm renamed: lean (layer 8 only, 294,984 parameters) for fp8.

    pip install scipy
    python records/track_1_short/2026-12-30_ChorusL8On422/pool_statistics.py

Every log in the three folders counts; none is dropped. Each must be an 8xH100 run on torch 2.10.0+cu128 with a fixed
TRAIN_SEED; baseline_422/ and lean/ at 1049 steps, lean_cut/ all at one shorter count; a lean log carries its printed
proof line ("CHORUS mode=lean layers=8 ...") and the end-of-run CHORUS_CHECK line; a baseline log carries neither.

Prints:
- per folder: mean +/- sample std of the final validation loss and training time, and rule 2 (one-sided p < 0.01
  that the mean is < 3.28);
- pool 1: lean against #422, paired by seed: loss change (mnat) and time change;
- the step cut for pool 2 (pre-registered 2026-12-29): the largest cut k whose predicted pool-2 mean stays one
  standard error of the lean mean below the rule-2 bar of a 12-run pool, priced conservatively at 120 ms of 8xH100
  time per millinat (record #92's write-up: 120-250 ms): each cut step costs step_ms / 120 mnat. Predicted
  mean = lean mean + k x that; bar = 3.28 - t(0.99, 11) x SD / sqrt(12), SD = max(1.3 mnat, the lean runs' SD).
  Net time = k x step_ms - lean's time cost. No cut if k = 0 or the net is not positive;
- pool 2: lean_cut's rule 2, and its time against every #422 run (Welch), the record's rule 4.
"""
import math
import re
from pathlib import Path

ROOT = Path(__file__).parent
GATE = 3.28
FULL_STEPS = 1049
SCHEDULED = 981          # #422's NUM_SCHEDULED_ITERATIONS
MIN_SCHEDULED = 900      # run_pool.sh's floor
POOL2_RUNS = 12
SD_FLOOR = 0.0013        # per-run validation SD on 8xH100 (our nodes 1.1-1.4 mnat)
PRICE_MS = (120.0, 164.0, 250.0)  # ms of 8xH100 time per millinat; the cut uses the first (most conservative)
FINAL_RE = re.compile(r"^step:(?P<steps>\d+)/(?P=steps) val_loss:(?P<loss>[0-9.]+) train_time:(?P<ms>\d+)ms", re.M)
CONFIG_RE = re.compile(r"^\[config\] steps (?P<scheduled>\d+) scheduled .* = (?P<steps>\d+); seed (?P<seed>\w+);", re.M)
# The printed lines, not the source code the log starts with (the source spells them as f-strings).
PROOF_RE = re.compile(r"^CHORUS mode=(?P<mode>\w+) layers=8 heads=6 params=294984$", re.M)
PROOF_ANY = re.compile(r"^CHORUS mode=", re.M)
CHECK_RE = re.compile(r"^CHORUS_CHECK learned=1 mode=(?P<mode>\w+) layers=8$", re.M)
STACK = "Running PyTorch 2.10.0+cu128"


def mean(values):
    return sum(values) / len(values)


def sample_std(values):
    if len(values) < 2:
        return float("nan")
    center = mean(values)
    return math.sqrt(sum((value - center) ** 2 for value in values) / (len(values) - 1))


def parse_run(path, mode):
    """(seed, val_loss, seconds, steps, scheduled) of one log; asserts it belongs to its folder."""
    text = path.read_text(errors="replace")
    finals = list(FINAL_RE.finditer(text))
    assert len(finals) == 1, f"{path}: expected one final validation line, found {len(finals)}"
    configs = CONFIG_RE.findall(text)
    assert len(configs) == 1 and configs[0][2].isdigit(), f"{path}: expected one fixed-seed [config] line"
    scheduled, steps, seed = (int(x) for x in configs[0])
    assert int(finals[0]["steps"]) == steps, f"{path}: the final line is not at the configured {steps} steps"
    assert text.count("H100") >= 8, f"{path}: not an 8xH100 log"
    assert STACK in text, f"{path}: not the pinned torch build"
    if mode is None:
        assert not PROOF_ANY.search(text) and not CHECK_RE.search(text), f"{path}: a Chorus run in the baseline pool"
    else:
        proofs, checks = PROOF_RE.findall(text), CHECK_RE.findall(text)
        assert proofs == [mode], f"{path}: expected one 'CHORUS mode={mode} ...' proof line, found {proofs}"
        assert checks == [mode], f"{path}: expected one 'CHORUS_CHECK learned=1 mode={mode}' line, found {checks}"
    return seed, float(finals[0]["loss"]), int(finals[0]["ms"]) / 1000, steps, scheduled


def load(name, mode, full):
    runs, counts = {}, set()
    for path in sorted((ROOT / name).glob("*.txt")):
        seed, loss, seconds, steps, scheduled = parse_run(path, mode)
        assert (steps == FULL_STEPS) == full, f"{name}/{path.name}: {steps} steps"
        assert seed not in runs, f"{name}/: seed {seed} twice"
        counts.add((steps, scheduled))
        runs[seed] = (loss, seconds)
        print(f"  {name}/{path.name}: seed={seed} steps={steps} val_loss={loss:.4f} train_time={seconds:.3f}s")
    assert len(counts) <= 1, f"{name}/: mixed step counts {sorted(counts)}"
    return runs, (counts.pop() if counts else None)


def summary(name, runs, ttest_1samp):
    losses, times = [r[0] for r in runs.values()], [r[1] for r in runs.values()]
    gate = ttest_1samp(losses, GATE, alternative="less").pvalue if len(losses) > 1 else float("nan")
    print(f"{name}: runs={len(runs)} val_loss={mean(losses):.6f} +/- {sample_std(losses):.6f} "
          f"train_time={mean(times):.3f} +/- {sample_std(times):.3f} s; rule 2 p={gate:.3g} "
          f"({'PASS' if gate < 0.01 else 'not yet'}: needs p < 0.01)")


def step_cut(fp8, dt_ms, t_dist):
    """Pre-registered cut for pool 2; prints and returns (k, scheduled) or None."""
    losses = [r[0] for r in fp8.values()]
    step_ms = 1000 * mean([r[1] for r in fp8.values()]) / FULL_STEPS
    sd = max(SD_FLOOR, sample_std(losses))
    bar = GATE - t_dist.ppf(0.99, POOL2_RUNS - 1) * sd / math.sqrt(POOL2_RUNS)
    se = sd / math.sqrt(len(losses))
    per_step = step_ms / PRICE_MS[0] / 1000          # loss per cut step, conservative
    k = max(0, min(SCHEDULED - MIN_SCHEDULED, math.floor((bar - se - mean(losses)) / per_step)))
    net = k * step_ms - dt_ms
    print(f"step cut: lean mean {mean(losses):.6f} (SE {1000 * se:.2f} mnat), rule-2 bar for {POOL2_RUNS} runs "
          f"{bar:.6f} (SD {1000 * sd:.2f} mnat), {step_ms:.2f} ms and {1000 * per_step:.3f} mnat per cut step")
    if k == 0 or net <= 0:
        print(f"  NO CUT: k={k}, net {net:+.0f} ms against #422: pool 2 cannot beat #422; stop here")
        return None
    for price in PRICE_MS:
        print(f"  at {price:.0f} ms per mnat: predicted pool-2 mean {mean(losses) + k * step_ms / price / 1000:.6f}")
    print(f"  CUT k={k} steps: NUM_SCHEDULED_ITERATIONS={SCHEDULED - k} ({FULL_STEPS - k} steps); predicted time "
          f"{-net / 1000:+.3f} s against #422 ({k} x {step_ms:.2f} ms saved, {dt_ms:+.0f} ms Chorus cost)")
    print(f"  pool 2: node.sh pool2 {SCHEDULED - k}")
    return k, SCHEDULED - k


def main():
    from scipy.stats import t as t_dist
    from scipy.stats import ttest_1samp, ttest_ind, ttest_rel

    base, _ = load("baseline_422", None, True)
    fp8, _ = load("lean", "lean", True)   # the variable names follow the 2026-12-28 kit: fp8 = the Chorus arm
    cut, cut_steps = load("lean_cut", "lean", False)
    for name, runs in (("baseline_422", base), ("lean", fp8), ("lean_cut", cut)):
        if runs:
            summary(name, runs, ttest_1samp)
        else:
            print(f"{name}: no runs")

    seeds = sorted(set(fp8) & set(base))
    if len(seeds) >= 2:
        dl = [1000 * (fp8[s][0] - base[s][0]) for s in seeds]
        dt = [fp8[s][1] - base[s][1] for s in seeds]
        base_time = mean([base[s][1] for s in seeds])
        pl = ttest_rel([fp8[s][0] for s in seeds], [base[s][0] for s in seeds]).pvalue
        pt = ttest_rel([fp8[s][1] for s in seeds], [base[s][1] for s in seeds]).pvalue
        print(f"pool 1, lean vs #422 (seeds {seeds[0]}..{seeds[-1]}, n={len(seeds)}): loss {mean(dl):+.2f} +/- "
              f"{sample_std(dl):.2f} mnat (lower on {sum(d < 0 for d in dl)}/{len(seeds)}, paired p={pl:.3g}); "
              f"time {mean(dt):+.3f} +/- {sample_std(dt):.3f} s ({100 * mean(dt) / base_time:+.2f}%, paired p={pt:.3g})")
        net = [-mean(dl) * price - 1000 * mean(dt) for price in PRICE_MS]
        print(f"  net at {'/'.join(f'{p:.0f}' for p in PRICE_MS)} ms per mnat: {' / '.join(f'{n:+.0f}' for n in net)} ms")
        step_cut(fp8, 1000 * mean(dt), t_dist)
    else:
        print(f"pool 1: {len(seeds)} paired seed(s), need 2")

    if len(cut) >= 2 and len(base) >= 2:
        steps, scheduled = cut_steps
        ct, bt = [r[1] for r in cut.values()], [r[1] for r in base.values()]
        cl, bl = [r[0] for r in cut.values()], [r[0] for r in base.values()]
        time_p = ttest_ind(ct, bt, equal_var=False, alternative="less").pvalue
        loss_p = ttest_ind(cl, bl, equal_var=False).pvalue
        gate = ttest_1samp(cl, GATE, alternative="less").pvalue
        print(f"pool 2, lean at {steps} steps (scheduled {scheduled}) vs every #422 run (n={len(cut)} vs {len(base)}): "
              f"time {mean(ct) - mean(bt):+.3f} s ({100 * (mean(ct) / mean(bt) - 1):+.2f}%, Welch one-sided p={time_p:.3g}); "
              f"loss {1000 * (mean(cl) - mean(bl)):+.2f} mnat (Welch p={loss_p:.3g})")
        record = gate < 0.01 and time_p < 0.01
        print(f"  {'RECORD CANDIDATE' if record else 'not a record yet'}: rule 2 p={gate:.3g}, faster p={time_p:.3g} "
              f"(both need p < 0.01)")


if __name__ == "__main__":
    main()
