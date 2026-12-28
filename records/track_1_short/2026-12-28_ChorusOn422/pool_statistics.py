"""Statistics of the three-arm pool: #422 (baseline_422/), Chorus proj (proj/) and Chorus fp8 (fp8/), paired by seed.

    pip install scipy
    python records/track_1_short/2026-12-28_ChorusOn422/pool_statistics.py

Every log in the three folders counts; none is dropped. Each must be an 8xH100 run of all 1049 steps on torch
2.10.0+cu128 with a fixed TRAIN_SEED; a proj or fp8 log must carry its printed proof line ("CHORUS mode=<arm> ...")
and the end-of-run CHORUS_CHECK line; a baseline log must carry neither. The comparisons use the seeds present in
both arms.

Prints, per arm: mean +/- sample std of the final validation loss and training time, and the one-sided p-value that
the mean loss is < 3.28 (rule 2 needs p < 0.01). Per candidate, paired by seed against #422: the loss change in
millinats and the time change, each with a two-sided paired t-test, and the net value at the record #92 write-up's
price of a millinat (164 ms central, 120-250 ms band: what cutting steps buys): net = gain x price - time cost.
Then fp8 against proj, paired by seed.
"""
import math
import re
from pathlib import Path

ROOT = Path(__file__).parent
GATE = 3.28
EXPECTED_STEPS = 1049
PRICE_MS = (120.0, 164.0, 250.0)  # ms of 8xH100 time per millinat
ARMS = {"baseline_422": None, "proj": "proj", "fp8": "fp8"}
FINAL_RE = re.compile(r"^step:(?P<steps>\d+)/(?P=steps) val_loss:(?P<loss>[0-9.]+) train_time:(?P<ms>\d+)ms", re.M)
SEED_RE = re.compile(r"^\[config\] steps .* = (?P<steps>\d+); seed (?P<seed>\w+);", re.M)
# The printed lines, not the source code the log starts with (the source spells them as f-strings).
PROOF_RE = re.compile(r"^CHORUS mode=(?P<mode>\w+) layers=2,8 heads=6 params=884880$", re.M)
PROOF_ANY = re.compile(r"^CHORUS mode=", re.M)
CHECK_RE = re.compile(r"^CHORUS_CHECK learned=1 mode=(?P<mode>\w+) layers=2,8$", re.M)
STACK = "Running PyTorch 2.10.0+cu128"


def mean(values):
    return sum(values) / len(values)


def sample_std(values):
    if len(values) < 2:
        return float("nan")
    center = mean(values)
    return math.sqrt(sum((value - center) ** 2 for value in values) / (len(values) - 1))


def parse_run(path, mode):
    """(seed, val_loss, seconds) of one log; asserts it belongs to its arm."""
    text = path.read_text(errors="replace")
    finals = list(FINAL_RE.finditer(text))
    assert len(finals) == 1, f"{path}: expected one final validation line, found {len(finals)}"
    final = finals[0]
    assert int(final["steps"]) == EXPECTED_STEPS, f"{path}: {final['steps']} steps"
    seeds = SEED_RE.findall(text)
    assert len(seeds) == 1 and seeds[0][1].isdigit(), f"{path}: expected one fixed-seed [config] line"
    assert text.count("H100") >= 8, f"{path}: not an 8xH100 log"
    assert STACK in text, f"{path}: not the pinned torch build"
    if mode is None:
        assert not PROOF_ANY.search(text) and not CHECK_RE.search(text), f"{path}: a Chorus run in the baseline pool"
    else:
        proofs, checks = PROOF_RE.findall(text), CHECK_RE.findall(text)
        assert proofs == [mode], f"{path}: expected one 'CHORUS mode={mode} ...' proof line, found {proofs}"
        assert checks == [mode], f"{path}: expected one 'CHORUS_CHECK learned=1 mode={mode}' line, found {checks}"
    return int(seeds[0][1]), float(final["loss"]), int(final["ms"]) / 1000


def load(name, mode):
    runs = {}
    for path in sorted((ROOT / name).glob("*.txt")):
        seed, loss, seconds = parse_run(path, mode)
        assert seed not in runs, f"{name}/: seed {seed} twice"
        runs[seed] = (loss, seconds)
        print(f"  {name}/{path.name}: seed={seed} val_loss={loss:.4f} train_time={seconds:.3f}s")
    return runs


def paired(name, cand, base, ttest_rel, ref="#422"):
    """Paired-by-seed loss (mnat) and time changes of cand against base; returns (gain mnat, cost ms) or None."""
    seeds = sorted(set(cand) & set(base))
    if len(seeds) < 2:
        print(f"{name} vs {ref}: {len(seeds)} common seed(s), need 2")
        return None
    dl = [1000 * (cand[s][0] - base[s][0]) for s in seeds]
    dt = [cand[s][1] - base[s][1] for s in seeds]
    base_time = mean([base[s][1] for s in seeds])
    pl, pt = ttest_rel([cand[s][0] for s in seeds], [base[s][0] for s in seeds]), \
        ttest_rel([cand[s][1] for s in seeds], [base[s][1] for s in seeds])
    lower = sum(d < 0 for d in dl)
    print(f"{name} vs {ref} (seeds {seeds[0]}..{seeds[-1]}, n={len(seeds)}): loss {mean(dl):+.2f} +/- {sample_std(dl):.2f} mnat "
          f"(lower on {lower}/{len(seeds)}, paired p={pl.pvalue:.3g}); time {mean(dt):+.3f} +/- {sample_std(dt):.3f} s "
          f"({100 * mean(dt) / base_time:+.2f}%, paired p={pt.pvalue:.3g})")
    return -mean(dl), 1000 * mean(dt)


def main():
    from scipy.stats import ttest_1samp, ttest_rel

    arms = {name: load(name, mode) for name, mode in ARMS.items()}
    for name, runs in arms.items():
        if not runs:
            print(f"{name}: no runs")
            continue
        losses, times = [r[0] for r in runs.values()], [r[1] for r in runs.values()]
        gate = ttest_1samp(losses, GATE, alternative="less").pvalue if len(losses) > 1 else float("nan")
        print(f"{name}: runs={len(runs)} val_loss={mean(losses):.6f} +/- {sample_std(losses):.6f} "
              f"train_time={mean(times):.3f} +/- {sample_std(times):.3f} s; rule 2 p={gate:.3g} "
              f"({'PASS' if gate < 0.01 else 'not yet'}: needs p < 0.01)")
    nets = {}
    for name in ("proj", "fp8"):
        result = paired(name, arms[name], arms["baseline_422"], ttest_rel)
        if result is None:
            continue
        gain, cost = result
        net = [gain * price - cost for price in PRICE_MS]
        nets[name] = net[1]
        print(f"  {name} net at {'/'.join(f'{p:.0f}' for p in PRICE_MS)} ms per mnat: "
              f"{' / '.join(f'{n:+.0f}' for n in net)} ms ({'pays' if net[1] > 0 else 'does not pay'} at 164)")
    paired("fp8", arms["fp8"], arms["proj"], ttest_rel, ref="proj")
    if nets:
        best = max(nets, key=nets.get)
        print(f"best net at 164 ms per mnat: {best} ({nets[best]:+.0f} ms)" + ("" if nets[best] > 0 else ", but none pays"))


if __name__ == "__main__":
    main()
