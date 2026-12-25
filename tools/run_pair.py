"""Paired runs on the PR #414 port with #422 MoE against pr422-moe-baseline in one GPU session.

The Phase 2 pair runner of the record #92 port, pointed at the PR #414 port with #422 MoE (docs/pr422-moe.md): the baseline arm
is the pinned pr422-moe-baseline commit, the full run is 981 + 48 + 20 = 1049 updates. We verify the width printed by each arm.

--pulse-control adds one random-timing arm per seed. The two comparisons share the fresh control.
The reversed order is random, adaptive, baseline. The separate PULSE_SUMMARY compares both controls.
--pulse-sweep adds six exploratory arms to each triplet. Keep the primary screen unchanged.

Start on a clean checkout of a branch that descends from the pinned pr422-moe-baseline. For each
seed, arms use the same frozen settings and --alternate-order reverses every second pair; time and
loss are compared only within that pair. Smoke checks run outside both timers. With --check-baseline the pinned
control is checked first, followed by the usual candidate check. The program loads before switching branches and imports only the standard library; it restores
the candidate checkout even if a run fails. Commits, results and console logs are kept in
logs/pairs/<UTC>/seed-<seed>.json. No jobs are submitted.

W&B: neither arm uploads itself (the frozen baseline would name itself plain "baseline"). After both
arms, both logs are imported under the pair's names, from the branch name without "experiment/":
baseline-for-<label>-1gpu-seed-<seed> and <label>-1gpu-seed-<seed>. Upload runs after training, never
on the clock; a failed upload keeps the local results and prints a retry command.

--candidate-env KEY=VALUE (repeatable, RTX_* only) sets a knob for the gates and the candidate arm only,
never the baseline: e.g. RTX_MOE_HIDDEN=768 for one point of a sweep (give each point a --label).
Each arm must print the MoE shape it built (RTX_MOE ...) and the line of every Phase 4 knob it sets
(including any scheduled changes to the model or optimizer).
The one other key allowed is NUM_SCHEDULED_ITERATIONS=<n> (default 981): a fewer-steps control, the
record's own rescaled schedule on the candidate arm, which must then finish 1049 + n - 981 updates.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "pr422-moe-baseline"
BASELINE_COMMIT = "f369135afcb9e1f794864d23b57ec15376379075"  # pr422-moe-baseline: RTX 5090, #414 plus #422 MoE
FULL_UPDATES = 1049
FULL_SCHEDULED = 981  # NUM_SCHEDULED_ITERATIONS of the full run; the other 68 updates do not scale
SCHEDULED = "NUM_SCHEDULED_ITERATIONS"
# Gates before any training; "{seed}" becomes the first seed.
GATES = (("tests/check_rtx5090.py", "--seed", "{seed}"),)
UPLOADER = "tools/upload_wandb.py"
LABEL = re.compile(r"[a-z0-9][a-z0-9.-]*")
EXTRAS = ("fixed", "observe", "deep", "boost", "repeat", "random3")
MULTI = ("observe", "repeat", "random3")


def pulse_scale(mode):
    return {"boost": 1.10, "deep": .75, "observe": 1.}.get(mode, .90)


def pair_names(label, seed):
    """W&B display names: both arms carry the experiment label, so a baseline is never anonymous."""
    return dict(baseline=f"baseline-for-{label}-1gpu-seed-{seed}", candidate=f"{label}-1gpu-seed-{seed}")


def upload(arm, name, env):
    """Import one finished arm's console log under its pair name; True on success."""
    command = [env["WANDB_UPLOAD_PYTHON"], UPLOADER, arm["console_log"], "--entity", "i-learn",
               "--project", "speedrun", "--seed", str(arm["seed"]), "--training-commit", arm["commit"],
               "--name", name]
    try:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        print("WARNING: W&B upload failed; local results are safe. Retry: "
              + " ".join(shlex.quote(part) for part in command), flush=True)
        return False


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def run_env(seed):
    """Frozen local settings; inherited RTX_* and short-run flags are dropped, never passed through."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("RTX_")}
    env.pop("NUM_SCHEDULED_ITERATIONS", None)
    env.update(PORTABLE="1", TRAIN_SEED=str(seed), RTX_MICROBATCH_TOKENS="16384", RTX_NGRAM_DIVISOR="32",
               RTX_VAL_SEQ_LEN="65536", RTX_EVAL_CE_SLAB_ROWS="4096", RTX_WARMUP_MICROBATCHES="2",
               RTX_MIN_HEADROOM_GIB="1.5", RTX_WANDB_UPLOAD="0")  # the runner uploads under pair names
    env.setdefault("WANDB_UPLOAD_PYTHON", str(Path.home() / "venvs/wandb-upload/bin/python"))
    return env


def expected_updates(env):
    """Optimizer updates a complete run with this environment makes."""
    return FULL_UPDATES + int(env.get(SCHEDULED, FULL_SCHEDULED)) - FULL_SCHEDULED


def read_result(log, updates=FULL_UPDATES):
    text = log.read_text(errors="replace")
    matches = re.findall(r"final_val_loss=([\d.eE+-]+) training_time_ms=([\d.eE+-]+)"
                         r"(?: peak_memory_allocated=([\d.]+) GiB)?", text)
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one completed-training result in {log}")
    loss, time_ms = float(matches[0][0]), float(matches[0][1])
    if not math.isfinite(loss) or not math.isfinite(time_ms) or time_ms <= 0:
        raise RuntimeError(f"Invalid training result in {log}")
    # A completed short run must never masquerade as a full paired result.
    if not re.search(rf"step:{updates}/{updates} val_loss:", text):
        raise RuntimeError(f"Missing full {updates}-update validation in {log}")
    result = dict(final_val_loss=loss, training_seconds=time_ms / 1000)
    if matches[0][2]:
        result["peak_allocated_gib"] = float(matches[0][2])
    return result


def require_clean():
    changes = git("status", "--porcelain")
    if changes:
        raise RuntimeError(f"Checkout has changes. Stopping before training or switching branches.\n{changes}")


def switch_to(branch, commit):
    require_clean()
    git("switch", branch)
    if git("rev-parse", "HEAD") != commit:
        raise RuntimeError(f"{branch} changed after pair preparation")


def smoke(seed, env):
    for gate in GATES:
        command = [part.format(seed=seed) for part in gate]
        subprocess.run([sys.executable, "-u", *command], cwd=ROOT, env=env, check=True)


def run_arm(branch, commit, seed, env):
    switch_to(branch, commit)
    before = set((ROOT / "logs").glob("*.console.txt"))
    print(f"\nPAIR arm={branch} seed={seed} commit={commit}", flush=True)
    subprocess.run(["bash", "run_rtx.sh"], cwd=ROOT, env=env, check=True)
    new_logs = set((ROOT / "logs").glob("*.console.txt")) - before
    if len(new_logs) != 1:
        raise RuntimeError(f"Expected one console log, found {len(new_logs)}; do not train concurrently.")
    log = new_logs.pop()
    lines = log.read_text(errors="replace").splitlines()
    for proof in proof_lines(env):
        if proof not in lines:
            raise RuntimeError(f"Missing architecture confirmation in {log}: {proof}")
    prefixes = ("RTX_MLP_GROWTH ", "RTX_MOE_INTERVAL ", "RTX_MOE_FUSED_ACCUM ", "RTX_MOE_ANVIL ",
                "RTX_ADAPTIVE_PULSE ")
    actual = [line for line in lines if line.startswith(prefixes)]
    if actual != [line for line in proof_lines(env) if line.startswith(prefixes)]:
        raise RuntimeError(f"Unexpected training configuration in {log}: {actual}")
    audit = read_pulse(lines, env.get("RTX_ADAPTIVE_PULSE", "off"), seed)
    return dict(branch=branch, commit=commit, seed=seed, schedule_proof=actual, pulse=audit, **moe_settings(env),
                console_log=str(log.relative_to(ROOT)), **read_result(log, expected_updates(env)))


def read_pulse(lines, mode, seed):
    rows = [json.loads(line.removeprefix("PULSE_AUDIT ")) for line in lines if line.startswith("PULSE_AUDIT ")]
    if mode == "off" and not rows:
        return None
    windows = (361, 518, 609) if mode in MULTI else (361,)
    if mode not in ("random", "adaptive", *EXTRAS) or len(rows) != len(windows):
        raise RuntimeError(f"Expected {len(windows)} audited pulse windows for {mode}")
    rng = random.Random(seed)
    for a, first in zip(rows, windows):
        validate_window(a, mode, first, rng)
    if len(rows) > 1:
        rows[0]["later"] = rows[1:]
    return rows[0]


def validate_window(a, mode, first, rng):
    losses = a.get(f"loss_from_{first - 1}", [])
    if len(losses) != 67 or not all(map(math.isfinite, losses)):
        raise RuntimeError("Missing or non-finite local pulse losses")
    if a.get("first", 361) != first:
        raise RuntimeError("Unexpected pulse window order")
    start = a["start"]
    if a["mode"] != mode or a["matrix"] != 6 or not a["recovery"]:
        raise RuntimeError(f"Wrong pulse target or recovery: {a}")
    if mode in ("adaptive", "repeat", "deep", "boost"):
        if start != a["first_flag"] or bool(start) != bool(a["flags"]):
            raise RuntimeError(f"Pulse missed its first eligible window: {a}")
        if start and not (a["cosine"] < -0.8 and a["share"] > 0.55):
            raise RuntimeError(f"Invalid reversal trigger: {a}")
    elif mode == "observe":
        if start or a["count"]:
            raise RuntimeError("Unexpected pulse in logging control")
    elif mode == "fixed":
        if start != 386:
            raise RuntimeError("Fixed pulse start mismatch")
    elif start != rng.randint(first + 3, first + 48):
        raise RuntimeError(f"Random pulse start mismatch: {a}")
    if start == 0 and a["count"] == 0:
        return a
    if not (first + 3 <= start <= first + 48 and a["count"] == 2):
        raise RuntimeError(f"Pulse outside target interval: {a}")
    rate = pulse_scale(mode)
    for lr, actual, scale in zip(a["base"], a["applied"], (rate, rate, 1.0), strict=True):
        if not (math.isfinite(lr) and lr > 0 and math.isclose(actual, lr * scale, rel_tol=2e-7)):
            raise RuntimeError(f"Incorrect effective learning rate: {a}")
    return a


def moe_settings(env):
    """The MoE shape and Phase 4 knobs an arm runs with (unset = the pinned control's)."""
    aux_end = env.get("RTX_MOE_AUX_END")
    return dict(moe_experts=int(env.get("RTX_MOE_EXPERTS", "8")), moe_hidden=int(env.get("RTX_MOE_HIDDEN", "1024")),
                moe_shared=int(env.get("RTX_MOE_SHARED", "0")),
                moe_aux_end=None if aux_end is None else float(aux_end))


def proof_lines(env):
    """Start-up lines the arm's console log must hold: what the trainer actually built, not what was asked."""
    s = moe_settings(env)
    lines = [f"RTX_MOE pr=422 experts={s['moe_experts']} hidden={s['moe_hidden']} topk=1"]
    mode = env.get("RTX_ADAPTIVE_PULSE", "off")
    if mode != "off":
        windows = "361-410,518-567,609-658" if mode in MULTI else "361-410"
        lines.append(f"RTX_ADAPTIVE_PULSE mode={mode} layer=10 matrix=6 scale={pulse_scale(mode):.2f} duration=2 window={windows}")
    if s["moe_shared"]:
        lines.append(f"RTX_MOE_SHARED hidden={s['moe_shared']} layers=1,3,5,6")
    if s["moe_aux_end"] is not None:
        lines.append(f"RTX_MOE_AUX start=0.01 end={s['moe_aux_end']:g} schedule=linear")
    if env.get("RTX_MLP_GROWTH") == "1":
        lines.append("RTX_MLP_GROWTH width=2048 full=2816 first_full_update=596")
    if env.get("RTX_MOE_INTERVAL") == "2":
        lines.append("RTX_MOE_INTERVAL bank=moe_bank interval=2 reduction=mean")
    if env.get("RTX_MOE_FUSED_ACCUM") == "1":
        lines.append("RTX_MOE_FUSED_ACCUM enabled=1 rounding=bf16 sum=fp32")
    if env.get("RTX_MOE_ANVIL", "off") != "off":
        lines.append(f"RTX_MOE_ANVIL mode={env['RTX_MOE_ANVIL']} matrices=80 shape=1024x768")
    return lines


def paired_deltas(baseline, candidate):
    return dict(loss_delta=candidate["final_val_loss"] - baseline["final_val_loss"],
                seconds_delta=candidate["training_seconds"] - baseline["training_seconds"],
                time_change_percent=100 * (candidate["training_seconds"] / baseline["training_seconds"] - 1))


def pulse_windows(arm):
    first = arm["pulse"]
    return [first, *first.get("later", [])]


def sweep_result(report):
    """Local changes vs logging-only on the same batches. Trigger batch precedes its update."""
    control = report["observe"]
    results = {}
    for key in ("candidate", "random", *EXTRAS):
        arm = report[key]
        mode = arm["pulse"]["mode"]
        rows = pulse_windows(arm)
        starts = [row["start"] for row in rows]
        local = []
        for row, ref in zip(rows, pulse_windows(control)):
            if not row["start"]:
                continue
            first = row["first"]
            i = row["start"] - first + 1
            losses = f"loss_from_{first - 1}"
            diff = [x - y for x, y in zip(row[losses], ref[losses], strict=True)]
            pre = sum(diff[i-3:i+1]) / 4
            local.append(dict(start=row["start"], pre4=pre,
                              **{f"next{h}": sum(diff[i+1:i+1+h]) / h for h in (4, 8, 16)}))
        stock = paired_deltas(report["baseline"], arm)
        observed = paired_deltas(control, arm)["loss_delta"]
        results[mode] = dict(**stock, vs_observe=observed, starts=starts, local=local)
        print(f"PULSE_ARM seed={report['seed']} mode={mode} starts={','.join(map(str, starts))} "
              f"vs_stock={stock['loss_delta']:+.6f} vs_observe={observed:+.6f} "
              f"time_change={stock['time_change_percent']:+.3f}%", flush=True)
    for left, right in (("adaptive", "random"), ("adaptive", "fixed"), ("repeat", "random3")):
        a, b = results[left], results[right]
        pairs = list(zip(a["starts"], b["starts"], strict=True))
        timing = ("miss" if any(not x for x, y in pairs) else
                  "overlap" if any(abs(x - y) < 2 for x, y in pairs) else "separate")
        print(f"PULSE_TIMING seed={report['seed']} {left}_vs_{right} timing={timing} "
              f"loss_delta={a['loss_delta'] - b['loss_delta']:+.6f}", flush=True)
    return results


def sweep_summary(completed):
    results = {}
    n = len(completed)
    for mode in completed[0]["sweep"]:
        rows = [r["sweep"][mode] for r in completed]
        avg = {k: sum(row[k] for row in rows) / n for k in ("loss_delta", "vs_observe", "time_change_percent")}
        wins = sum(r["loss_delta"] < 0 for r in rows)
        fired = sum(sum(bool(s) for s in r["starts"]) for r in rows)
        results[mode] = dict(**avg, wins=wins, pulses=fired)
        print(f"PULSE_SWEEP mode={mode} pulses={fired} mean_vs_stock={avg['loss_delta']:+.6f} "
              f"mean_vs_observe={avg['vs_observe']:+.6f} lower_than_stock={wins}/{n} "
              f"time_change={avg['time_change_percent']:+.3f}%", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-baseline", action="store_true", help="Smoke-test the pinned control first.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[999])
    parser.add_argument("--alternate-order", action="store_true", help="Run candidate first on even-numbered pairs.")
    parser.add_argument("--pulse-control", action="store_true", help="Add an equal random pulse within each seed.")
    parser.add_argument("--pulse-sweep", action="store_true", help="Add all six exploratory pulse modes.")
    parser.add_argument("--label", help="W&B experiment label; default: branch name without experiment/.")
    parser.add_argument("--candidate-env", action="append", default=[], metavar="KEY=VALUE",
                        help="RTX_* setting for the gates and the candidate arm only (repeatable).")
    args = parser.parse_args()
    candidate_env = dict(item.split("=", 1) for item in args.candidate_env if "=" in item)
    if len(candidate_env) != len(args.candidate_env) or not all(
            k.startswith("RTX_") or k == SCHEDULED for k in candidate_env):
        parser.error(f"--candidate-env takes RTX_KEY=VALUE or {SCHEDULED}=<n>")
    if SCHEDULED in candidate_env and not (candidate_env[SCHEDULED].isdigit()
                                           and 0 < int(candidate_env[SCHEDULED]) <= FULL_SCHEDULED):
        parser.error(f"{SCHEDULED}: an integer from 1 to {FULL_SCHEDULED}")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("seeds must be distinct nonnegative integers")
    if args.pulse_sweep and not args.pulse_control:
        parser.error("--pulse-sweep requires --pulse-control")
    if args.pulse_control and candidate_env != {"RTX_ADAPTIVE_PULSE": "adaptive"}:
        parser.error("--pulse-control needs exactly --candidate-env RTX_ADAPTIVE_PULSE=adaptive")
    experiment = git("branch", "--show-current")
    if not experiment or experiment == BASELINE:
        raise RuntimeError(f"Expected an experiment branch. Current checkout: {experiment or 'detached HEAD'}")
    require_clean()
    label = args.label or experiment.removeprefix("experiment/")
    if not LABEL.fullmatch(label) or label.startswith("baseline"):
        raise RuntimeError(f"Invalid W&B label {label!r}: lowercase letters, digits, '.', '-'; not baseline*.")
    if git("rev-parse", BASELINE) != BASELINE_COMMIT:
        raise RuntimeError(f"Local {BASELINE} is not the pinned {BASELINE_COMMIT[:7]}; do not move it silently.")
    candidate_commit = git("rev-parse", "HEAD")
    if candidate_commit == BASELINE_COMMIT or git("merge-base", BASELINE, "HEAD") != BASELINE_COMMIT:
        raise RuntimeError("Candidate must be a new commit descending from the frozen baseline.")
    if args.check_baseline:
        try:
            switch_to(BASELINE, BASELINE_COMMIT)
            smoke(args.seeds[0], run_env(args.seeds[0]))
        finally:
            git("switch", experiment)
        if git("rev-parse", "HEAD") != candidate_commit:
            raise RuntimeError("Candidate changed during the baseline smoke test")
        require_clean()
    smoke(args.seeds[0], run_env(args.seeds[0]) | candidate_env)
    folder = ROOT / "logs" / "pairs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    completed = []
    for index, seed in enumerate(args.seeds):
        names = pair_names(label, seed)
        order = ["baseline", "candidate"]
        if args.pulse_control:
            order.append("random")
            names["random"] = f"{label}-random-1gpu-seed-{seed}"
        if args.pulse_sweep:
            order.extend(EXTRAS)
            names.update({k: f"{label}-{k}-1gpu-seed-{seed}" for k in EXTRAS})
        if args.alternate_order and index % 2:
            order.reverse()
        report = dict(experiment=experiment, label=label, seed=seed, status="running", order=order,
                      candidate_env=candidate_env,
                      settings={k: v for k, v in run_env(seed).items() if k.startswith("RTX_") or k in ("TRAIN_SEED", "PORTABLE")})
        path = folder / f"seed-{seed}.json"
        try:
            for arm in order:
                if arm == "baseline":
                    report[arm] = run_arm(BASELINE, BASELINE_COMMIT, seed, run_env(seed))
                elif arm != "candidate":
                    report[arm] = run_arm(experiment, candidate_commit, seed,
                                          run_env(seed) | {"RTX_ADAPTIVE_PULSE": arm})
                else:
                    report[arm] = run_arm(experiment, candidate_commit, seed, run_env(seed) | candidate_env)
                path.write_text(json.dumps(report, indent=2) + "\n")
            report.update(paired_deltas(report["baseline"], report["candidate"]), status="complete")
            if args.pulse_control:
                adaptive, placebo = report["candidate"], report["random"]
                start, other = adaptive["pulse"]["start"], placebo["pulse"]["start"]
                timing = "miss" if not start else "collision" if start == other else "distinct"
                report.update(timing=timing, vs_random=paired_deltas(placebo, adaptive))
                if start:
                    # Matched printed updates. The trigger batch loss precedes its optimizer update.
                    left = adaptive["pulse"]["loss_from_360"]
                    right = placebo["pulse"]["loss_from_360"]
                    report["local_vs_random"] = {
                        str(h): sum(left[i] - right[i] for i in range(start - 359, start - 359 + h)) / h
                        for h in (4, 8, 16)
                    }
                print(f"PULSE_RESULT seed={seed} adaptive_start={start} random_start={other} timing={timing} "
                      f"random_loss={placebo['final_val_loss']:.6f} random_s={placebo['training_seconds']:.3f} "
                      f"vs_stock={report['loss_delta']:+.6f} vs_random={report['vs_random']['loss_delta']:+.6f} "
                      f"next8_vs_random={report.get('local_vs_random', {}).get('8', 'NA')}",
                      flush=True)
            if args.pulse_sweep:
                report["sweep"] = sweep_result(report)
        except BaseException as exc:
            report.update(status="failed", error=str(exc))
            raise
        finally:
            git("switch", experiment)
            # Every finished arm is imported under its pair name, also when the other arm failed.
            for arm in names:
                if arm in report:
                    report[arm].update(wandb_name=names[arm],
                                       wandb_uploaded=upload(report[arm], names[arm], run_env(seed)))
            path.write_text(json.dumps(report, indent=2) + "\n")
            print(f"PAIR_RESULT {path}", flush=True)
        completed.append(report)
        base, cand = report["baseline"], report["candidate"]
        print(f"PAIR_COMPLETE seed={seed} baseline_loss={base['final_val_loss']:.6f} "
              f"candidate_loss={cand['final_val_loss']:.6f} loss_delta={report['loss_delta']:+.6f} "
              f"baseline_s={base['training_seconds']:.3f} candidate_s={cand['training_seconds']:.3f} "
              f"seconds_delta={report['seconds_delta']:+.3f} time_change={report['time_change_percent']:+.3f}% "
              f"wandb={names['baseline']},{names['candidate']}", flush=True)

    summary = dict(seeds=args.seeds, orders=[r["order"] for r in completed], label=label,
                   mean_loss_delta=sum(r["loss_delta"] for r in completed) / len(completed),
                   mean_seconds_delta=sum(r["seconds_delta"] for r in completed) / len(completed),
                   mean_time_change=sum(r["time_change_percent"] for r in completed) / len(completed),
                   lower_loss=sum(r["loss_delta"] < 0 for r in completed),
                   faster=sum(r["seconds_delta"] < 0 for r in completed))
    if args.pulse_control:
        delta = sum(r["vs_random"]["loss_delta"] for r in completed) / len(completed)
        distinct = sum(r["timing"] == "distinct" for r in completed)
        wins = sum(r["loss_delta"] < 0 and r["vs_random"]["loss_delta"] < 0 for r in completed)
        passed = len(completed) >= 2 and distinct == wins == len(completed) and summary["mean_loss_delta"] < -.002
        summary.update(mean_vs_random=delta, distinct=distinct, lower_than_both=wins, screen_passed=passed)
        print(f"PULSE_SUMMARY distinct={distinct}/{len(completed)} lower_than_both={wins}/{len(completed)} "
              f"mean_vs_stock={summary['mean_loss_delta']:+.6f} mean_vs_random={delta:+.6f} "
              f"screen={'PASS' if passed else 'MISS'}", flush=True)
    if args.pulse_sweep:
        summary["sweep"] = sweep_summary(completed)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.pulse_sweep:
        from zipfile import ZipFile, ZIP_DEFLATED
        bundle = ROOT / "logs" / f"pulse-sweep-{folder.name}.zip"
        with ZipFile(bundle, "x", ZIP_DEFLATED) as out:
            for path in sorted(folder.glob("*.json")):
                out.write(path, path.name)
        print(f"PULSE_BUNDLE {bundle}", flush=True)
    print(f"PAIRED_SUMMARY label={label} seeds={','.join(map(str, args.seeds))} "
          f"mean_loss_delta={summary['mean_loss_delta']:+.6f} "
          f"mean_seconds_delta={summary['mean_seconds_delta']:+.3f} "
          f"mean_time_change={summary['mean_time_change']:+.3f}% "
          f"lower_loss={summary['lower_loss']}/{len(completed)} faster={summary['faster']}/{len(completed)}",
          flush=True)


if __name__ == "__main__":
    main()
