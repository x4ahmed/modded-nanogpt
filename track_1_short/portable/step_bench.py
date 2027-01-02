"""RTX_STEP_BENCH=1: timed blocks of complete #466 training steps, one per stage, for each QKV arm (analysis/fp8-overhead-466,
docs/fp8-overhead-466.md). train_gpt_rtx.py calls run() after its warmup instead of the trials; nothing here runs
otherwise.

Arms: orig, direct, cached, bf16 (RTX_QKV_IMPL values, portable/qkv_impl.py) and noplan (orig's QKV, and every
selected_mm call in the model, QKV, dense MLP, lm_head and sampled head, runs torch._scaled_mm without cuBLASLt planning;
portable/lt_audit.py; bitwise the same arithmetic).

Protocol. Blocks: RTX_STEP_BENCH_BLOCK consecutive steps (default 4: two Adam and two non-Adam steps) from the middle of
each schedule stage, each step the trainer's own train_step (all 8 rank slices as microbatches, gradient accumulation,
the optimizer step, table events, the fp8 cache refresh). Data: each block's steps read the training data's first
batches at that stage's batch size and sequence length, fetched once, the same for every arm and round. Before every
block: the trial loop's reset (the model and optimizer states saved after the warmup, the tables, the fp8 caches, the
RNG state), so every arm starts each block from the identical state. Warmup: every arm runs every block once untimed
(its graphs compile, its plans build). Then RTX_STEP_BENCH_ROUNDS rounds (default 5), each in a new random arm order
(RTX_STEP_BENCH_SEED): synchronize, time the block's steps end to end, synchronize. The losses are read after the clock.
After the rounds, untimed: an audit of selected_lt on orig (calls, paths, host time by shape), the weight-cache refresh
timed alone, and one profiled step per arm on two blocks (GPU busy/idle, kernels, CPU op time; portable/trace_stats.py).

Checks (a failure fails the run): every loss finite; the model parameters finite after each arm's last block; arms
other than orig and noplan compiled new graphs (the knob reached the compiled model) and noplan none; for direct, cached
and noplan, every step whose loss orig reproduces bitwise across its rounds (at least the first step of a block, a
forward from the identical state, when the forward is deterministic) gives orig's loss bitwise (steps where orig itself
varies are reported against orig's range, not judged: see equivalence()); bf16's first step differs from orig's (its
numerics are reported, not judged).
"""
import gc
import json
import math
import os
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

ARMS = ("orig", "direct", "cached", "bf16", "noplan")
ENABLED = os.environ.get("RTX_STEP_BENCH") == "1"


def settings(env=None):
    env = os.environ if env is None else env
    arms = tuple(a.strip() for a in env.get("RTX_STEP_BENCH_ARMS", ",".join(ARMS)).split(",") if a.strip())
    if not arms or arms[0] != "orig" or len(set(arms)) != len(arms) or any(a not in ARMS for a in arms):
        raise ValueError(f"RTX_STEP_BENCH_ARMS must start with orig and name distinct arms of {ARMS}, got {arms}")
    rounds = int(env.get("RTX_STEP_BENCH_ROUNDS", "5"))
    block = int(env.get("RTX_STEP_BENCH_BLOCK", "4"))
    if rounds < 2 or block < 2:
        raise ValueError("RTX_STEP_BENCH_ROUNDS and RTX_STEP_BENCH_BLOCK must be >= 2")
    return {"arms": arms, "rounds": rounds, "block": block, "seed": int(env.get("RTX_STEP_BENCH_SEED", "0")),
            "profile_stages": tuple(int(s) for s in env.get("RTX_STEP_BENCH_PROFILE_STAGES", "1,2").split(",") if s),
            "keep_traces": env.get("RTX_STEP_BENCH_KEEP_TRACES") == "1"}


def arm_impl(arm):
    return "orig" if arm == "noplan" else arm


def blocks(boundaries, block_len):
    """One block per stage: block_len consecutive steps (fewer if the stage is shorter) centred in the stage."""
    out = []
    for index, (lo, hi) in enumerate(boundaries):
        n = min(block_len, hi - lo)
        start = lo + (hi - lo - n) // 2
        out.append({"stage": index, "lo": lo, "hi": hi, "steps": list(range(start, start + n))})
    return out


def per_run_seconds(ms_per_step_by_stage, boundaries):
    """Seconds per run: each stage's measured ms per step times its number of steps."""
    return sum(ms_per_step_by_stage[i] * (hi - lo) for i, (lo, hi) in enumerate(boundaries)) / 1000


def equivalence(orig_rounds, arm_rounds):
    """orig_rounds / arm_rounds: per round, one block's per-step losses, every round from the identical state. For an
    arm that must compute orig's arithmetic: at every step where orig reproduces its own loss bitwise in all its rounds,
    the arm must give that loss bitwise in all its rounds (ok). Steps where orig itself varies (nondeterministic
    reductions in the backward) cannot be judged bitwise: there the arm's losses are reported against orig's own range
    (inside_orig_range), not judged. testable: at least one step was judged."""
    ref = orig_rounds[0]
    steps = range(len(ref))
    orig_bitwise = [all(r[i] == ref[i] for r in orig_rounds) for i in steps]
    arm_bitwise = [all(r[i] == ref[i] for r in arm_rounds) for i in steps]
    lo = [min(r[i] for r in orig_rounds) for i in steps]
    hi = [max(r[i] for r in orig_rounds) for i in steps]
    med = [statistics.median(r[i] for r in orig_rounds) for i in steps]
    return {"ok": all(a for o, a in zip(orig_bitwise, arm_bitwise) if o), "testable": any(orig_bitwise),
            "orig_bitwise": orig_bitwise, "arm_bitwise": arm_bitwise,
            "inside_orig_range": [all(lo[i] <= r[i] <= hi[i] for r in arm_rounds) for i in steps],
            "orig_range": [hi[i] - lo[i] for i in steps],
            "max_dev_from_orig_median": [max(abs(r[i] - med[i]) for r in arm_rounds) for i in steps]}


def spread(values):
    med = statistics.median(values)
    return {"median": med, "min": min(values), "max": max(values), "n": len(values),
            "cv": (statistics.pstdev(values) / med) if med else 0.0}


@dataclass
class Context:
    trainer: object            # train_gpt_rtx.Trainer
    training_manager: object
    schedule: object
    uncompiled: object         # the GPT module
    reset: object              # callable: the trial loop's state reset
    tables: object             # LocalTables for the train steps
    train_files: str
    out_dir: Path
    print0: object


def run(ctx: Context) -> bool:
    import torch
    import torch._dynamo

    from track_1_short.perf.kernels import selected_lt
    from track_1_short.portable import qkv_impl, qkv_impl_gpu, trace_stats
    from track_1_short.portable.data import RankSliceLoader
    from track_1_short.portable.lt_audit import LtAudit

    cfg = settings()
    say = lambda msg: ctx.print0("STEP_BENCH " + msg, console=True)  # noqa: E731
    for attr, value in (("recompile_limit", 1024), ("cache_size_limit", 1024), ("accumulated_recompile_limit", 65536),
                        ("accumulated_cache_size_limit", 65536)):
        if hasattr(torch._dynamo.config, attr):
            setattr(torch._dynamo.config, attr, value)
    tm, trainer, um = ctx.training_manager, ctx.trainer, ctx.uncompiled
    boundaries = [tuple(b) for b in ctx.schedule.boundaries]
    bl = blocks(boundaries, cfg["block"])
    loader = RankSliceLoader(ctx.train_files)
    for b in bl:
        stage, _ = ctx.schedule.lookup(b["steps"][0])
        b["batch_size"], b["seq_len"] = stage.batch_size, stage.train_max_seq_len
        b["slices"] = {s: loader.next_step(stage.batch_size, stage.train_max_seq_len) for s in b["steps"]}
    del loader
    say(f"start arms={','.join(cfg['arms'])} rounds={cfg['rounds']} blocks="
        + ";".join(f"stage{b['stage']}:{b['steps'][0]}-{b['steps'][-1]}" for b in bl))
    audit = LtAudit(selected_lt)

    def select(arm):
        qkv_impl.set_impl(arm_impl(arm))
        if arm == "noplan":
            if not audit.installed:
                audit.install()
            audit.noplan = True
        else:
            audit.noplan = False
            audit.uninstall()

    def run_block(b, steps=None):
        losses = []
        for step in (steps or b["steps"]):
            tm.advance_schedule(step)
            tm.optimizer.monitor.step = step
            losses.append(trainer.train_step(step, b["slices"][step], ctx.tables))
        return losses

    def prepare(arm):
        select(arm)
        ctx.reset()
        gc.collect()
        torch.cuda.synchronize()

    def timed(arm, b):
        prepare(arm)
        torch.cuda.reset_peak_memory_stats()
        gc.disable()
        start = time.perf_counter()
        losses = run_block(b)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000 / len(b["steps"])
        gc.enable()
        return ms, [float(x) for x in losses], torch.cuda.max_memory_allocated()

    def unique_graphs():
        return int(torch._dynamo.utils.counters["stats"].get("unique_graphs", 0))

    failures = []
    result = {"settings": {k: v for k, v in cfg.items()}, "blocks": [{k: v for k, v in b.items() if k != "slices"}
                                                                     for b in bl],
              "boundaries": boundaries, "arms": {}}

    # ---- warmup: every arm, every block, untimed ----
    for arm in cfg["arms"]:
        before = unique_graphs()
        for b in bl:
            ms, losses, _ = timed(arm, b)
            if not all(map(math.isfinite, losses)):
                failures.append(f"warmup {arm} stage {b['stage']}: non-finite loss {losses}")
        new = unique_graphs() - before
        result["arms"][arm] = {"new_graphs": new, "ms": {b["stage"]: [] for b in bl}, "losses": {b["stage"]: [] for b in bl},
                               "peak_bytes": {b["stage"]: [] for b in bl}}
        say(f"warm arm={arm} new_graphs={new}")
        if arm in ("direct", "cached", "bf16") and new == 0:
            failures.append(f"{arm}: no new graphs compiled, so the knob did not reach the compiled model")
        if arm == "noplan" and new != 0:
            failures.append(f"noplan compiled {new} new graphs (it must run orig's graphs)")

    # ---- timed rounds ----
    rng = random.Random(cfg["seed"])
    for r in range(cfg["rounds"]):
        order = list(cfg["arms"])
        rng.shuffle(order)
        for arm in order:
            for b in bl:
                ms, losses, peak = timed(arm, b)
                slot = result["arms"][arm]
                slot["ms"][b["stage"]].append(ms)
                slot["losses"][b["stage"]].append(losses)
                slot["peak_bytes"][b["stage"]].append(peak)
                if not all(map(math.isfinite, losses)):
                    failures.append(f"round {r} {arm} stage {b['stage']}: non-finite loss {losses}")
                if r == cfg["rounds"] - 1 and b is bl[-1]:
                    bad = [n for n, p in um.named_parameters() if not bool(torch.isfinite(p).all())]
                    if bad:
                        failures.append(f"{arm}: non-finite parameters after its last block: {bad[:5]}")
            say(f"round={r} arm={arm} ms/step " + " ".join(
                f"s{b['stage']}={result['arms'][arm]['ms'][b['stage']][-1]:.1f}" for b in bl))
    if cfg["arms"][0] != "orig":
        failures.append("orig must be measured")

    # ---- per arm: seconds per run, equivalence ----
    orig = result["arms"]["orig"]
    for arm, slot in result["arms"].items():
        med = {b["stage"]: statistics.median(slot["ms"][b["stage"]]) for b in bl}
        slot["ms_summary"] = {b["stage"]: spread(slot["ms"][b["stage"]]) for b in bl}
        slot["seconds_per_run"] = per_run_seconds(med, boundaries)
        slot["peak_gib"] = max(max(v) for v in slot["peak_bytes"].values()) / 2 ** 30
        if arm == "orig":
            continue
        verdicts = {}
        for b in bl:
            o, a = orig["losses"][b["stage"]], slot["losses"][b["stage"]]
            if arm == "bf16":
                diffs = [abs(x[i] - o[0][i]) / abs(o[0][i]) for x in a for i in range(len(x))]
                verdicts[b["stage"]] = {"first_differs": all(x[0] != o[0][0] for x in a), "max_rel_diff": max(diffs),
                                        "first_rel_diff": abs(a[0][0] - o[0][0]) / abs(o[0][0])}
                if not verdicts[b["stage"]]["first_differs"]:
                    failures.append(f"bf16 stage {b['stage']}: first-step loss equals orig's bitwise (knob not active?)")
            else:
                verdicts[b["stage"]] = equivalence(o, a)
                v = verdicts[b["stage"]]
                if not v["ok"]:
                    failures.append(f"{arm} stage {b['stage']}: a loss orig reproduces bitwise differs "
                                    f"(orig {v['orig_bitwise']}, {arm} {v['arm_bitwise']})")
                say(f"equiv arm={arm} stage={b['stage']} testable={int(v['testable'])} orig_bitwise="
                    + "".join("1" if x else "0" for x in v["orig_bitwise"]) + " arm_bitwise="
                    + "".join("1" if x else "0" for x in v["arm_bitwise"]) + " inside_orig_range="
                    + "".join("1" if x else "0" for x in v["inside_orig_range"]))
        slot["equivalence"] = verdicts
        slot["saved_s"] = orig["seconds_per_run"] - slot["seconds_per_run"]
        say(f"arm={arm} s/run={slot['seconds_per_run']:.2f} saved={slot['saved_s']:+.2f} vs orig "
            f"{orig['seconds_per_run']:.2f} peak={slot['peak_gib']:.2f}GiB")

    # ---- audit of selected_lt on orig (untimed) ----
    audit_rows = {}
    select("orig")
    audit.install()
    audit.audit = True
    for b in bl:
        ctx.reset()
        torch.cuda.synchronize()
        audit.reset()
        run_block(b)
        torch.cuda.synchronize()
        audit_rows[b["stage"]] = audit.report(per=len(b["steps"]))
    audit.audit = False
    audit.uninstall()
    result["audit_per_step"] = audit_rows
    result["cached_plans"] = qkv_impl_gpu.plan_report()

    # ---- weight-cache refresh, timed alone (eager, as train_step calls it) ----
    prepare("orig")
    refresh = {}
    for name, fn in (("quantize_attn_fp8", um.quantize_attn_fp8), ("build_moe_cols", um.build_moe_cols),
                     ("quantize_mlp_fp8(lm=False)", lambda: um.quantize_mlp_fp8(refresh_lm=False)),
                     ("quantize_mlp_fp8(lm=True)", lambda: um.quantize_mlp_fp8(refresh_lm=True))):
        fn()
        torch.cuda.synchronize()
        hosts, gpus = [], []
        for _ in range(20):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            t0 = time.perf_counter()
            fn()
            hosts.append((time.perf_counter() - t0) * 1000)
            e1.record()
            e1.synchronize()
            gpus.append(e0.elapsed_time(e1))
        refresh[name] = {"host_ms": statistics.median(hosts), "wall_ms": statistics.median(gpus)}
    result["refresh"] = refresh

    # ---- one profiled step per arm (untimed) ----
    trace_dir = ctx.out_dir / "step_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    profiles = {}
    for arm in cfg["arms"]:
        for b in bl:
            if b["stage"] not in cfg["profile_stages"]:
                continue
            prepare(arm)
            path = trace_dir / f"{arm}-stage{b['stage']}.json"
            step = b["steps"][0]
            stats = trace_stats.profile_fn(lambda: run_block(b, [step]), 1, path, warm=0)
            stats["cpu_ops"] = {k: v for k, v in sorted(stats["cpu_ops"].items(), key=lambda kv: -kv[1]["us"])[:40]}
            profiles[f"{arm}/stage{b['stage']}"] = stats
            if not cfg["keep_traces"]:
                path.unlink()
            say(f"profile arm={arm} stage={b['stage']} window={stats['window_us'] / 1000:.1f}ms "
                f"busy={stats['busy_us'] / 1000:.1f}ms idle={stats['idle_frac']:.3f} kernels={stats['kernels']:.0f}")
    result["profiles"] = profiles
    select("orig")

    result["failures"] = failures
    out = ctx.out_dir / "step_bench.json"
    out.write_text(json.dumps(result, indent=1, default=str))
    for f in failures:
        say("FAIL " + f)
    say(f"done status={'pass' if not failures else 'fail'} out={out}")
    return not failures
