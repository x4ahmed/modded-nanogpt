"""RTX_STEP_BENCH=1: complete #466 training steps, timed per QKV arm on every distinct workload of the real schedule
(analysis/fp8-overhead-466, docs/fp8-overhead-466.md). train_gpt_rtx.py calls run() after its warmup instead of the
trials; nothing here runs otherwise.

Arms: orig, direct, cached, bf16 (RTX_QKV_IMPL values, portable/qkv_impl.py) and noplan (orig's QKV, and every
selected_mm call in the model, QKV, dense MLP, lm_head and sampled head, runs torch._scaled_mm without cuBLASLt planning;
portable/lt_audit.py; bitwise the same arithmetic).

Workloads (workloads()). Every step of the 1,463 falls in one class by what changes its work: stage (batch, sequence
length, microbatches), sampled-softmax width P and whether the step is stratified, Adam or not, n-gram / value-embed table
event or not, embed untied (after the split step) or not, the attention windows, and the fp8 bootstrap (the first
FP8_EXACT_SCALE_CALLS refreshes use exact scales). One representative step per class (its middle step) is timed; a run's
seconds are each class's median ms times its number of steps. RTX_STEP_BENCH_CLASSES=per-stage (the smoke) times only
each stage's most frequent class and reports the covered fraction, with no per-run total.

State (chains()). A class's representative step is timed from the state the real schedule reaches there: from the
trial loop's post-warmup reset the trainer runs (orig, untimed) the RTX_STEP_BENCH_PRIME steps before it, or continues
the previous class's chain when that is shorter, so the fp8 delayed scaling is past its bootstrap (or inside it, for the
bootstrap classes, whose chains start at step 0), the embed is untied after the split step, the table-event gradients
have their period's steps behind them and the optimizer has state. Then one Snapshot (portable/state_snapshot.py) of
the whole training state; every run of every arm starts from it. The weights are the post-warmup initial weights plus
the priming steps, not a trained model's (no full training run: the step's work does not depend on the weight values,
except through data-dependent routing, which is reported as a limit). Checks at each snapshot: the fp8 bootstrap
counter and the embed split agree with the class (a failure otherwise).

Protocol per class: the primed state's own step (orig, untimed; the fidelity sample), every other arm's step once
untimed (compiles, plans), then RTX_STEP_BENCH_ROUNDS rounds, each in a new random arm order (RTX_STEP_BENCH_SEED):
restore, synchronize, time the step end to end, synchronize. Each sample: the loss and a fingerprint of the result
(fp64 sum and sum of squares over all parameters and over the n-gram table). Then untimed: a selected_lt audit on orig
(calls, paths, host time by shape), and one profiled step per arm for each stage in RTX_STEP_BENCH_PROFILE_STAGES (that
stage's most frequent class). At the end the weight-cache refresh is timed alone.

Checks (a failure fails the run): every sample finite (loss, parameters, table); no graph compiled inside the clock;
direct, cached and bf16 compiled new graphs (the knob reached the compiled model) and noplan none; the snapshot
reproduces the primed state (compare() of the fidelity sample against orig's samples does not fail); direct, cached
and noplan give orig's results (compare() per class: 'pass' when every component orig reproduces bitwise is matched
bitwise and every other one lies inside orig's noise band; 'fail' otherwise; 'inconclusive' when orig reproduced no
component bitwise, reported as such and never counted as a pass); bf16's loss differs from orig's (the knob is active;
its numerics are reported against orig's noise, not judged).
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
EQUIVALENT_ARMS = ("direct", "cached", "noplan")
ENABLED = os.environ.get("RTX_STEP_BENCH") == "1"
KEY_FIELDS = ("stage", "P", "stratified", "adam", "table_event", "untied", "windows", "bootstrap")
SAMPLE_FIELDS = ("loss", "param_sum", "param_sumsq", "table_sum", "table_sumsq")
BAND = 3.0   # an untestable component passes inside [min - BAND * range, max + BAND * range] of orig's samples


def settings(env=None):
    env = os.environ if env is None else env
    arms = tuple(a.strip() for a in env.get("RTX_STEP_BENCH_ARMS", ",".join(ARMS)).split(",") if a.strip())
    if not arms or arms[0] != "orig" or len(set(arms)) != len(arms) or any(a not in ARMS for a in arms):
        raise ValueError(f"RTX_STEP_BENCH_ARMS must start with orig and name distinct arms of {ARMS}, got {arms}")
    rounds = int(env.get("RTX_STEP_BENCH_ROUNDS", "5"))
    if rounds < 2:
        raise ValueError("RTX_STEP_BENCH_ROUNDS must be >= 2")
    prime = int(env.get("RTX_STEP_BENCH_PRIME", "24"))
    if prime < 1:
        raise ValueError("RTX_STEP_BENCH_PRIME must be >= 1")
    classes = env.get("RTX_STEP_BENCH_CLASSES", "all")
    if classes not in ("all", "per-stage"):
        raise ValueError(f"RTX_STEP_BENCH_CLASSES must be all or per-stage, got {classes!r}")
    if "RTX_STEP_BENCH_BLOCK" in env:
        raise ValueError("RTX_STEP_BENCH_BLOCK is gone: steps are timed per workload class (RTX_STEP_BENCH_CLASSES)")
    return {"arms": arms, "rounds": rounds, "prime": prime, "classes": classes,
            "seed": int(env.get("RTX_STEP_BENCH_SEED", "0")),
            "profile_stages": tuple(int(s) for s in env.get("RTX_STEP_BENCH_PROFILE_STAGES", "1,2").split(",") if s),
            "keep_traces": env.get("RTX_STEP_BENCH_KEEP_TRACES") == "1"}


def arm_impl(arm):
    return "orig" if arm == "noplan" else arm


def stage_of(step, boundaries):
    return next(i for i, (lo, hi) in enumerate(boundaries) if lo <= step < hi)


def workloads(total_steps, boundaries, counts, stratified, is_adam, is_update, split_step, window_sizes, exact_calls):
    """The schedule's distinct step workloads: [{id, key, steps, count, rep}], ordered by representative step (the
    middle step of the class). bootstrap: the step's fp8 refresh still uses exact scales (the refresh after step s is
    call s + 2 since the reset, exact while the count before it, s + 1, is below exact_calls)."""
    groups = {}
    for s in range(total_steps):
        key = (stage_of(s, boundaries), int(counts[s]), s in stratified, bool(is_adam(s)), bool(is_update(s)),
               s > split_step, tuple(int(w) for w in window_sizes(s)), s + 1 < exact_calls)
        groups.setdefault(key, []).append(s)
    ordered = sorted(groups.items(), key=lambda kv: kv[1][len(kv[1]) // 2])
    return [{"id": i, "key": {**dict(zip(KEY_FIELDS, key)), "windows": list(key[6])}, "steps": steps,
             "count": len(steps), "rep": steps[len(steps) // 2]} for i, (key, steps) in enumerate(ordered)]


def per_stage(classes):
    """Each stage's most frequent class (the smoke's subset), in representative-step order."""
    best = {}
    for c in classes:
        s = c["key"]["stage"]
        if s not in best or c["count"] > best[s]["count"]:
            best[s] = c
    return sorted(best.values(), key=lambda c: c["rep"])


def chains(classes, prime, split_step, exact_calls):
    """How each class's state is reached: [{id, rep, start, reset, origin}] in representative-step order. A chain
    resets to the post-warmup state at max(0, rep - prime) and runs the real steps up to rep, or continues from the
    previous class's rep when that is within the prime window. origin: the step the chain started from after its last
    reset. Raises if a class's state cannot be reached as the real run has it."""
    plan, pos, origin = [], None, None
    for c in sorted(classes, key=lambda c: c["rep"]):
        rep = c["rep"]
        start = max(0, rep - prime)
        if pos is not None and start <= pos <= rep:
            link = {"id": c["id"], "rep": rep, "start": pos, "reset": False, "origin": origin}
        else:
            origin = start
            link = {"id": c["id"], "rep": rep, "start": start, "reset": True, "origin": origin}
        key = c["key"]
        if key["bootstrap"] and link["origin"] != 0:
            raise ValueError(f"class {c['id']} (step {rep}) is in the fp8 bootstrap but its chain starts at {origin}")
        if not key["bootstrap"] and rep - link["origin"] + 1 < exact_calls:
            raise ValueError(f"class {c['id']} (step {rep}): {rep - link['origin']} priming steps leave the fp8 "
                             f"refresh in its bootstrap (needs {exact_calls - 1}); raise RTX_STEP_BENCH_PRIME")
        if key["untied"] and link["origin"] > split_step:
            raise ValueError(f"class {c['id']} (step {rep}) is after the embed split at {split_step} but its chain "
                             f"starts at {link['origin']}; raise RTX_STEP_BENCH_PRIME")
        plan.append(link)
        pos = rep
    return plan


def compare(orig, arm, band=BAND):
    """orig / arm: samples (equal-length float lists), every one from the identical state. Per component: testable when
    orig reproduced it bitwise in all its samples, and then the arm must match it bitwise; otherwise the arm's values
    must lie inside [min - band * range, max + band * range] of orig's (orig's measured noise). status: 'fail' if any
    component fails or any value is non-finite, else 'pass' if at least one component was testable, else
    'inconclusive' (nothing orig reproduces, so no bitwise statement is possible)."""
    comps = []
    for i in range(len(orig[0])):
        ov, av = [o[i] for o in orig], [a[i] for a in arm]
        finite = all(map(math.isfinite, ov + av))
        testable = finite and all(x == ov[0] for x in ov)
        lo, hi = min(ov), max(ov)
        span = hi - lo
        if not finite:
            ok, ratio = False, None
        elif testable:
            ok, ratio = all(x == ov[0] for x in av), None
        else:
            ok = all(lo - band * span <= x <= hi + band * span for x in av)
            med = statistics.median(ov)
            ratio = max(abs(x - med) for x in av) / span
        comps.append({"testable": testable, "ok": ok, "orig_range": span if finite else None,
                      "dev_over_range": ratio})
    status = "fail" if not all(c["ok"] for c in comps) else ("pass" if any(c["testable"] for c in comps)
                                                              else "inconclusive")
    return {"status": status, "testable": sum(c["testable"] for c in comps), "components": comps}


def arm_verdict(per_class):
    """An arm's verdict over its classes' compare() results: 'fail' if any class fails, 'pass' if all pass, else
    'inconclusive' (with the counts)."""
    counts = {s: sum(1 for v in per_class.values() if v["status"] == s) for s in ("pass", "inconclusive", "fail")}
    status = "fail" if counts["fail"] else ("pass" if counts["pass"] == len(per_class) else "inconclusive")
    return {"status": status, **counts}


def per_run_seconds(classes, ms_by_class, total_steps):
    """(seconds per run, covered fraction of the steps): each measured class's median ms x its steps; the seconds are
    None unless every step's class was measured."""
    covered = sum(c["count"] for c in classes if c["id"] in ms_by_class)
    seconds = sum(ms_by_class[c["id"]] * c["count"] for c in classes if c["id"] in ms_by_class) / 1000
    return (seconds if covered == total_steps else None), covered / total_steps, seconds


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
    is_update: object          # ngram_table.is_update_step
    train_files: str
    out_dir: Path
    print0: object


def run(ctx: Context) -> bool:
    import torch
    import torch._dynamo

    from track_1_short.model.gpt import FP8_EXACT_SCALE_CALLS
    from track_1_short.perf.kernels import selected_lt
    from track_1_short.portable import qkv_impl, qkv_impl_gpu, trace_stats
    from track_1_short.portable.data import RankSliceLoader
    from track_1_short.portable.lt_audit import LtAudit
    from track_1_short.portable.state_snapshot import Snapshot, fingerprint

    cfg = settings()
    say = lambda msg: ctx.print0("STEP_BENCH " + msg, console=True)  # noqa: E731
    for attr, value in (("recompile_limit", 1024), ("cache_size_limit", 1024), ("accumulated_recompile_limit", 65536),
                        ("accumulated_cache_size_limit", 65536)):
        if hasattr(torch._dynamo.config, attr):
            setattr(torch._dynamo.config, attr, value)
    tm, trainer, um, sch = ctx.training_manager, ctx.trainer, ctx.uncompiled, ctx.schedule
    boundaries = [tuple(b) for b in sch.boundaries]
    every = workloads(sch.total_steps, boundaries, trainer.sampled.counts, trainer.sampled.stratified_steps,
                      tm.is_adam_step, ctx.is_update, sch.split_step, sch.window_sizes, FP8_EXACT_SCALE_CALLS)
    chosen = every if cfg["classes"] == "all" else per_stage(every)
    plan = chains(chosen, cfg["prime"], sch.split_step, FP8_EXACT_SCALE_CALLS)
    by_id = {c["id"]: c for c in every}
    profile_ids = {c["id"] for c in per_stage(chosen) if c["key"]["stage"] in cfg["profile_stages"]}
    say(f"start arms={','.join(cfg['arms'])} rounds={cfg['rounds']} prime={cfg['prime']} classes={len(chosen)} of "
        f"{len(every)} (covering {sum(c['count'] for c in chosen)} of {sch.total_steps} steps) resets="
        f"{sum(link['reset'] for link in plan)} priming_steps={sum(link['rep'] - link['start'] for link in plan)}")

    loader = RankSliceLoader(ctx.train_files)

    def next_slices(step):
        stage, _ = sch.lookup(step)
        return loader.next_step(stage.batch_size, stage.train_max_seq_len)

    rep_slices = {c["id"]: next_slices(c["rep"]) for c in chosen}
    audit = LtAudit(selected_lt)
    params = [p for _, p in um.named_parameters()]

    def select(arm):
        qkv_impl.set_impl(arm_impl(arm))
        if arm == "noplan":
            if not audit.installed:
                audit.install()
            audit.noplan = True
        else:
            audit.noplan = False
            audit.uninstall()

    def step_once(step, slices):
        tm.advance_schedule(step)
        tm.optimizer.monitor.step = step
        return trainer.train_step(step, slices, ctx.tables)

    def sample(loss):
        return [float(loss)] + fingerprint(params, (trainer.ngram.table,))

    def unique_graphs():
        return int(torch._dynamo.utils.counters["stats"].get("unique_graphs", 0))

    snap = Snapshot((trainer, ctx.tables, tm))

    def from_snapshot(arm):
        select(arm)
        snap.restore()
        gc.collect()
        torch.cuda.synchronize()

    def timed(arm, c):
        from_snapshot(arm)
        torch.cuda.reset_peak_memory_stats()
        gc.disable()
        start = time.perf_counter()
        loss = step_once(c["rep"], rep_slices[c["id"]])
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
        gc.enable()
        return ms, sample(loss), torch.cuda.max_memory_allocated()

    failures = []
    result = {"settings": dict(cfg), "boundaries": boundaries, "total_steps": sch.total_steps,
              "classes": every, "measured": [c["id"] for c in chosen], "plan": plan, "arms": {}, "fidelity": {},
              "state": {}, "audit_per_step": {}, "profiles": {}}
    slots = {arm: {"new_graphs": 0, "ms": {}, "samples": {}, "peak_bytes": {}} for arm in cfg["arms"]}
    rng = random.Random(cfg["seed"])
    trace_dir = ctx.out_dir / "step_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    pos = None
    bench_start = time.perf_counter()
    for n, link in enumerate(plan):
        c = by_id[link["id"]]
        cid, rep = c["id"], c["rep"]
        # ---- reach the class's state: orig, untimed ----
        select("orig")
        if link["reset"]:
            ctx.reset()
            pos = link["start"]
        assert pos == link["start"], (pos, link)
        g0 = unique_graphs()
        for step in range(pos, rep):
            step_once(step, next_slices(step))
        torch.cuda.synchronize()
        pos = rep
        state = {"mlp_quantize_calls": int(um.mlp_quantize_calls), "split_embed": bool(tm.optimizer.split_embed),
                 "steps_since_reset": rep - link["origin"]}
        result["state"][cid] = state
        if (state["mlp_quantize_calls"] < FP8_EXACT_SCALE_CALLS) != c["key"]["bootstrap"]:
            failures.append(f"class {cid} step {rep}: fp8 refresh counter {state['mlp_quantize_calls']} does not match "
                            f"bootstrap={c['key']['bootstrap']}")
        if state["split_embed"] != c["key"]["untied"]:
            failures.append(f"class {cid} step {rep}: optimizer split_embed={state['split_embed']} but "
                            f"untied={c['key']['untied']}")
        snap.capture()
        if n == 0:
            result["snapshot_gib"] = snap.nbytes / 2 ** 30
        # ---- the primed state's own step (fidelity), then every other arm once (compiles, plans) ----
        direct = sample(step_once(rep, rep_slices[cid]))
        torch.cuda.synchronize()
        slots["orig"]["new_graphs"] += unique_graphs() - g0
        for arm in cfg["arms"][1:]:
            g0 = unique_graphs()
            from_snapshot(arm)
            warm = sample(step_once(rep, rep_slices[cid]))
            torch.cuda.synchronize()
            slots[arm]["new_graphs"] += unique_graphs() - g0
            if not all(map(math.isfinite, warm)):
                failures.append(f"warmup {arm} class {cid}: non-finite {dict(zip(SAMPLE_FIELDS, warm))}")
        # ---- timed rounds ----
        g0 = unique_graphs()
        for r in range(cfg["rounds"]):
            order = list(cfg["arms"])
            rng.shuffle(order)
            for arm in order:
                ms, smp, peak = timed(arm, c)
                slot = slots[arm]
                slot["ms"].setdefault(cid, []).append(ms)
                slot["samples"].setdefault(cid, []).append(smp)
                slot["peak_bytes"].setdefault(cid, []).append(peak)
                if not all(map(math.isfinite, smp)):
                    failures.append(f"round {r} {arm} class {cid}: non-finite {dict(zip(SAMPLE_FIELDS, smp))}")
        if unique_graphs() != g0:
            failures.append(f"class {cid}: {unique_graphs() - g0} graphs compiled inside the timed rounds")
        orig_samples = slots["orig"]["samples"][cid]
        fid = compare(orig_samples, [direct])
        result["fidelity"][cid] = fid
        if fid["status"] == "fail":
            failures.append(f"class {cid}: the restored snapshot does not reproduce the primed state "
                            f"(primed {direct}, restored {orig_samples})")
        # ---- selected_lt audit on orig (untimed) ----
        select("orig")
        audit.install()
        audit.audit = True
        snap.restore()
        torch.cuda.synchronize()
        audit.reset()
        step_once(rep, rep_slices[cid])
        torch.cuda.synchronize()
        result["audit_per_step"][cid] = audit.report(per=1)
        audit.audit = False
        audit.uninstall()
        # ---- one profiled step per arm (untimed) ----
        if cid in profile_ids:
            for arm in cfg["arms"]:
                from_snapshot(arm)
                path = trace_dir / f"{arm}-class{cid}.json"
                stats = trace_stats.profile_fn(lambda: step_once(rep, rep_slices[cid]), 1, path, warm=0)
                stats["cpu_ops"] = {k: v for k, v in sorted(stats["cpu_ops"].items(), key=lambda kv: -kv[1]["us"])[:40]}
                result["profiles"][f"{arm}/stage{c['key']['stage']}/class{cid}"] = stats
                if not cfg["keep_traces"]:
                    path.unlink()
                say(f"profile arm={arm} class={cid} window={stats['window_us'] / 1000:.1f}ms "
                    f"busy={stats['busy_us'] / 1000:.1f}ms idle={stats['idle_frac']:.3f} kernels={stats['kernels']:.0f}")
        # ---- back to the state before rep: the next chain continues from here ----
        from_snapshot("orig")
        say(f"class {n + 1}/{len(plan)} id={cid} step={rep} count={c['count']} key={json.dumps(c['key'])} "
            f"fidelity={fid['status']} ms " + " ".join(
                f"{arm}={statistics.median(slots[arm]['ms'][cid]):.1f}" for arm in cfg["arms"])
            + f" elapsed={time.perf_counter() - bench_start:.0f}s")

    # ---- per arm: seconds per run, verdicts ----
    orig = slots["orig"]
    for arm, slot in slots.items():
        med = {cid: statistics.median(v) for cid, v in slot["ms"].items()}
        slot["ms_summary"] = {cid: spread(v) for cid, v in slot["ms"].items()}
        slot["seconds_per_run"], slot["coverage"], slot["covered_seconds"] = per_run_seconds(every, med, sch.total_steps)
        slot["peak_gib"] = max(max(v) for v in slot["peak_bytes"].values()) / 2 ** 30
        if arm == "orig":
            continue
        slot["covered_saved_s"] = orig["covered_seconds"] - slot["covered_seconds"]
        slot["saved_s"] = (None if slot["seconds_per_run"] is None
                           else orig["seconds_per_run"] - slot["seconds_per_run"])
        if arm == "bf16":
            per = {}
            for cid, smp in slot["samples"].items():
                o = orig["samples"][cid]
                ol, bl = [x[0] for x in o], [x[0] for x in smp]
                per[cid] = {"loss_differs": all(b != x for b in bl for x in ol),
                            "loss_rel_diff": abs(statistics.median(bl) - statistics.median(ol)) / abs(statistics.median(ol)),
                            "dev_over_orig_range": [
                                (abs(statistics.median(s[i] for s in smp) - statistics.median(s[i] for s in o))
                                 / ((max(s[i] for s in o) - min(s[i] for s in o)) or float("nan")))
                                for i in range(len(SAMPLE_FIELDS))]}
                if not per[cid]["loss_differs"]:
                    failures.append(f"bf16 class {cid}: a loss equals orig's bitwise (knob not active?)")
            slot["numerics"] = per
        elif arm in EQUIVALENT_ARMS:
            per = {cid: compare(orig["samples"][cid], smp) for cid, smp in slot["samples"].items()}
            slot["verification"] = per
            slot["verdict"] = arm_verdict(per)
            if slot["verdict"]["status"] == "fail":
                bad = [cid for cid, v in per.items() if v["status"] == "fail"]
                failures.append(f"{arm}: results differ from orig's beyond orig's own noise in classes {bad}")
            say(f"verify arm={arm} {json.dumps(slot['verdict'])}")
        say(f"arm={arm} covered s={slot['covered_seconds']:.2f} saved={slot['covered_saved_s']:+.2f} vs orig "
            f"{orig['covered_seconds']:.2f} (coverage {slot['coverage']:.3f}) peak={slot['peak_gib']:.2f}GiB "
            f"new_graphs={slot['new_graphs']}")
        if arm in ("direct", "cached", "bf16") and slot["new_graphs"] == 0:
            failures.append(f"{arm}: no new graphs compiled, so the knob did not reach the compiled model")
        if arm == "noplan" and slot["new_graphs"] != 0:
            failures.append(f"noplan compiled {slot['new_graphs']} new graphs (it must run orig's graphs)")
    result["arms"] = slots
    result["fidelity_verdict"] = arm_verdict(result["fidelity"])
    say(f"fidelity {json.dumps(result['fidelity_verdict'])}")
    result["cached_plans"] = qkv_impl_gpu.plan_report()

    # ---- weight-cache refresh, timed alone (eager, as train_step calls it) ----
    from_snapshot("orig")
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
    select("orig")

    result["failures"] = failures
    out = ctx.out_dir / "step_bench.json"
    out.write_text(json.dumps(result, indent=1, default=str))
    for f in failures:
        say("FAIL " + f)
    verdicts = " ".join(f"{arm}={slots[arm]['verdict']['status']}" for arm in cfg["arms"] if "verdict" in slots[arm])
    say(f"done status={'pass' if not failures else 'fail'} verification {verdicts or 'none'} "
        f"fidelity={result['fidelity_verdict']['status']} out={out}")
    return not failures
