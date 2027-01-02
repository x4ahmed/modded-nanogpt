"""The readable summary of the FP8-overhead investigation (docs/fp8-overhead-466.md): one table and the numbers behind
the eight questions, from the launcher's raw files.

    python tools/fp8_overhead_summary.py --bench bench.json --step step_bench.json --check check.json --out summary.md

Seconds per run: each case's ms per microbatch x the layers of its shape x its microbatch size's count in the schedule
(run_rtx.sh's settings), summed over shapes and sizes; the fp8 paths' x quantize is subtracted for layers that reuse an
earlier layer's (layer 10 reads layer 8's). Step-bench seconds: each workload class's median ms per step x its steps,
complete only when every class was measured (a partial bench reports its covered steps). Missing inputs are reported as
missing, never filled in.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

IMPLS = ("orig", "direct", "cached", "bf16")
PREVIOUS = {"orig FP8": (58.43, 104.85), "shared FP8 r128": (54.14, 128.42), "shared BF16 r128": (58.75, 62.85),
            "shared BF16 r192": (67.17, 70.96)}   # (CUDA graph, compiled) s/run, analysis/shared-qk-466
H100 = {
    "orig": "the record itself; on 8xH100 its step is CUDA-graphed, so host planning is skipped on replay",
    "direct": "GPU-time difference only (graph replay hides dispatch); H100 has tuned Lt choices for its own shapes",
    "cached": "same GEMM algorithms as orig; a host-side saving that a CUDA-graphed step already gets",
    "bf16": "GPU-time difference transfers in kind; H100 fp8/bf16 throughput ratio differs from the 5090's",
    "noplan": "port diagnostic: removes host planning, which CUDA graphs already remove on 8xH100",
}


def load(path):
    return None if not path or not Path(path).exists() else json.loads(Path(path).read_text())


def per_run_seconds(bench, impl, mode):
    """Seconds per run of the Q/K/V projection (all attention layers) in `mode` (graph, graph_fwd, compiled,
    compiled_host, eager, eager_host), or None if any needed case is missing."""
    counts = {int(k): v for k, v in bench["microbatches"].items()}
    reusers = set(bench["x_reusers"])
    xq_mode = {"graph": "graph", "graph_fwd": "graph", "compiled": "compiled", "eager": "eager"}.get(mode)
    total = 0.0
    for group in bench["groups"]:
        for T, n in counts.items():
            case = [c for c in bench["cases"] if c["group"] == group["name"] and c["tokens"] == T and c["impl"] == impl]
            if len(case) != 1 or mode not in case[0]:
                return None
            ms = case[0][mode]["median"]
            layers = len(group["layers"])
            total += ms * layers * n
            reuse = sum(1 for layer in group["layers"] if layer in reusers)
            if reuse and impl != "bf16" and xq_mode and str(T) in bench["x_quant"]:
                total -= bench["x_quant"][str(T)][xq_mode] * reuse * n
    return total / 1000


def split_seconds(bench, impl, key):
    counts = {int(k): v for k, v in bench["microbatches"].items()}
    total = 0.0
    for group in bench["groups"]:
        for T, n in counts.items():
            case = [c for c in bench["cases"] if c["group"] == group["name"] and c["tokens"] == T and c["impl"] == impl]
            if len(case) != 1 or "split_compiled" not in case[0]:
                return None
            total += case[0]["split_compiled"][key] * len(group["layers"]) * n
    return total / 1000


def peak_mib(bench, impl):
    values = [c["peak_mib"] for c in bench["cases"] if c["impl"] == impl]
    return max(values) if values else None


def gemm_table(bench):
    counts = {int(k): v for k, v in bench["microbatches"].items()}
    rows = []
    for g in bench["gemms"]:
        layers = len([x for x in bench["groups"] if x["name"] == g["group"]][0]["layers"])
        weight = layers * g["per_microbatch"] * counts.get(g["tokens"], 0)
        rows.append({**{k: g[k] for k in ("group", "tokens", "label", "mnk", "lt_tuned")}, "calls_per_run": weight,
                     **{f"{op}_{m}": g["ops"][op][m] for op in g["ops"] for m in ("host_us", "gpu_us",
                                                                                  "compiled_marginal_host_us")}})
    return rows


def weighted_gemm_seconds(rows, key):
    return sum(r[key] * r["calls_per_run"] for r in rows) / 1e6


def audit_per_run(step):
    """selected_lt host time per run by site and path (orig): each measured workload class's per-step audit x its
    steps (the step bench's classes; a partial bench covers only its classes' steps)."""
    if not step:
        return None
    counts = {str(c["id"]): c["count"] for c in step["classes"]}
    out = {}
    for cid, rep in step["audit_per_step"].items():
        n = counts[str(cid)]
        for row in rep["run"]:
            site = site_of_shape(row["shape"], step)
            slot = out.setdefault((site, row["path"]), {"calls": 0.0, "host_s": 0.0, "plan_s": 0.0})
            slot["calls"] += row["calls"] * n
            slot["host_s"] += row["host_us"] * n / 1e6
            slot["plan_s"] += row["plan_us"] * n / 1e6
        for row in rep["plan"]:
            if row["caller"] == "run":
                continue
            slot = out.setdefault((row["caller"], "plan"), {"calls": 0.0, "host_s": 0.0, "plan_s": 0.0})
            slot["calls"] += row["calls"] * n
            slot["plan_s"] += row["us"] * n / 1e6
            slot["host_s"] += row["us"] * n / 1e6
    return {f"{site}/{path}": v for (site, path), v in sorted(out.items())}


def step_rows(step):
    """Per workload class: key, steps per run and each arm's median ms (the step bench's measured classes)."""
    rows = []
    for c in step["classes"]:
        cid = str(c["id"])
        if cid not in step["arms"]["orig"]["ms_summary"]:
            continue
        rows.append({"id": c["id"], "count": c["count"], "rep": c["rep"], "key": c["key"],
                     "ms": {arm: slot["ms_summary"][cid]["median"] for arm, slot in step["arms"].items()
                            if cid in slot["ms_summary"]},
                     "verification": {arm: slot["verification"][cid]["status"] for arm, slot in step["arms"].items()
                                      if cid in slot.get("verification", {})},
                     "fidelity": step["fidelity"][cid]["status"]})
    return rows


def site_rule():
    """lt_audit.site_of's arguments, from the repo: model dim, microbatch sizes, QKV widths, the dense MLP width."""
    import fp8_overhead_bench as bench_tool
    groups = bench_tool.layer_groups()
    dim = groups[0]["dim"]
    widths = tuple(sorted({2 * g["heads"] * g["qk_dim"] + g["heads"] * g["v_dim"] for g in groups}))
    fwd = tuple(sorted({w for g in groups for w in ((2 * g["heads"] * g["qk_dim"], g["heads"] * g["v_dim"])
                                                      if g["paired"] else
                                                      (2 * g["heads"] * g["qk_dim"] + g["heads"] * g["v_dim"],))}))
    return dict(dim=dim, tokens=bench_tool.TOKENS, qkv_widths=widths, qkv_fwd_widths=fwd,
                mlp_hidden=int(bench_tool.gpt_constants()["MLP_HIDDEN_DIM"]))


def site_of_shape(shape, step=None):
    from track_1_short.portable.lt_audit import site_of
    return site_of(shape, **site_rule())


def fmt(x, digits=2, signed=False):
    if x is None:
        return "missing"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def build(bench, step, check):
    arms = list(IMPLS) + (["noplan"] if step and "noplan" in step["arms"] else [])
    data = {"projection_s_per_run": {}, "step_s_per_run": {}, "notes": []}
    for impl in IMPLS:
        if bench:
            data["projection_s_per_run"][impl] = {m: per_run_seconds(bench, impl, m) for m in
                                                   ("graph", "graph_fwd", "graph_eager", "compiled", "compiled_host",
                                                    "eager", "eager_host")}
            data["projection_s_per_run"][impl]["fwd_host"] = split_seconds(bench, impl, "host_fwd")
            data["projection_s_per_run"][impl]["bwd_host"] = split_seconds(bench, impl, "host_bwd")
    if step:
        for arm, slot in step["arms"].items():
            data["step_s_per_run"][arm] = {"s": slot["seconds_per_run"], "peak_gib": slot["peak_gib"],
                                           "saved_s": slot.get("saved_s"), "coverage": slot["coverage"],
                                           "covered_s": slot["covered_seconds"],
                                           "covered_saved_s": slot.get("covered_saved_s"),
                                           "verdict": slot.get("verdict"),
                                           "cv": max(v["cv"] for v in slot["ms_summary"].values())}
    proj = data["projection_s_per_run"]
    errors = (check or {}).get("errors", {})
    rows = []
    for arm in arms:
        p = proj.get(arm, {})
        st = data["step_s_per_run"].get(arm, {})
        base_p, base_s = proj.get("orig", {}), data["step_s_per_run"].get("orig", {})
        saved = []
        for label, a, b in (("graph", p.get("graph"), base_p.get("graph")),
                            ("compiled", p.get("compiled"), base_p.get("compiled")),
                            ("step", st.get("s"), base_s.get("s")),
                            ("step (covered classes)", None if st.get("s") is not None else st.get("covered_s"),
                             None if st.get("s") is not None else base_s.get("covered_s"))):
            if a is not None and b is not None and arm != "orig":
                saved.append(f"{label} {b - a:+.2f}")
        err = errors.get(arm)
        if st.get("verdict"):
            v = st["verdict"]
            err = (err if isinstance(err, str) else "see check") + (
                f"; steps vs orig: {v['status']} ({v['pass']} pass, {v['inconclusive']} inconclusive, "
                f"{v['fail']} fail)")
        step_s = fmt(st.get("s")) if st.get("s") is not None or not st else (
            f"partial: {fmt(st.get('covered_s'))} over {st['coverage']:.0%} of steps")
        rows.append([arm, fmt(p.get("graph")), fmt(p.get("compiled_host")), fmt(p.get("compiled")), step_s,
                     ", ".join(saved) if saved else ("baseline" if arm == "orig" else "n/a"),
                     err if isinstance(err, str) else (json.dumps(err) if err else "see check"),
                     (f"{fmt(peak_mib(bench, arm), 0)} MiB proj / {fmt(st.get('peak_gib'))} GiB step"
                      if bench else f"{fmt(st.get('peak_gib'))} GiB step"), H100[arm]])
    data["table"] = rows
    if bench:
        data["gemms"] = gemm_table(bench)
        data["gemm_s_per_run"] = {op: {m: weighted_gemm_seconds(data["gemms"], f"{op}_{m}") for m in
                                       ("host_us", "gpu_us", "compiled_marginal_host_us")}
                                  for op in ("direct", "passthrough", "selected", "cached", "bf16")}
        data["peaks"] = bench["peaks"]
        data["x_quant_ms"] = bench["x_quant"]
    data["audit_per_run"] = audit_per_run(step)
    if step:
        data["refresh"] = step["refresh"]
        data["profiles"] = {k: {kk: v[kk] for kk in ("window_us", "busy_us", "idle_frac", "kernels")}
                            for k, v in step["profiles"].items()}
        data["step_verdicts"] = {arm: slot.get("verdict") for arm, slot in step["arms"].items()}
        data["step_fidelity"] = step["fidelity_verdict"]
        data["step_rows"] = step_rows(step)
        data["step_snapshot_gib"] = step.get("snapshot_gib")
        data["step_failures"] = step["failures"]
    if bench:
        data["bench_failures"] = bench["failures"]
    data["previous"] = PREVIOUS
    return data


def markdown(data):
    out = ["# FP8 overhead on the #466 port: summary", ""]
    head = ["Implementation", "GPU time (graph, s/run)", "CPU issue time (compiled host, s/run)",
            "Compiled time (s/run)", "Real training-step time (s/run)", "Projected seconds saved vs orig",
            "Numerical error", "Memory", "Likely H100 relevance"]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in data["table"]]
    out += ["", "Projection columns: the Q/K/V projection of all 7 attention layers over one run's microbatches "
            "(tools/fp8_overhead_bench.py). Step column: complete training steps (portable/step_bench.py), "
            "the whole model, every workload class of one run weighted by its steps.", ""]
    proj = data["projection_s_per_run"]
    if proj:
        out += ["## Projection, s/run by mode", "", "| impl | " + " | ".join(next(iter(proj.values())).keys()) + " |",
                "|---|" + "---|" * len(next(iter(proj.values())))]
        for impl, modes in proj.items():
            out.append(f"| {impl} | " + " | ".join(fmt(v) for v in modes.values()) + " |")
        out.append("")
    if "gemm_s_per_run" in data:
        out += ["## Isolated QKV GEMMs, s/run (calls x per-call cost)", "", "| op | host (eager) | GPU (graph) | "
                "compiled host, marginal |", "|---|---|---|---|"]
        for op, v in data["gemm_s_per_run"].items():
            out.append(f"| {op} | {fmt(v['host_us'])} | {fmt(v['gpu_us'])} | {fmt(v['compiled_marginal_host_us'])} |")
        out += ["", f"Peaks: {json.dumps(data['peaks'])}", ""]
    if data.get("audit_per_run"):
        out += ["## selected_lt per run on orig (site/path: calls, host s, planning s)", ""]
        out += [f"- {k}: {v['calls']:.0f} calls, {v['host_s']:.2f} s host, {v['plan_s']:.2f} s planning"
                for k, v in data["audit_per_run"].items()]
        out.append("")
    if data.get("refresh"):
        out += ["## Weight-cache refresh per call (ms)", ""]
        out += [f"- {k}: host {v['host_ms']:.3f}, wall {v['wall_ms']:.3f}" for k, v in data["refresh"].items()]
        out.append("")
    if data.get("profiles"):
        out += ["## One profiled step", ""]
        out += [f"- {k}: window {v['window_us'] / 1000:.1f} ms, GPU busy {v['busy_us'] / 1000:.1f} ms, idle "
                f"{v['idle_frac']:.3f}, kernels {v['kernels']:.0f}" for k, v in data["profiles"].items()]
        out.append("")
    if data.get("step_rows"):
        arms = list(data["step_rows"][0]["ms"])
        out += ["## Training steps by workload class (median ms per step)", "",
                f"Snapshot fidelity: {json.dumps(data['step_fidelity'])}. Verification vs orig: "
                + json.dumps({a: v for a, v in data["step_verdicts"].items() if v}), "",
                "| class | steps/run | rep | stage | P | strat | adam | event | untied | windows | boot | "
                + " | ".join(arms) + " | checks |", "|" + "---|" * (11 + len(arms) + 1)]
        for r in data["step_rows"]:
            k = r["key"]
            checks = ", ".join([f"fid {r['fidelity']}"] + [f"{a} {s}" for a, s in r["verification"].items()])
            out.append(f"| {r['id']} | {r['count']} | {r['rep']} | {k['stage']} | {k['P']} | {int(k['stratified'])} | "
                       f"{int(k['adam'])} | {int(k['table_event'])} | {int(k['untied'])} | {k['windows']} | "
                       f"{int(k['bootstrap'])} | " + " | ".join(fmt(r["ms"].get(a), 1) for a in arms) + f" | {checks} |")
        out.append("")
    prev = data["previous"]
    orig_c, bf_c = proj.get("orig", {}).get("compiled"), proj.get("bf16", {}).get("compiled")
    out += ["## Question 6: the previous 42 s", "",
            f"Shared-QK study (compiled): orig FP8 {prev['orig FP8'][1]} s, shared BF16 r128 {prev['shared BF16 r128'][1]}"
            f" s: {prev['orig FP8'][1] - prev['shared BF16 r128'][1]:.2f} s. Dense BF16 against orig here (compiled, "
            f"same architecture): {fmt(None if orig_c is None or bf_c is None else orig_c - bf_c, signed=True)} s.", ""]
    fails = data.get("bench_failures", []) + data.get("step_failures", [])
    out += ["## Failures", ""] + ([f"- {f}" for f in fails] if fails else ["- none"])
    return "\n".join(out) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench")
    parser.add_argument("--step")
    parser.add_argument("--check")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    bench, step, check = load(args.bench), load(args.step), load(args.check)
    if bench is None and step is None:
        raise SystemExit("no bench or step-bench results")
    data = build(bench, step, check)
    out = Path(args.out)
    out.write_text(markdown(data))
    out.with_suffix(".json").write_text(json.dumps(data, indent=1, default=str))
    print(out.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
