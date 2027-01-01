"""Summarize an RTX_GEO_STATS log (portable/geo_stats.py) into the numbers that decide docs/ideas-466.md's follow-ups.

    python tools/geo_stats_summary.py logs/<run>/geo-stats-<label>.jsonl

1. Expert loads: each MoE layer's per-expert token share per logged step (min, max, how often an expert is below 5%).
2. Expert rotation and gradient noise against load (steps >= 64, when Geo also moves the down projections): the rank
   correlation across a layer's 8 experts between share and rotation angle, and between share and the two halves'
   gradient cosine. Compare angles by ratio and signed gradient cosines by difference.
3. Q/K per head: the spread of rotation angles across heads (Q and K rows apart), and how far their norms drift.
4. Up/down radius: compare consecutive samples of each matrix's proposed log-radius change. Evaluate the variance
   of 2 g_up x_up + g_down x_down at fixed proposals, separately by dense layer and for experts.
5. Norm drift of every bank over the run.
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

LAYERS, EXPERTS, GEO_FROM, G = 5, 8, 64, 0.25
VARIANTS = {"off (#466)": (0.25, 0.25), "balanced": (0.1875, 0.375), "reverse": (0.3125, 0.125)}


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


def med(xs):
    xs = [x for x in xs if x == x]
    return st.median(xs) if xs else float("nan")


def moe_index(layer, proj, expert):
    return (layer * 2 + proj) * EXPERTS + expert


def summarize(records):
    if not records or "layout" not in records[0]:
        raise ValueError("Missing head layout. Re-run the diagnostic with the corrected Q/K logger.")
    layout = records[0]["layout"]
    if any(r["layout"] != layout for r in records):
        raise ValueError("Inconsistent head layouts")
    n = layout["num_heads"]
    lines = [f"{len(records)} logged steps, {records[0]['step']}..{records[-1]['step']}"]
    # 1. Expert loads.
    lines.append("1. expert token shares per layer: median over steps of min / max share, steps with an expert < 5%")
    shares = {}
    for rec in records:
        if rec.get("experts"):
            shares[rec["step"]] = [[c / max(sum(layer), 1.0) for c in layer] for layer in rec["experts"]]
    for k in range(LAYERS):
        mins = [min(s[k]) for s in shares.values()]
        maxs = [max(s[k]) for s in shares.values()]
        low = sum(1 for m in mins if m < 0.05) / max(len(mins), 1)
        lines.append(f"   layer {layout['moe_layers'][k]}: min {med(mins):.3f} max {med(maxs):.3f}; below 5% in {100 * low:.0f}% of steps; "
                     f"lowest seen {min(mins, default=float('nan')):.4f}")
    # 2. Rotation and gradient noise against load.
    late = [r for r in records if r["step"] >= GEO_FROM and r["step"] in shares]
    for name, get in (("rotation angle", lambda r: r["banks"]["moe_bank"]["theta"]),
                      ("gradient halves cosine", lambda r: r["grads"]["moe_bank"]["cos"])):
        rho, contrast = {0: [], 1: []}, {0: [], 1: []}
        cosine = name == "gradient halves cosine"
        for rec in late:
            values = get(rec)
            for k in range(LAYERS):
                s = shares[rec["step"]][k]
                for proj in (0, 1):
                    ids = [moe_index(k, proj, e) for e in range(EXPERTS)]
                    valid = list(range(EXPERTS))
                    if cosine:
                        grad = rec["grads"]["moe_bank"]
                        valid = [e for e, i in enumerate(ids) if grad["n1"][i] and grad["n2"][i]]
                    if len(valid) < 2:
                        continue
                    v = [values[i] for i in ids]
                    rho[proj].append(spearman([s[e] for e in valid], [v[e] for e in valid]))
                    lo, hi = min(valid, key=s.__getitem__), max(valid, key=s.__getitem__)
                    if s[lo] != s[hi] and (cosine or v[hi]):
                        contrast[proj].append(v[lo] - v[hi] if cosine else v[lo] / v[hi])
        op = "-" if cosine else "/"
        lines.append(f"2. experts, share vs {name} (steps >= {GEO_FROM}): median rank correlation up {med(rho[0]):+.2f} "
                     f"down {med(rho[1]):+.2f}; least-used {op} most-used up {med(contrast[0]):.2f} down {med(contrast[1]):.2f}")
    # 3. Q/K per head.
    for half in ("q", "k"):
        cvs, spans, drift = [], [], []
        for rec in records:
            b = rec["banks"][f"qk_{half}"]
            if len(b["theta"]) != n * len(layout["attention_layers"]):
                raise ValueError("Invalid number of Q/K heads")
            for start in range(0, len(b["theta"]), n):
                th = [b["theta"][i] for i in range(start, start + n) if b["r"][i] > 0]
                if len(th) > 1 and st.mean(th) > 0:
                    cvs.append(st.pstdev(th) / st.mean(th))
                    spans.append(max(th) / max(min(th), 1e-30))
        first, last = records[0]["banks"][f"qk_{half}"]["r"], records[-1]["banks"][f"qk_{half}"]["r"]
        drift = [b / a for a, b in zip(first, last) if a > 0]
        lines.append(f"3. {half.upper()} heads: rotation spread within layers, median CV {med(cvs):.2f}, max/min "
                     f"{med(spans):.1f}; norm last/first median {med(drift):.3f} (range {min(drift, default=0):.3f}-"
                     f"{max(drift, default=0):.3f})")
    # 4. Separate the common training trend from short-term differences. Samples are 25 updates apart
    # by default, so these changes still include drift. Keep each projection paired with its own history.
    lines.append("4. Differences between successive logged updates from step 64, fixed #466 proposals.")
    lines.append("   Log output-scale variance ratios are descriptive, not predicted validation losses.")
    post = [r for r in records if r["step"] >= GEO_FROM]
    dense = (0, 2, 4, 10)  # #466 _MLP_LIVE_LAYERS in gpt.py
    groups = [(f"dense layer {layer}", "mlp_bank", [(2*i, 2*i+1)]) for i, layer in enumerate(dense)]
    groups.append(("all experts", "moe_bank", [(moe_index(k, 0, e), moe_index(k, 1, e))
                                              for k in range(LAYERS) for e in range(EXPERTS)]))
    for label, bank, pairs in groups:
        rows = [r["banks"][bank]["dlogr"] for r in post]
        deltas = [((b[i] - a[i]) / G, (b[j] - a[j]) / G)
                  for a, b in zip(rows, rows[1:]) for i, j in pairs]
        if len(deltas) < 2:
            continue
        xu, xd = zip(*deltas)
        vu, vd = st.pvariance(xu), st.pvariance(xd)
        mu, md = st.mean(xu), st.mean(xd)
        cov = sum((a - mu) * (b - md) for a, b in zip(xu, xd)) / len(xu)
        corr = cov / math.sqrt(vu * vd) if vu and vd else float("nan")
        var = {k: 4 * u * u * vu + d * d * vd + 4 * u * d * cov for k, (u, d) in VARIANTS.items()}
        base = var["off (#466)"]
        lines.append(f"   {label}: baseline SD {math.sqrt(max(base, 0)):.2e}, correlation {corr:+.2f}, " +
                     (", ".join(f"{k} {v / base:.2f}x" for k, v in var.items()) if base > 0 else "undefined (zero variance)"))
    # 5. Norm drift per bank.
    drift = []
    for bank in ("qk_bank", "vo_bank", "mlp_bank", "moe_bank"):
        first, last = records[0]["banks"][bank]["r"], records[-1]["banks"][bank]["r"]
        ratios = [b / a for a, b in zip(first, last) if a > 0]
        drift.append(f"{bank} {med(ratios):.3f} ({len(ratios)}/{len(first)})")
    lines.append("5. Median norm last/first, nonzero starting weights only (included/total): " + ", ".join(drift))
    return "\n".join(lines)


def main(argv):
    if len(argv) != 1:
        sys.exit(__doc__)
    records = [json.loads(line) for line in Path(argv[0]).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(summarize(records))


if __name__ == "__main__":
    main(sys.argv[1:])
