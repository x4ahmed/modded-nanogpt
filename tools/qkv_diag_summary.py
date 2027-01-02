"""Tables from an RTX_QKV_DIAG run (qkv-diag-<name>.jsonl; docs/qkv-share-466.md).

    python tools/qkv_diag_summary.py logs/<run>/qkv-diag-<name>.jsonl

Shares are the target's energy left unexplained, in percent (0 = computable from the source). Read every merge
against its two controls: "ctrl" (a random source with the real source's output covariance: what any stream of that
size explains by chance) and "own" (the target's own low-rank factorization at the same multiply-adds). Learned
redundancy that could save time shows as merge well below both.

Caution (2027-01-02 run): "ctrl" randomizes the source's directions after whitening by S, which removes what any two
projections of the same anisotropic input share, so it overstates learned redundancy. tools/qkv_diag_nulls.py computes
the fairer input-space null from the saved .pt files; read "ctrl" only next to it.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short.portable.qkv_diag import PAIRS, RANKS, STACKS, TOLERANCES, LayerShape, macs  # noqa: E402

TABLE_RANKS = (32, 64, 128)
I64 = RANKS.index(64)


def load(path):
    points, surgery = [], None
    for line in Path(path).read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            if record["kind"] == "point":
                points.append(record)
            elif record["kind"] == "surgery":
                surgery = record
    return points, surgery


def pct(x, width=6):
    return " " * (width - 1) + "-" if x is None else f"{100 * x:{width}.2f}"


def shape_of(layer, info):
    s = info["shape"]
    return LayerShape(int(layer), -1, s["heads"], s["qk_dim"], s["v_dim"], s["dim"])


def smallest_rank(ranks, shares, tol):
    return next((r for r, s in zip(ranks, shares) if s <= tol), None)


def map_table(point, out):
    out.append(f"== 1. Maps, final model held out (fit on {point['tokens_fit']:.0f} validation tokens, scored on "
               f"{point['tokens_eval']:.0f} others); unexplained %")
    out.append(f"{'layer':>5} {'pair':>5} {'cos':>6} {'tie':>6} {'scale':>6} {'diag':>6} {'head':>6} {'best':>6} "
               f"{'ctrl':>6} {'ceil':>6} {'ctrl':>6}")
    for layer, info in point["layers"].items():
        for src, tgt in PAIRS:
            p = info["pairs"][f"{src}>{tgt}"]
            m = {k: (None if v is None else v["eval"]) for k, v in p["maps"].items()}
            cos = p.get("cos")
            c = p["control"]["maps"]
            out.append(f"{layer:>5} {src + '>' + tgt:>5} {(sum(cos) / len(cos)) if cos else float('nan'):6.3f} "
                       f"{pct(m['tie'])} {pct(m['scalar'])} {pct(m['diag'])} {pct(m['head'])} "
                       f"{pct(p.get('cross_head', {}).get('best'))} {pct(c['head'])} {pct(m['layer'])} {pct(c['layer'])}")
    out.append("cos = energy-weighted cosine (mean over heads); tie = target equals source; scale/diag = one scale per "
               "head / per channel; head = a map per head; best = each target head from its best single source head "
               "(fit tokens); ctrl = the same map from the random control source (fit tokens); ceil = a full map over "
               "the layer: ~0 whenever the source has full rank, so it shows only what a costly map could do.")


def correction_table(point, out):
    out.append("")
    out.append("== 2. Map per head + rank-r correction vs the controls, held out; unexplained %")
    out.append(f"{'layer':>5} {'pair':>5} " + " ".join(f"{'h+r' + str(r):>6}" for r in TABLE_RANKS) + " "
               + " ".join(f"{'own' + str(r):>6}" for r in TABLE_RANKS)
               + f" {'seq64':>6} {'ctrl64':>6} {'out64':>6} {'cos64':>6}")
    for layer, info in point["layers"].items():
        for src, tgt in PAIRS:
            p = info["pairs"][f"{src}>{tgt}"]
            corr = [p["corrected_eval"][RANKS.index(r)] for r in TABLE_RANKS]
            own = [p["own_equal_cost"]["eval"][RANKS.index(r)] for r in TABLE_RANKS]
            out_w = p["o_weighted"]["corrected_eval"][I64] if "o_weighted" in p else None
            tc = p.get("token_cos", {}).get("64")
            out.append(f"{layer:>5} {src + '>' + tgt:>5} " + " ".join(pct(c) for c in corr) + " "
                       + " ".join(pct(o) for o in own)
                       + f" {pct(p['corrected_seq_fit'][I64])} {pct(p['control']['corrected_seq_fit'][I64])} "
                         f"{pct(out_w)} " + ("     -" if tc is None else f"{tc:6.3f}"))
    out.append("h+rN = joint fit, rank N; ownN = the target's own factorization at the same multiply-adds as h+rN; "
               "seq64 / ctrl64 = sequential rank-64 fit of the real / control source (fit tokens: compare these two); "
               "out64 = V error through the output projection; cos64 = per-token cosine after QK-norm (Q/K targets).")


def stack_table(point, out):
    out.append("")
    out.append("== 3. Shared codes: each stack as one rank-r factorization z = P x (held out)")
    out.append(f"{'layer':>5} {'stack':>5} {'rows':>5} {'r@1%':>5} {'r@0.1%':>6} {'even':>5} {'r128%':>6} {'r256%':>6}"
               "  saves at 1%")
    for layer, info in point["layers"].items():
        shape = shape_of(layer, info)
        for st in STACKS:
            s = info["stacks"][st]
            r1, r01 = s["rank_for"][str(TOLERANCES[0])], s["rank_for"][str(TOLERANCES[1])]
            rows = shape.rows(st)
            saving = "-" if r1 >= s["break_even_rank"] else \
                f"{100 * (rows * shape.dim - r1 * (shape.dim + rows)) / shape.qkv_macs():.1f}% of the layer's QKV"
            out.append(f"{layer:>5} {st:>5} {rows:>5} {r1:>5} {r01:>6} {s['break_even_rank']:>5} "
                       f"{pct(s['lowrank_eval'][RANKS.index(128)])} {pct(s['lowrank_eval'][RANKS.index(256)])}  {saving}")
    out.append("even = the rank at which the factorization costs as much as the stack's projection.")


def cost_table(point, out):
    out.append("")
    out.append("== 4. Cheapest way to each tolerance, forward multiply-adds per token for the target (k = 1000)")
    out.append(f"{'layer':>5} {'pair':>5} {'tol%':>5} {'direct':>7} {'merge r':>7} {'merge':>7} {'own r':>5} {'own':>7}"
               "  verdict")
    fmt = lambda v: "      -" if v is None else f"{v / 1000:7.0f}"  # noqa: E731
    for layer, info in point["layers"].items():
        shape = shape_of(layer, info)
        for src, tgt in PAIRS:
            p = info["pairs"][f"{src}>{tgt}"]
            direct = macs(shape, tgt)
            for tol in TOLERANCES:
                rm = smallest_rank(RANKS, p["corrected_eval"], tol)
                ro = smallest_rank(RANKS, info["self"][tgt]["lowrank_eval"], tol)
                cm = None if rm is None else macs(shape, tgt, rm, src)
                co = None if ro is None else macs(shape, tgt, ro)
                live = {k: v for k, v in {"merge": cm, "own low-rank": co}.items() if v is not None and v < direct}
                best = min(live, key=live.get) if live else None
                verdict = "keep the projection" if best is None else \
                    f"{best} saves {100 * (direct - live[best]) / shape.qkv_macs():.1f}% of the layer's QKV"
                out.append(f"{layer:>5} {src + '>' + tgt:>5} {100 * tol:5.1f} {direct / 1000:7.0f} "
                           f"{'-' if rm is None else rm:>7} {fmt(cm)} {'-' if ro is None else ro:>5} {fmt(co)}  {verdict}")
    out.append("Energy tolerances are proxies: only the merge test (7) measures what an error costs in loss.")


def cross_table(point, out):
    if not point.get("cross"):
        return
    out.append("")
    out.append(f"== 5. Shared-input layers {point['shared_input']}: a stream of one layer from the other's (held out, "
               "sequential fits); unexplained %")
    out.append(f"{'from>to':>7} {'pair':>4} {'head':>6} {'best':>6} {'ctrl':>6} {'ceil':>6} {'seq64':>6} {'ctrl64':>6} "
               f"{'own64':>6}")
    for direction, pairs in point["cross"].items():
        for key, p in pairs.items():
            out.append(f"{direction:>7} {key:>4} {pct(p['maps']['head']['eval'])} {pct(p['cross_head']['best'])} "
                       f"{pct(p['control']['maps']['head'])} {pct(p['maps']['layer']['eval'])} "
                       f"{pct(p['corrected_seq_fit'][I64])} {pct(p['control']['corrected_seq_fit'][I64])} "
                       f"{pct(p['own_equal_cost']['eval'][I64])}")


def trend_table(points, out):
    series = [p for p in points if p["source"] == "chunks"]
    if not series:
        return
    out.append("")
    out.append("== 6. Over training, on the diagnostic chunks (in-sample; sequential fits; all layers, target-energy "
               "weighted): rank-64 share of the real source / its control / the target's own at equal cost, %")
    out.append(f"{'step':>5} " + " ".join(f"{s + '>' + t:>17}" for s, t in PAIRS))
    for p in series:
        layers = p["layers"]
        cells = []
        for src, tgt in PAIRS:
            key = f"{src}>{tgt}"
            w = [layers[k]["energy"][tgt] for k in layers]
            avg = lambda vals: sum(v * wi for v, wi in zip(vals, w)) / sum(w)  # noqa: E731, B023
            real = avg([layers[k]["pairs"][key]["corrected_eval"][I64] for k in layers])
            ctrl = avg([layers[k]["pairs"][key]["control"]["corrected_seq_fit"][I64] for k in layers])
            own = avg([layers[k]["pairs"][key]["own_equal_cost"]["eval"][I64] for k in layers])
            cells.append(f"{100 * real:5.1f}/{100 * ctrl:5.1f}/{100 * own:5.1f}")
        out.append(f"{p['step']:>5} " + " ".join(f"{c:>17}" for c in cells))


def surgery_table(surgery, out):
    out.append("")
    out.append("== 7. Merge test: fitted weights written into the banks, no retraining; validation loss on the diagnostic "
               "chunks against the unchanged model (mnat, mean +/- SE over chunks)")
    variants = surgery["variants"]
    by_name = {v["name"]: v for v in variants}
    out.append(f"{'variant':>22} {'dloss':>9} {'se':>6} {'saved%':>7} {'pred%':>6} | {'own, same cost':>26} "
               f"{'dloss':>9} {'saved%':>7}")

    def line(v, tail=""):
        pred = v["predicted_unexplained"]
        se = "     -" if v["se_mnat"] is None else f"{v['se_mnat']:6.3f}"
        return (f"{v['name']:>22} {v['dloss_mnat']:+9.3f} {se} {100 * v['saved_share_of_qkv']:7.1f} "
                f"{100 * sum(pred.values()) / len(pred):6.2f}" + tail)

    for v in variants:
        if v["kind"] == "pair" and len(v["layers"]) > 1:
            o = by_name.get(v.get("twin"))
            tail = "" if o is None else f" | {o['name']:>26} {o['dloss_mnat']:+9.3f} {100 * o['saved_share_of_qkv']:7.1f}"
            out.append(line(v, tail))
    for kind in ("stack", "cross", "check"):
        out += [line(v) for v in variants if v["kind"] == kind]
    out.append("one layer at a time:")
    out += [line(v) for v in variants if v["kind"] == "pair" and len(v["layers"]) == 1]
    base = surgery["base_loss"]
    out.append(f"base loss on the chunks {sum(base) / len(base):.6f}; eval run-to-run noise {surgery['eval_noise_mnat']:.2e} "
               f"mnat; full-rank check {surgery['check_ok']}; restore {surgery['restore_ok']} (bitwise "
               f"{surgery['check_exact']} / {surgery['restore_exact']}). saved% = multiply-adds saved as a share of all "
               f"attention layers' Q/K/V projections (negative = costs more); pred% = energy left by what was written.")


def checks(points, out):
    last = max(p["step"] for p in points)
    by_source = {p["source"]: p for p in points if p["step"] == last}
    if {"chunks", "heldout"} <= set(by_source):
        worst = 0.0
        for layer, info in by_source["heldout"]["layers"].items():
            for key, p in info["pairs"].items():
                worst = max(worst, abs(p["maps"]["head"]["eval"]
                                       - by_source["chunks"]["layers"][layer]["pairs"][key]["maps"]["head"]["fit"]))
        out.append("")
        out.append(f"Stability: map per head fitted on other tokens vs on the chunks themselves, worst difference "
                   f"{100 * worst:.3f} points of unexplained share.")
    out.append(f"Shared-input layers found at each point: {[(p['step'], p['source'], p['shared_input']) for p in points]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jsonl")
    args = parser.parse_args(argv)
    points, surgery = load(args.jsonl)
    if not points:
        raise SystemExit(f"no points in {args.jsonl}")
    out = []
    final = next((p for p in reversed(points) if p["source"] == "heldout"), points[-1])
    map_table(final, out)
    correction_table(final, out)
    stack_table(final, out)
    cost_table(final, out)
    cross_table(final, out)
    trend_table(points, out)
    if surgery is not None:
        surgery_table(surgery, out)
    checks(points, out)
    text = "\n".join(out)
    print(text)
    return text


if __name__ == "__main__":
    main()
