"""Tables from an RTX_QKV_DIAG run (qkv-diag-<name>.jsonl; docs/qkv-share-466.md).

    python tools/qkv_diag_summary.py logs/<run>/qkv-diag-<name>.jsonl

All shares are the target stream's energy left unexplained, in percent (0 = computable from the source). "own" is
the target's own best rank-r factorization: the competitor a merge must beat at equal cost.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short.portable.qkv_diag import DIRECTIONS, RANKS, STREAMS, TOLERANCES, LayerShape, macs  # noqa: E402

TABLE_RANKS = (32, 64, 128)


def load(path):
    points, surgery = [], None
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record["kind"] == "point":
            points.append(record)
        elif record["kind"] == "surgery":
            surgery = record
    return points, surgery


def shape_of(layer, info):
    s = info["shape"]
    return LayerShape(int(layer), -1, s["heads"], s["qk_dim"], s["v_dim"], s["dim"])


def pct(x):
    return "   -  " if x is None else f"{100 * x:6.2f}"


def smallest_rank(ranks, shares, tol):
    """The smallest tabulated rank whose share is at most tol (None if none is)."""
    return next((r for r, s in zip(ranks, shares) if s <= tol), None)


def weighted(layers, tgt, values):
    w = [layers[k]["energy"][tgt] for k in layers]
    return sum(v * wi for v, wi in zip(values, w)) / sum(w)


def final_tables(point, out):
    layers = point["layers"]
    out.append(f"== Final model, fitted on {point['tokens_fit']:.0f} validation tokens, scored on "
               f"{point['tokens_eval']:.0f} others (unexplained % of the target)")
    head = (f"{'layer':>5} {'pair':>4} {'cos':>6} {'tie':>6} {'scale':>6} {'diag':>6} {'head':>6} {'ceil':>6} "
            + " ".join(f"{'h+r' + str(r):>6}" for r in TABLE_RANKS) + " " + " ".join(f"{'own' + str(r):>6}" for r in TABLE_RANKS))
    out.append(head)
    for layer, info in layers.items():
        for src, tgt in DIRECTIONS:
            p = info["pairs"][f"{src}>{tgt}"]
            maps = {k: (None if v is None else v["eval"]) for k, v in p["maps"].items()}
            cos = p.get("cos")
            cos_txt = f"{sum(cos) / len(cos):6.3f}" if cos else "   -  "
            corr = [p["corrected_eval"][RANKS.index(r)] for r in TABLE_RANKS]
            own = [info["self"][tgt]["lowrank_eval"][RANKS.index(r)] for r in TABLE_RANKS]
            out.append(f"{layer:>5} {src + '>' + tgt:>4} {cos_txt} {pct(maps['tie'])} {pct(maps['scalar'])} "
                       f"{pct(maps['diag'])} {pct(maps['head'])} {pct(maps['layer'])} "
                       + " ".join(pct(c) for c in corr) + " " + " ".join(pct(o) for o in own))
    out.append("cos = energy-weighted cosine (mean over heads); tie = target equals source; scale/diag = one scale per "
               "head / per channel; head = a map per head; ceil = a full map over the layer (as costly as the "
               "projection); h+rN = map per head + rank-N correction (joint fit); ownN = the target alone at rank N.")


def cost_table(point, out):
    layers = point["layers"]
    out.append("")
    out.append("== Cheapest way to reach each tolerance, forward multiply-adds per token for the target stream "
               "(k = 1000; the source's projection is paid anyway)")
    out.append(f"{'layer':>5} {'pair':>4} {'tol%':>5} {'direct':>7} {'merge r':>7} {'merge':>7} {'own r':>5} {'own':>7}  verdict")
    for layer, info in layers.items():
        shape = shape_of(layer, info)
        for src, tgt in DIRECTIONS:
            p = info["pairs"][f"{src}>{tgt}"]
            direct = macs(shape, tgt)
            for tol in TOLERANCES:
                rm = smallest_rank(RANKS, p["corrected_eval"], tol)
                ro = smallest_rank(RANKS, info["self"][tgt]["lowrank_eval"], tol)
                cm = None if rm is None else macs(shape, tgt, rm, src)
                co = None if ro is None else macs(shape, tgt, ro)
                options = {"merge": cm, "own low-rank": co}
                live = {k: v for k, v in options.items() if v is not None and v < direct}
                verdict = "keep the projection" if not live else f"{min(live, key=live.get)} saves " \
                          f"{100 * (direct - min(live.values())) / shape.qkv_macs():.1f}% of the layer's QKV"
                fmt = lambda v: "   >256" if v is None else f"{v / 1000:7.0f}"  # noqa: E731
                out.append(f"{layer:>5} {src + '>' + tgt:>4} {100 * tol:5.1f} {direct / 1000:7.0f} "
                           f"{'>256' if rm is None else rm:>7} {fmt(cm)} {'>256' if ro is None else ro:>5} {fmt(co)}  "
                           f"{verdict}")
    out.append("Energy tolerances are proxies: only the merge test below measures what an error costs in loss.")


def trend_table(points, out):
    series = [p for p in points if p["source"] == "chunks"]
    if not series:
        return
    out.append("")
    out.append("== Over training, on the diagnostic chunks (in-sample; all layers, target-energy weighted; unexplained %; "
               "r64 = sequential fit, an upper bound)")
    out.append(f"{'step':>5} " + " ".join(f"{k + ' head':>10} {k + ' r64':>9}" for k in (f"{s}>{t}" for s, t in DIRECTIONS))
               + " " + " ".join(f"{'own' + t + ' r64':>9}" for t in STREAMS))
    i64 = RANKS.index(64)
    for p in series:
        layers = p["layers"]
        cells = []
        for src, tgt in DIRECTIONS:
            key = f"{src}>{tgt}"
            cells.append(f"{100 * weighted(layers, tgt, [layers[k]['pairs'][key]['maps']['head']['eval'] for k in layers]):10.2f}")
            cells.append(f"{100 * weighted(layers, tgt, [layers[k]['pairs'][key]['corrected_eval'][i64] for k in layers]):9.2f}")
        for tgt in STREAMS:
            cells.append(f"{100 * weighted(layers, tgt, [layers[k]['self'][tgt]['lowrank_eval'][i64] for k in layers]):9.2f}")
        out.append(f"{p['step']:>5} " + " ".join(cells))


def surgery_table(surgery, out):
    out.append("")
    out.append("== Merge test: fitted weights written into the banks, no retraining; validation loss on the diagnostic "
               "chunks against the unchanged model (mnat, mean +/- SE over chunks)")
    out.append(f"{'variant':>22} {'dloss':>9} {'se':>7} {'saved QKV%':>10} {'pred unexpl%':>12}")
    for v in surgery["variants"]:
        pred = v["predicted_unexplained"]
        mean_pred = sum(pred.values()) / len(pred)
        se = "    -  " if v["se_mnat"] is None else f"{v['se_mnat']:7.3f}"
        out.append(f"{v['name']:>22} {v['dloss_mnat']:+9.3f} {se} {100 * v['saved_share_of_qkv']:10.1f} {100 * mean_pred:12.2f}")
    base = surgery["base_loss"]
    out.append(f"base loss on the chunks {sum(base) / len(base):.6f}; eval run-to-run noise "
               f"{surgery['eval_noise_mnat']:.2e} mnat; exact-fit check {surgery['check_ok']}; restore {surgery['restore_ok']} "
               f"(bitwise {surgery['check_exact']} / {surgery['restore_exact']}). saved QKV% = the merged layers' "
               f"multiply-add saving as a share of all attention layers' Q/K/V projections (negative = costs more).")


def checks(points, out):
    finals = [p for p in points if p["step"] == max(q["step"] for q in points)]
    by_source = {p["source"]: p for p in finals}
    if "chunks" not in by_source or "heldout" not in by_source:
        return
    worst = 0.0
    for layer, info in by_source["heldout"]["layers"].items():
        for key, p in info["pairs"].items():
            a = p["maps"]["head"]["eval"]
            b = by_source["chunks"]["layers"][layer]["pairs"][key]["maps"]["head"]["fit"]
            worst = max(worst, abs(a - b))
    out.append("")
    out.append(f"Stability: map per head fitted on other tokens vs on the chunks themselves, worst difference "
               f"{100 * worst:.3f} points of unexplained share (large = the fits overfit or the chunks are atypical).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jsonl")
    args = parser.parse_args(argv)
    points, surgery = load(args.jsonl)
    if not points:
        raise SystemExit(f"no points in {args.jsonl}")
    out = []
    final = next((p for p in reversed(points) if p["source"] == "heldout"), points[-1])
    final_tables(final, out)
    cost_table(final, out)
    trend_table(points, out)
    if surgery is not None:
        surgery_table(surgery, out)
    checks(points, out)
    text = "\n".join(out)
    print(text)
    return text


if __name__ == "__main__":
    main()
