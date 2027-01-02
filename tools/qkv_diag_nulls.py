"""Offline checks on an RTX_QKV_DIAG run's saved .pt files (docs/qkv-share-466.md, "Results").

    python tools/qkv_diag_nulls.py logs/<run folder> [--name qkvdiag_s1400] [--step 1463]

1. Input anisotropy per layer (the input's participation ratio and top-direction shares).
2. Fairer nulls than the run's control. The run's control randomizes the source's directions after whitening by S,
   which removes what any two projections of the same anisotropic input share. Here the source is replaced by random
   weights in input space (iid Gaussian rows; or the source's own input-space singular values with random directions),
   read through the real S: what an unrelated projection explains just because it sees the same dominant inputs.
3. Layers with identical inputs (compared on the saved input samples, bitwise; the run's own check compared the fp32
   sums with too tight a tolerance and missed layers 8 and 10): the cross-layer pairs.
Fits on the held-out file's fit tokens; maps in-sample, cross-layer scored on the diagnostic chunks.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from track_1_short.portable import qkv_diag as q  # noqa: E402

I64 = q.RANKS.index(64)


def input_random(a, keep_spectrum, gen):
    heads, ds, dim = a.shape
    out = []
    for h in range(heads):
        if keep_spectrum:
            u, sv, _ = torch.linalg.svd(a[h], full_matrices=False)
            r = torch.linalg.qr(torch.randn(dim, ds, generator=gen, dtype=a.dtype)).Q
            out.append((u * sv) @ r.T)
        else:
            out.append(torch.randn(ds, dim, generator=gen, dtype=a.dtype))
    return torch.stack(out)


def shares(a, b, s):
    """(unexplained % after the map per head, after it plus the sequential rank-64 correction)."""
    total = q.energy(b, s)
    d = q.fit(a, b, s, "head")
    vals, _ = q.spectrum(d, s)
    return 100 * q.energy(d, s) / total, 100 * q.tail_share(vals, total, 64)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--name", default="qkvdiag_s1400")
    parser.add_argument("--step", type=int, default=1463)
    parser.add_argument("--draws", type=int, default=2)
    args = parser.parse_args(argv)
    run = Path(args.run)
    chunks = torch.load(run / f"qkv-diag-{args.name}-step{args.step}-chunks.pt", weights_only=False)
    held = torch.load(run / f"qkv-diag-{args.name}-step{args.step}-heldout.pt", weights_only=False)
    record = next(json.loads(line) for line in open(run / f"qkv-diag-{args.name}.jsonl")
                  if '"source": "heldout"' in line)
    gen = torch.Generator().manual_seed(7)
    layers = [s["layer"] for s in held["shapes"]]

    print("== 1. Input anisotropy (final model, diagnostic chunks)")
    for layer in layers:
        vals = torch.linalg.eigvalsh(chunks["fit"][layer][0] / chunks["fit"][layer][1]).flip(0)
        print(f"L{layer:<2} participation {float(vals.sum() ** 2 / (vals ** 2).sum()):5.1f} of {len(vals)}; top 1 / 8 / 64 "
              f"directions hold {float(vals[0] / vals.sum()):.3f} / {float(vals[:8].sum() / vals.sum()):.3f} / "
              f"{float(vals[:64].sum() / vals.sum()):.3f} of the energy")

    print("\n== 2. Nulls (unexplained %; fit tokens): map per head | + rank-64 correction, for the real source, the run's "
          "whitened control, input-space random, input-spectrum random; own = target's own factorization at equal cost")
    print(f"{'layer':>5} {'pair':>5} | {'real':>6} {'wht':>6} {'rnd':>6} {'spec':>6} | {'real':>6} {'wht':>6} {'rnd':>6} "
          f"{'spec':>6} {'own':>6}")
    agg = {}
    for layer in layers:
        s = held["fit"][layer][0] / held["fit"][layer][1]
        w = {t: held["weights"][layer][t].double() for t in "qkv"}
        for src, tgt in q.PAIRS:
            a, b = q.stack(w, src), w[tgt]
            real = shares(a, b, s)
            rnd = [shares(input_random(a, False, gen), b, s) for _ in range(args.draws)]
            spec = [shares(input_random(a, True, gen), b, s) for _ in range(args.draws)]
            p = record["layers"][str(layer)]["pairs"][f"{src}>{tgt}"]
            row = (real[0], 100 * p["control"]["maps"]["head"], sum(x[0] for x in rnd) / len(rnd),
                   sum(x[0] for x in spec) / len(spec), real[1], 100 * p["control"]["corrected_seq_fit"][I64],
                   sum(x[1] for x in rnd) / len(rnd), sum(x[1] for x in spec) / len(spec),
                   100 * p["own_equal_cost"]["fit"][I64])
            agg.setdefault(f"{src}>{tgt}", []).append((q.energy(b, s), row))
            print(f"{layer:>5} {src + '>' + tgt:>5} | " + " ".join(f"{x:6.2f}" for x in row[:4]) + " | "
                  + " ".join(f"{x:6.2f}" for x in row[4:]))
    print("all layers, target-energy weighted:")
    for key, rows in agg.items():
        total = sum(e for e, _ in rows)
        avg = [sum(e * r[i] for e, r in rows) / total for i in range(9)]
        print(f"{'all':>5} {key:>5} | " + " ".join(f"{x:6.2f}" for x in avg[:4]) + " | " + " ".join(f"{x:6.2f}" for x in avg[4:]))

    groups, used = [], set()
    for i, a in enumerate(layers):
        same = [b for b in layers[i + 1:] if b not in used and torch.equal(chunks["sample"][a], chunks["sample"][b])]
        if same and a not in used:
            groups.append([a, *same])
            used.update([a, *same])
    print(f"\n== 3. Layers with bitwise-identical input samples: {groups}")
    for group in groups:
        for a, b in ((x, y) for x in group for y in group if x != y):
            s_fit = held["fit"][a][0] / held["fit"][a][1]
            s_eval = held["eval"][a][0] / held["eval"][a][1]
            rel = float((held["fit"][a][0] - held["fit"][b][0]).abs().max() / held["fit"][a][0].abs().max())
            print(f"L{a} -> L{b} (fp32-sum difference of their second moments {rel:.1e}); unexplained %:")
            print(f"{'pair':>5} {'head':>6} {'best':>6} {'rnd':>6} {'ceil':>6} {'seq64':>6} {'own64':>6}")
            wa = {t: held["weights"][a][t].double() for t in "qkv"}
            wb = {t: held["weights"][b][t].double() for t in "qkv"}
            for src in "qkv":
                for tgt in "qkv":
                    rep = q.pair_report(wa[src], wb[tgt], s_fit, s_eval, joint=False, own=q.spectrum(wb[tgt], s_fit))
                    rnd = sum(shares(input_random(wa[src], False, gen), wb[tgt], s_fit)[0] for _ in range(args.draws))
                    print(f"{src + '>' + tgt:>5} {100 * rep['maps']['head']['eval']:6.2f} {100 * rep['cross_head']['best']:6.2f} "
                          f"{rnd / args.draws:6.2f} {100 * rep['maps']['layer']['eval']:6.2f} "
                          f"{100 * rep['corrected_eval'][I64]:6.2f} {100 * rep['own_equal_cost']['eval'][I64]:6.2f}")


if __name__ == "__main__":
    main()
