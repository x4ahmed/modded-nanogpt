"""Phase 2 of the shared-QK study (docs/shared-qk-466.md): how well a shared code Z = P x, [Q; K] = [A; B] Z, with V
untouched, reproduces each attention layer's trained Q and K. Offline, CPU, from the saved tensors of the RTX_QKV_DIAG
run on analysis/qkv-share-466 (the final model: its input second moments, Q/K/V weights and an 8,192-row input sample
per layer). Everything here is a reconstruction proxy; no validation loss is measured.

    python tools/shared_qk_quality.py <qkv-diag run folder> [--out docs/shared-qk-466-quality.json]

Per layer and rank r:
- The best rank-r shared code in the input's metric: the leading r output directions U of [Wq; Wk] S_fit [Wq; Wk]^T
  (S_fit = the second moment on the 8,388,608 fit tokens), [Q; K] ~ U U^T [Wq; Wk] (P = U^T [Wq; Wk], [A; B] = U).
- Held-out error for Q and K separately: their energy left unexplained on the other 2,097,152 tokens (S_eval).
- The equal-compute control: Q and K compressed separately (Q ~ U_q U_q^T Wq, K likewise) with the same forward
  multiply-adds, r (dim + 2 H d_qk) = (r_q + r_k)(dim + H d_qk), the ranks split to keep the most fit energy.
- After QK-norm (angles): per token and head, cos(q, q_hat) and cos(k, k_hat) on the sample (QK-norm removes the
  scale and rotary turns both alike, so this is what attention sees; the long layers' key offset is ignored). Mean,
  1st percentile and the worst head.
- A logit proxy: on random token pairs of the sample, same head, the change of the normed q . k times the layer's
  base softmax scale (pre-rotary: the sample has no positions), as RMS and relative to the logits' spread.
- Savings: forward multiply-adds per token of the Q/K projection, of the layer's Q/K/V, of all layers' Q/K/V.
- Sensitivity: per-head errors, and an extrapolated loss from the earlier frozen-model merge test (a different
  operation: one stream from the other, no shared code): its per-layer loss per unit of Q or K energy left at rank 64,
  times this code's Q and K errors. Labelled as an extrapolation, not a measurement.
"""
import argparse
import json
import math
from pathlib import Path

import torch

F64 = torch.float64
RANKS = (128, 192)
BANK_ORDER = (0, 2, 5, 1, 8, 3, 10)
# Base softmax scales (gpt.py NARROW_ATTN_SCALE / WIDE_ATTN_SCALE; YaRN grows them with the window).
ATTN_SCALE = {"narrow": 0.13, "wide": 0.085}
LOGIT_PAIRS = 20000


def energy(w, s):
    """tr(W S W^T) for rows W [n, dim]."""
    return float(((w @ s) * w).sum())


def top_directions(w, s):
    """Eigenvalues (descending) and eigenvectors of the output covariance W S W^T."""
    vals, vecs = torch.linalg.eigh(w @ s @ w.T)
    return vals.flip(0).clamp_min(0), vecs.flip(1)


def project(w, vecs, rank):
    u = vecs[:, :rank]
    return u @ (u.T @ w)


def split_ranks(vals_q, vals_k, budget):
    """Most fit energy from `budget` ranks split between Q and K: the largest eigenvalues of both spectra."""
    tagged = sorted([(float(v), 0) for v in vals_q] + [(float(v), 1) for v in vals_k], reverse=True)[:budget]
    rq = sum(1 for _, which in tagged if which == 0)
    return min(rq, len(vals_q)), min(budget - rq, len(vals_k))


def head_cos(x, w, w_hat, heads, width):
    """cos(x W_h^T, x W_hat_h^T) per token and head: [tokens, heads]."""
    a = (x @ w.T).view(len(x), heads, width)
    b = (x @ w_hat.T).view(len(x), heads, width)
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def normed(t, heads, width):
    t = t.view(len(t), heads, width)
    return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1.1920928955078125e-7)


def logit_proxy(x, wq, wk, wq_hat, wk_hat, heads, width, scale, gen):
    """RMS change of scale * (norm(q_i) . norm(k_j)) over random same-head token pairs, and the logits' SD."""
    n = len(x)
    i = torch.randint(0, n, (LOGIT_PAIRS,), generator=gen)
    j = torch.randint(0, n, (LOGIT_PAIRS,), generator=gen)
    q, k = normed(x @ wq.T, heads, width), normed(x @ wk.T, heads, width)
    qh, kh = normed(x @ wq_hat.T, heads, width), normed(x @ wk_hat.T, heads, width)
    true = scale * (q[i] * k[j]).sum(-1)
    approx = scale * (qh[i] * kh[j]).sum(-1)
    return float((approx - true).pow(2).mean().sqrt()), float(true.std())


def sensitivities(jsonl):
    """layer -> (mnat per unit of Q energy left, per unit of K energy left), from the merge test's one-layer rank-64
    variants K>Q (target Q) and Q>K (target K). None if the run has no merge test."""
    surgery = next((json.loads(line) for line in Path(jsonl).read_text().splitlines()
                    if line.strip() and json.loads(line)["kind"] == "surgery"), None)
    if surgery is None:
        return {}
    by_name = {v["name"]: v for v in surgery["variants"]}
    out = {}
    for layer in BANK_ORDER:
        per = []
        for name in (f"k>q_L{layer}_r64", f"q>k_L{layer}_r64"):
            v = by_name.get(name)
            share = None if v is None else v["predicted_unexplained"][str(layer)]
            per.append(None if v is None or share <= 0 else v["dloss_mnat"] / share)
        out[layer] = tuple(per)
    return out


def analyse(run: Path, name="qkvdiag_s1400", step=1463, seed=0):
    held = torch.load(run / f"qkv-diag-{name}-step{step}-heldout.pt", weights_only=False)
    chunks = torch.load(run / f"qkv-diag-{name}-step{step}-chunks.pt", weights_only=False)
    sens = sensitivities(run / f"qkv-diag-{name}.jsonl")
    shapes = {s["layer"]: s for s in held["shapes"]}
    dim = shapes[BANK_ORDER[0]]["dim"]
    all_qkv = sum(s["heads"] * (2 * s["qk_dim"] + s["v_dim"]) * s["dim"] for s in shapes.values())
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for layer in BANK_ORDER:
        sh = shapes[layer]
        heads, width, v_dim = sh["heads"], sh["qk_dim"], sh["v_dim"]
        s_fit = held["fit"][layer][0] / held["fit"][layer][1]
        s_eval = held["eval"][layer][0] / held["eval"][layer][1]
        wq = held["weights"][layer]["q"].double().reshape(-1, dim)
        wk = held["weights"][layer]["k"].double().reshape(-1, dim)
        x = chunks["sample"][layer].double()
        x = x[x.abs().sum(-1) > 0]
        w = torch.cat((wq, wk))
        nq = len(wq)
        vals, vecs = top_directions(w, s_fit)
        vals_q, vecs_q = top_directions(wq, s_fit)
        vals_k, vecs_k = top_directions(wk, s_fit)
        e_q, e_k = energy(wq, s_eval), energy(wk, s_eval)
        qk_macs = len(w) * dim
        layer_qkv = heads * (2 * width + v_dim) * dim
        scale = ATTN_SCALE["wide" if width == 128 else "narrow"]
        for r in RANKS:
            w_hat = project(w, vecs, r)
            wq_hat, wk_hat = w_hat[:nq], w_hat[nq:]
            cost = r * (dim + len(w))
            budget = cost // (dim + nq)
            rq, rk = split_ranks(vals_q, vals_k, budget)
            iq_hat, ik_hat = project(wq, vecs_q, rq), project(wk, vecs_k, rk)
            cq, ck = head_cos(x, wq, wq_hat, heads, width), head_cos(x, wk, wk_hat, heads, width)
            icq, ick = head_cos(x, wq, iq_hat, heads, width), head_cos(x, wk, ik_hat, heads, width)
            per_head_q = [energy((wq - wq_hat).view(heads, width, dim)[h], s_eval) / energy(wq.view(heads, width, dim)[h], s_eval)
                          for h in range(heads)]
            per_head_k = [energy((wk - wk_hat).view(heads, width, dim)[h], s_eval) / energy(wk.view(heads, width, dim)[h], s_eval)
                          for h in range(heads)]
            lg_rms, lg_sd = logit_proxy(x, wq, wk, wq_hat, wk_hat, heads, width, scale, gen)
            ilg_rms, _ = logit_proxy(x, wq, wk, iq_hat, ik_hat, heads, width, scale, gen)
            err_q = energy(wq - wq_hat, s_eval) / e_q
            err_k = energy(wk - wk_hat, s_eval) / e_k
            saved = qk_macs - cost
            sq, sk = sens.get(layer, (None, None))
            est = None if sq is None or sk is None else sq * err_q + sk * err_k
            rows.append({
                "layer": layer, "rank": r, "heads": heads, "qk_dim": width, "v_dim": v_dim, "dim": dim,
                "fit_energy_share_kept": float(vals[:r].sum() / vals.sum()),
                "q_error": err_q, "k_error": err_k,
                "q_cos_mean": float(cq.mean()), "k_cos_mean": float(ck.mean()),
                "q_cos_p01": float(cq.quantile(0.01)), "k_cos_p01": float(ck.quantile(0.01)),
                "q_cos_worst_head": float(cq.mean(0).min()), "k_cos_worst_head": float(ck.mean(0).min()),
                "q_error_by_head": per_head_q, "k_error_by_head": per_head_k,
                "logit_rms": lg_rms, "logit_sd": lg_sd,
                "independent": {"q_rank": rq, "k_rank": rk, "macs": (rq + rk) * (dim + nq),
                                "q_error": energy(wq - iq_hat, s_eval) / e_q, "k_error": energy(wk - ik_hat, s_eval) / e_k,
                                "q_cos_mean": float(icq.mean()), "k_cos_mean": float(ick.mean()), "logit_rms": ilg_rms},
                "macs": {"qk_direct": qk_macs, "shared": cost, "saved": saved, "saved_share_of_qk": saved / qk_macs,
                         "saved_share_of_layer_qkv": saved / layer_qkv, "saved_share_of_all_qkv": saved / all_qkv},
                "loss_extrapolation_mnat": est, "sensitivity_mnat_per_unit": {"q": sq, "k": sk},
                "sample_tokens": len(x),
            })
    return {"run": str(run), "step": step, "tokens_fit": held["fit"][BANK_ORDER[0]][1],
            "tokens_eval": held["eval"][BANK_ORDER[0]][1], "ranks": list(RANKS), "layers": rows}


def table(result) -> str:
    out = [f"Shared Q/K code, held out (fit {result['tokens_fit']:.0f} tokens, scored on {result['tokens_eval']:.0f}); "
           "energy left %, cosines after QK-norm on the input sample; MACs per token of the Q/K projection",
           f"{'layer':>5} {'r':>4} {'Q err':>6} {'K err':>6} | {'indep Q':>7} {'indep K':>7} {'ranks':>7} | "
           f"{'cos q':>6} {'cos k':>6} {'p01 q':>6} {'p01 k':>6} {'worst':>6} | {'logit':>6} {'indep':>6} {'/sd':>5} | "
           f"{'saved QK':>8} {'layer':>6} {'all':>5} | {'est mnat':>8}"]
    for row in result["layers"]:
        ind, m = row["independent"], row["macs"]
        est = row["loss_extrapolation_mnat"]
        out.append(f"{row['layer']:>5} {row['rank']:>4} {100 * row['q_error']:6.3f} {100 * row['k_error']:6.3f} | "
                   f"{100 * ind['q_error']:7.3f} {100 * ind['k_error']:7.3f} {ind['q_rank']:>3}/{ind['k_rank']:<3} | "
                   f"{row['q_cos_mean']:6.4f} {row['k_cos_mean']:6.4f} {row['q_cos_p01']:6.4f} {row['k_cos_p01']:6.4f} "
                   f"{min(row['q_cos_worst_head'], row['k_cos_worst_head']):6.4f} | {row['logit_rms']:6.4f} "
                   f"{ind['logit_rms']:6.4f} {row['logit_rms'] / row['logit_sd']:5.3f} | "
                   f"{100 * m['saved_share_of_qk']:7.1f}% {100 * m['saved_share_of_layer_qkv']:5.1f}% "
                   f"{100 * m['saved_share_of_all_qkv']:4.2f}% | " + ("       -" if est is None else f"{est:+8.3f}"))
    out.append("indep = Q and K compressed separately at the same MACs (ranks Q/K); worst = lowest head-mean cosine; "
               "logit = RMS change of the pre-rotary normed logit (base softmax scale), indep = same for the control, "
               "/sd = relative to the logits' SD; est mnat = extrapolated from the earlier merge test (not measured).")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--name", default="qkvdiag_s1400")
    parser.add_argument("--step", type=int, default=1463)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    result = analyse(Path(args.run), args.name, args.step)
    text = table(result)
    print(text)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    return result


if __name__ == "__main__":
    main()
