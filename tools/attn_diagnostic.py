"""Per-layer, per-head attention diagnostic of a trained model, on one RTX 5090 (no training):

    python -u tools/attn_diagnostic.py logs/snapshots/<run_id> 2>&1 | tee logs/attn-diag-<run_id>.console.txt

Reads final.snap (the weights that produced the run's final_val_loss; experiment/snapshot-vote wrote it)
and runs the first --batches validation batches with the run's final validation settings. For each
attention layer it recomputes the attention of --queries sampled tokens per batch exactly as the record's
masks define it (track_1_short/portable/attn_diag.py) and reports, per head:

  entropy (nats), entropy_norm (/ log #keys), eff_keys (exp mean entropy), top1 (largest weight),
  dist (mean token distance), mass by distance bucket (d0 = itself, d1 = previous token, ...),
  sink (mass on the document's first token), dup / induction (mass on earlier copies of the query token /
  on tokens that followed an earlier copy; x_chance = mass / the share of such keys in the window),
  cross (paired layers: mass on the other copy's keys), gate / xsa (mean per-head output gate and
  tanh(alpha)), write_rms and write_share (the head's write into the residual stream, after XSA, the gate
  and W_O; RMS over model dims and queries, and its share of the layer's summed squared writes).

Checks (the run fails loudly if one does not hold):
  ref      the eager forward's loss on the batches vs the compiled record path's (|diff| <= --loss-tol)
  mask     the recomputed mask == the BlockMask's own mask_mod at the sampled queries
  attn     recomputed attention output vs the FlexAttention output at the queries (rel <= --attn-tol)
  write    summed per-head writes vs the module output at the queries (rel <= --attn-tol)

Output: ATTNDIAG lines on stdout, plus logs/attn-diag/<run_id>/summary.json and summary.md.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

from track_1_short.portable.snapshots import FINAL, SUFFIX, YARN_NAMES, read_header, read_snapshot  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path, help="logs/snapshots/<run_id> (must hold final.snap)")
    p.add_argument("--batches", type=int, default=4, help="validation batches (val_seq_len tokens each)")
    p.add_argument("--queries", type=int, default=4096, help="sampled query tokens per batch")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=64, help="queries per recompute chunk (memory)")
    p.add_argument("--ws-short", type=int, default=None, help="override the short window (tokens)")
    p.add_argument("--ws-long", type=int, default=None, help="override the long window (tokens)")
    p.add_argument("--no-ref", action="store_true", help="skip the compiled reference loss (saves a compile)")
    p.add_argument("--loss-tol", type=float, default=1e-3, help="eager vs compiled mean loss, nats")
    p.add_argument("--attn-tol", type=float, default=2e-2, help="relative error of the recomputed outputs")
    p.add_argument("--out", type=Path, default=None, help="output dir (default logs/attn-diag/<run_id>)")
    return p.parse_args()


def fail(msg):
    print(f"ATTNDIAG status=fail reason={msg}", flush=True)
    sys.exit(1)


def main():
    args = parse_args()
    args.run_dir = args.run_dir.resolve()
    snap = args.run_dir / f"{FINAL}{SUFFIX}"
    if not snap.exists():
        fail(f"no {snap}")
    fm = read_header(snap)["meta"]

    # The port's settings are read at import: set the run's before importing the model (as eval_snapshots.py).
    for key in [k for k in os.environ if k.startswith("RTX_")]:
        del os.environ[key]
    os.environ.update(PORTABLE="1", RTX_MICROBATCH_TOKENS=str(fm["microbatch_tokens"]),
                      RTX_NGRAM_DIVISOR=str(fm["ngram_divisor"]), RTX_VAL_SEQ_LEN=str(fm["val_seq_len"]),
                      RTX_EVAL_CE_SLAB_ROWS=str(fm["eval_ce_slab_rows"]))
    os.environ.pop("NUM_SCHEDULED_ITERATIONS", None)
    os.chdir(ROOT)

    import torch
    import torch._dynamo as dynamo
    from torch.nn.attention.flex_attention import flex_attention as flex_original

    import track_1_short.model.attention as attention_mod
    from track_1_short.config import LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, WS_POST_YARN_EXT
    from track_1_short.data import BOS_ID, cu_seqlens_rows
    from track_1_short.model.attention import CausalSelfAttention
    from track_1_short.model.gpt import (ATTN_GATE_LAYERS, ATTN_LAYERS, HALF_V_LAYERS, LONG_WINDOW_LAYERS,
                                         PAIRED_HEAD_LAYERS, VALUE_EMBED_LAYERS, XSA_LAYERS, GPT,
                                         ForwardScheduleConfig)
    from track_1_short.ngram_table import NGRAM_DIM, NGRAM_VOCAB_SIZE
    from track_1_short.perf.kernels.mlp import prime_stage_cache
    from track_1_short.perf.pinned_batches import PinnedBatchStaging
    from track_1_short.portable import attn_diag as ad
    from track_1_short.portable.attention import build_window_masks, document_ids_from_seqlens
    from track_1_short.portable.data import microbatch_cu_seqlens_rows, validation_batches
    from track_1_short.schedule import TrainingSchedule

    device = torch.device("cuda", 0)
    torch.empty(1, device=device, requires_grad=True).backward()  # as train_gpt_rtx.py
    dynamo.config.recompile_limit = 64
    val_seq, mb = fm["val_seq_len"], fm["microbatch_tokens"]
    schedule = TrainingSchedule(TRAINING_STAGES, fm["num_scheduled_iterations"], fm["num_extension_iterations"],
                                device=device, cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE,
                                ws_post_yarn_ext=WS_POST_YARN_EXT)
    assert schedule.total_steps == fm["schedule_total_steps"], "schedule differs from the run's"

    # ---------------- model, final weights and settings ------------------------------------------------
    t0 = time.time()
    model = GPT(vocab_size=50257, num_layers=11, num_heads=6, head_dim=128, model_dim=768, max_seq_len=val_seq,
                ngram_dim=NGRAM_DIM, world_size=1, device=device).cuda()
    model.cast_matrix_weights_bf16()
    model.eval()
    prime_stage_cache()
    tensors, meta = read_snapshot(snap)
    model.load_state_dict({k.removeprefix("model."): v for k, v in tensors.items() if k.startswith("model.")}, strict=True)
    table = torch.empty(NGRAM_VOCAB_SIZE, NGRAM_DIM, dtype=torch.bfloat16, device=device)
    table.copy_(tensors["ngram_table"])
    model.ngram_cache = table
    model.canon_mask.copy_(tensors["canon_mask"])
    for n in YARN_NAMES:
        y = getattr(model, n)
        y.angular_freq = tensors[f"yarn.{n}.angular_freq"].to(device)
        y.attn_scale = meta["yarn"][n]["attn_scale"]
        y._build_rows(0, y.max_seq_len)
    fwd = meta["forward"]
    ws_short = args.ws_short if args.ws_short is not None else fwd["ws_short"]
    ws_long = args.ws_long if args.ws_long is not None else fwd["ws_long"]
    s = fwd["schedule_step"]
    cfg = ForwardScheduleConfig(mtp_weights=schedule.mtp_weights[s], prefix_weight=schedule.prefix_weights[s],
                                ws_short=ws_short, ws_long=ws_long, train_max_seq_len=fwd["train_max_seq_len"])
    del tensors
    print(f"ATTNDIAG start run={fm['run_id']} final_val_loss={meta['final_val_loss']:.6f} ws_short={ws_short} "
          f"ws_long={ws_long} batches={args.batches} queries={args.queries} seed={args.seed} "
          f"load_s={time.time() - t0:.0f}", flush=True)

    staging = PinnedBatchStaging(max(mb, val_seq), max(microbatch_cu_seqlens_rows(mb), cu_seqlens_rows(val_seq)), device)
    batches = []
    for b in validation_batches(fm["val_files"], fm["val_tokens"], val_seq, staging):
        batches.append(b)  # device tensors are fresh copies (staging.upload), safe to keep
        if len(batches) == args.batches:
            break

    def run(fn, b):
        masks = build_window_masks(b.cum_seqlens, val_seq, cfg.ws_short, cfg.ws_long)
        with torch.no_grad():
            return fn(b.inputs, b.targets, b.cum_seqlens, b.ngram_ids, cfg, window_masks=masks).float().mean().item()

    # ---------------- reference: the record's compiled path (before any patch) --------------------------
    ref = None
    if not args.no_ref:
        record = torch.compile(model, dynamic=False, fullgraph=True)
        ref = [run(record, b) for b in batches]
        print(f"ATTNDIAG ref compiled_loss={sum(ref) / len(ref):.6f} per_batch={','.join(f'{x:.6f}' for x in ref)}", flush=True)
        del record

    # ---------------- capture: eager model, compiled FlexAttention, per-layer recompute ------------------
    flex_c = torch.compile(flex_original, dynamic=False)
    layer_of = {id(m): int(name) for name, m in model.attn.items()}
    H = model.num_heads
    st = {"flex": None, "batch": None}
    acc = {i: {name: torch.zeros(H, dtype=torch.float64, device=device) for name in
               (*ad.SUM_KEYS, "gate", "xsa", "write_sq")} for i in ATTN_LAYERS}
    checks = {i: {"mask_mismatch": 0, "attn_rel": 0.0, "write_rel": 0.0} for i in ATTN_LAYERS}
    windows = {}

    def flex_capture(q, k, v, block_mask=None, scale=None, kernel_options=None):
        out = flex_c(q, k, v, block_mask=block_mask, scale=scale, kernel_options=kernel_options)
        st["flex"] = (q, k, v, block_mask, scale, out)
        return out

    forward_original = CausalSelfAttention.forward

    def forward_capture(self, x, attn_args, qk_w, v_w, o_w, qkv_fp8=None):
        st["flex"] = None
        out = forward_original(self, x, attn_args, qk_w, v_w, o_w, qkv_fp8)
        i = layer_of[id(self)]
        q, k, v, block_mask, scale, y_flex = st["flex"]
        b, qtok, doc_tok = st["batch"]
        paired, window = self.paired, attn_args.bm_size
        windows[i] = window
        q, k, v = (t[0].transpose(0, 1) for t in (q, k, v))  # [L, Hl, d]
        y_flex = y_flex[0].transpose(0, 1)
        qpos = ad.layer_positions(qtok, paired)
        sums, y = ad.head_stats(q, k, v, scale, doc_tok, b.inputs.long(), qpos, window, paired,
                                bos_id=BOS_ID, chunk=args.chunk)
        for name in ad.SUM_KEYS:
            acc[i][name] += sums[name]

        # mask check on the first chunk of queries against the BlockMask's own mask_mod
        doc_layer = doc_tok.repeat_interleave(2) if paired else doc_tok
        qp = qpos[:args.chunk]
        idx, valid = ad.window_keys(qp, doc_layer, window)
        raw = qp[:, None] - torch.arange(window + 1, device=device)[None, :]
        ref_mask = block_mask.mask_mod(0, 0, qp[:, None].expand_as(idx), idx) & (raw >= 0)
        checks[i]["mask_mismatch"] += int((ref_mask != valid).sum().item())

        yf = y_flex[qpos].float()
        rel = ((y - yf).norm() / yf.norm().clamp_min(1e-12)).item()
        checks[i]["attn_rel"] = max(checks[i]["attn_rel"], rel)

        # per-head writes at the queries (y in module head order, token rows)
        y_m = ad.module_heads(y, paired)
        xsa = attn_args.xsa_alpha.view(-1, H)[qtok] if (attn_args.xsa_alpha is not None and not paired) else None
        v_m = ad.module_heads(v[qpos].float(), paired) if xsa is not None else None
        gate = attn_args.attn_gate_w.view(-1, H)[qtok] if attn_args.attn_gate_w is not None else None
        sa = attn_args.sa_lambdas
        o_scale = sa[1] if attn_args.o_gain is None else sa[1] * attn_args.o_gain
        o_scaled = o_scale * o_w.type_as(y_flex)
        w = ad.head_writes(y_m, o_scaled, v=v_m, xsa_alpha=xsa, gate=gate)  # [Tq, H, D]
        out_q = out[0, qtok].float()
        wrel = ((w.sum(1) - out_q).norm() / out_q.norm().clamp_min(1e-12)).item()
        checks[i]["write_rel"] = max(checks[i]["write_rel"], wrel)
        acc[i]["write_sq"] += w.double().square().mean(-1).sum(0)
        if gate is not None:
            acc[i]["gate"] += gate.double().sum(0)
        if xsa is not None:
            acc[i]["xsa"] += torch.tanh(xsa.double()).sum(0)
        del sums, y, w
        return out

    attention_mod.flex_attention = flex_capture
    CausalSelfAttention.forward = forward_capture
    gen = torch.Generator().manual_seed(args.seed)
    eager = []
    for bi, b in enumerate(batches):
        t1 = time.time()
        doc_tok = document_ids_from_seqlens(b.cum_seqlens, val_seq)
        qtok = ad.sample_queries(doc_tok.cpu(), args.queries, gen).to(device)
        st["batch"] = (b, qtok, doc_tok)
        eager.append(run(model, b))
        print(f"ATTNDIAG batch={bi} eager_loss={eager[-1]:.6f} queries={qtok.numel()} seconds={time.time() - t1:.1f}", flush=True)
    CausalSelfAttention.forward = forward_original
    attention_mod.flex_attention = flex_original

    # ---------------- checks -----------------------------------------------------------------------------
    ok = True
    if ref is not None:
        diff = abs(sum(eager) / len(eager) - sum(ref) / len(ref))
        status = "pass" if diff <= args.loss_tol else "fail"
        ok &= status == "pass"
        print(f"ATTNDIAG check ref status={status} eager={sum(eager) / len(eager):.6f} "
              f"compiled={sum(ref) / len(ref):.6f} abs_diff={diff:.2e} tol={args.loss_tol:g}", flush=True)
    for i in ATTN_LAYERS:
        c = checks[i]
        status = "pass" if c["mask_mismatch"] == 0 and c["attn_rel"] <= args.attn_tol and c["write_rel"] <= args.attn_tol else "fail"
        ok &= status == "pass"
        print(f"ATTNDIAG check layer={i} status={status} mask_mismatch={c['mask_mismatch']} "
              f"attn_rel={c['attn_rel']:.2e} write_rel={c['write_rel']:.2e} tol={args.attn_tol:g}", flush=True)

    # ---------------- report -----------------------------------------------------------------------------
    def kind(i):
        parts = ["long" if i in LONG_WINDOW_LAYERS else "short"]
        if i in PAIRED_HEAD_LAYERS:
            parts.append("paired")
        parts.append("qk128" if i in LONG_WINDOW_LAYERS else "qk64")
        if i in HALF_V_LAYERS:
            parts.append("v64")
        if i in VALUE_EMBED_LAYERS:
            parts.append("ve")
        if i in XSA_LAYERS:
            parts.append("xsa")
        if i in ATTN_GATE_LAYERS:
            parts.append("gate")
        if i >= 8:
            parts.append("in=cache7")
        return "+".join(parts)

    rows = []
    for i in ATTN_LAYERS:
        a = {k: v.cpu() for k, v in acc[i].items()}
        nq = a["queries"]
        total_sq = a["write_sq"].sum()
        for h in range(H):
            n = nq[h].item()
            r = {"layer": i, "head": h, "kind": kind(i), "window_tokens": windows[i] // (2 if i in PAIRED_HEAD_LAYERS else 1),
                 "queries": int(n)}
            for name in ad.SUM_KEYS[1:]:
                r[name] = a[name][h].item() / n
            r["eff_keys"] = float(torch.exp(torch.tensor(r["entropy"])))
            r["dup_x_chance"] = r["dup"] / r["dup_chance"] if r["dup_chance"] > 0 else float("nan")
            r["induction_x_chance"] = r["induction"] / r["induction_chance"] if r["induction_chance"] > 0 else float("nan")
            # one query row per sampled token and module head (paired: head s*H/2+p sees copy s only)
            r["gate"] = a["gate"][h].item() / n if i in ATTN_GATE_LAYERS else None
            r["xsa"] = a["xsa"][h].item() / n if i in XSA_LAYERS else None
            r["write_rms"] = (a["write_sq"][h].item() / n) ** 0.5
            r["write_share"] = (a["write_sq"][h] / total_sq).item()
            rows.append(r)
            print("ATTNDIAG " + " ".join(f"{k}={_fmt(v)}" for k, v in r.items()), flush=True)

    out_dir = args.out or (ROOT / "logs" / "attn-diag" / fm["run_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"run_id": fm["run_id"], "final_val_loss": meta["final_val_loss"], "ws_short": ws_short, "ws_long": ws_long,
               "batches": len(batches), "queries_per_batch": args.queries, "seed": args.seed,
               "eager_loss": eager, "compiled_loss": ref, "checks": checks, "rows": rows}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (out_dir / "summary.md").write_text(_markdown(rows, summary))
    print(f"ATTNDIAG status={'pass' if ok else 'fail'} out={out_dir.as_posix()}", flush=True)
    if not ok:
        sys.exit(1)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _markdown(rows, summary):
    cols = ["layer", "head", "kind", "window_tokens", "entropy_norm", "eff_keys", "top1", "dist", "d0", "d1", "d2_7",
            "d8_63", "d64_255", "d256_1023", "d1024p", "sink", "dup_x_chance", "induction", "induction_x_chance",
            "cross", "gate", "xsa", "write_rms", "write_share"]
    lines = [f"# Attention diagnostic, run {summary['run_id']}", "",
             f"final_val_loss {summary['final_val_loss']:.6f}; windows short {summary['ws_short']} / long "
             f"{summary['ws_long']} tokens; {summary['batches']} validation batches x {summary['queries_per_batch']} queries.",
             "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join("" if r[c] is None else (f"{r[c]:.3g}" if isinstance(r[c], float) else str(r[c]))
                                        for c in cols) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
