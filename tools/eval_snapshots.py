"""Offline evaluation of experiment/snapshot-vote, on one RTX 5090 (no training):

    python -u tools/eval_snapshots.py logs/snapshots/<run_id> 2>&1 | tee logs/eval-snapshots-<run_id>.console.txt

Reads the .snap files a run with RTX_SNAPSHOT_STEPS wrote (track_1_short/portable/snapshots.py) and runs,
on the run's own validation tokens and settings (val_seq_len, CE slab, n-gram divisor from final.snap):

  check  final.snap through the record's compiled validation forward (unmodified GPT, the whole n-gram
         table as its cache, the final windows and rotary tables, full softmax, canonical mask) must give
         the run's final_val_loss to 1e-5 (0.01 mnat), or the script fails. Every model's vote-path loss (below) must
         match its record-path loss to 0.1 mnat, or the script fails.
  (a)    each model alone, record path: final settings (`alone`), its own last training settings
         (`alone-own`, where they differ) and a held-out slice of a training shard the run never read
         (`alone-heldout`, skipped with a reason if the shard cannot be shown unread).
  (b-f)  votes, one pass over the validation set with every model resident (parameters on the GPU, n-gram
         tables in host RAM, each batch's rows gathered into a 2 x val_seq_len cache, the record's own
         design): GPT up to the final norm (HiddenGPT), then each model's softcapped, canonically masked
         logits per slab. Per position and model the target's log-prob, the max log-prob and the entropy
         are kept; (c) log-linear is summed in the pass (it needs whole distributions).
         (b) prob, (c) loglin: final + each other model (snapshot weight on a grid) and final + all (final
         weight on a grid, the rest equal); (d) switch, (e) soft (max-prob or -entropy, beta grid): the
         same model sets; (f) route over the step snapshots by cosine of the final model's hidden state to
         each snapshot's key, with the final model as fallback (tau, threshold and tie grids; thresholds
         are quantiles of the best similarity and of the top-two gap, both context-only).
  keys   per step snapshot: the mean (and `--kmeans` spherical centroids) of its final normed hidden state
         over the training tokens of the 25 steps before it, its own settings. The training loader is
         replayed (deterministic: shard order and BOS slicing, no randomness) and checked against the CRC
         the trainer recorded.
  rank   per step snapshot and matrix type: |W - W_final| / |W_final| and the fraction of the difference's
         Frobenius energy in its top 16 / 64 / 128 singular values.

No combiner reads the target to choose (track_1_short/portable/snapshot_vote.py; leakage tests in
tests/test_snapshot_vote.py). Deltas are mnat, (variant - final) x 1000, negative = better; votes are
measured against the vote path's own final, `alone` against the record path's.
"""
import argparse
import glob
import os
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

from track_1_short.portable.snapshots import (  # noqa: E402  (torch only; no port settings read yet)
    FINAL, FINAL_PREAVG, SUFFIX, YARN_NAMES, key_window, map_tensor, read_header, read_snapshot,
)

CHECK_TOL = 1e-5        # final.snap vs the run's final_val_loss (nats) = 0.01 mnat; seed-999 GPU run: 2.6e-6 (eval kernel nondeterminism)
PATH_TOL = 1e-4         # vote path vs record path, per model (nats = 0.1 mnat)
KMEANS_STRIDE = 64      # every 64th key-window token goes into the k-means
HELDOUT_MARGIN = 2.0    # the held-out shard must start after 2x the tokens the run trained on


def floats(text):
    return [float(x) for x in text.split(",")] if text else []


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--models", default="", help="comma list of labels (final, final-preavg, step-N); default all")
    p.add_argument("--settings", choices=("final", "own"), default="final",
                   help="windows/rotary tables of the vote pass: the final validation's (default) or each model's own")
    p.add_argument("--weights", default="0.1,0.2,0.3,0.4,0.5", help="(b, c) snapshot weight in final + one")
    p.add_argument("--final-weights", default="0.3,0.5,0.7", help="(b, c) final's weight in final + all (plus uniform)")
    p.add_argument("--betas", default="1,3,10,30", help="(e) softmax sharpness")
    p.add_argument("--taus", default="10,30,100", help="(f) routing softmax sharpness")
    p.add_argument("--threshold-q", default="0,0.25,0.5", help="(f) fallback below this quantile of the best similarity")
    p.add_argument("--eps-q", default="0,0.1,0.25", help="(f) fallback when the top-two gap is below this quantile")
    p.add_argument("--kmeans", type=int, default=8, help="(f) centroids per key besides the mean (0 = mean only)")
    p.add_argument("--ranks", default="16,64,128")
    p.add_argument("--check-tol", type=float, default=CHECK_TOL, help="final.snap vs final_val_loss tolerance (nats)")
    p.add_argument("--heldout-tokens", type=int, default=4 * 1048576, help="0 skips the held-out slice")
    p.add_argument("--heldout-file", default="", help="default: the last training shard")
    return p.parse_args()


def fail(msg):
    print(f"SNAPVOTE status=fail reason={msg}", flush=True)
    raise SystemExit(1)


def mnat(loss, ref):
    return f"{1000 * (loss - ref):+.3f}"


def main():
    args = parse_args()
    args.run_dir = args.run_dir.resolve()  # the run's data paths are relative to the repo root (chdir below)
    t_start = time.time()
    files = {p.name.removesuffix(SUFFIX): p for p in sorted(args.run_dir.glob(f"*{SUFFIX}"))}
    if FINAL not in files:
        fail(f"no {FINAL}{SUFFIX} in {args.run_dir} (the run did not finish?)")
    steps = sorted((l for l in files if l.startswith("step-")), key=lambda l: int(l.removeprefix("step-")))
    order = [FINAL] + ([FINAL_PREAVG] if FINAL_PREAVG in files else []) + steps
    if args.models:
        wanted = args.models.split(",")
        if FINAL not in wanted or set(wanted) - set(order):
            fail(f"--models must include {FINAL} and name only {order}")
        order = [l for l in order if l in wanted]
    headers = {l: read_header(files[l]) for l in order}
    fm = headers[FINAL]["meta"]
    shared = ("run_id", "val_seq_len", "val_tokens", "eval_ce_slab_rows", "ngram_divisor", "microbatch_tokens",
              "val_files", "train_files", "num_scheduled_iterations", "num_extension_iterations")
    for l in order:
        diff = [k for k in shared if headers[l]["meta"][k] != fm[k]]
        if diff:
            fail(f"{l} differs from {FINAL} in {diff}")

    # The port's settings are read at import: set the run's before importing the model.
    for key in [k for k in os.environ if k.startswith("RTX_")]:
        del os.environ[key]
    os.environ.update(PORTABLE="1", RTX_MICROBATCH_TOKENS=str(fm["microbatch_tokens"]),
                      RTX_NGRAM_DIVISOR=str(fm["ngram_divisor"]), RTX_VAL_SEQ_LEN=str(fm["val_seq_len"]),
                      RTX_EVAL_CE_SLAB_ROWS=str(fm["eval_ce_slab_rows"]))
    os.environ.pop("NUM_SCHEDULED_ITERATIONS", None)
    os.chdir(ROOT)

    import torch
    import torch._dynamo as dynamo
    from track_1_short.config import LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, TRAINING_STAGES, WS_POST_YARN_EXT
    from track_1_short.data import cu_seqlens_rows
    from track_1_short.model.gpt import ATTN_BANK_ORDER, NO_MLP_LAYERS, NUM_MLP_SLOTS, VALUE_EMBED_LAYERS, GPT, ForwardScheduleConfig
    from track_1_short.ngram_table import NGRAM_DIM, NGRAM_VOCAB_SIZE
    from track_1_short.perf.kernels.mlp import prime_stage_cache
    from track_1_short.perf.pinned_batches import PinnedBatchStaging
    from track_1_short.portable import snapshot_vote as sv
    from track_1_short.portable.attention import build_window_masks
    from track_1_short.portable.data import MicrobatchLoader, microbatch_cu_seqlens_rows, validation_batches
    from track_1_short.schedule import TrainingSchedule

    device = torch.device("cuda", 0)
    torch.empty(1, device=device, requires_grad=True).backward()  # as train_gpt_rtx.py
    dynamo.config.recompile_limit = 64
    val_seq, mb, slab = fm["val_seq_len"], fm["microbatch_tokens"], fm["eval_ce_slab_rows"]
    ranks = [int(r) for r in args.ranks.split(",")]
    schedule = TrainingSchedule(TRAINING_STAGES, fm["num_scheduled_iterations"], fm["num_extension_iterations"],
                                device=device, cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE,
                                ws_post_yarn_ext=WS_POST_YARN_EXT)
    assert schedule.total_steps == fm["schedule_total_steps"], "schedule differs from the run's"
    # The vote pass gathers each batch's rows from every model's n-gram table, memory-mapped from its file:
    # with less page cache than this, it still runs, reading the files again.
    table_bytes = NGRAM_VOCAB_SIZE * NGRAM_DIM * 2
    avail = _mem_available()
    print(f"SNAPVOTE start run={fm['run_id']} models={','.join(order)} settings={args.settings} "
          f"page_cache_wanted_gib={len(order) * table_bytes / 2**30:.1f} "
          f"available_gib={avail / 2**30 if avail else float('nan'):.1f}", flush=True)

    def build(cls):
        m = cls(vocab_size=50257, num_layers=11, num_heads=6, head_dim=128, model_dim=768, max_seq_len=val_seq,
                ngram_dim=NGRAM_DIM, world_size=1, device=device).cuda()
        m.cast_matrix_weights_bf16()
        return m.eval()

    staging = PinnedBatchStaging(max(mb, val_seq), max(microbatch_cu_seqlens_rows(mb), cu_seqlens_rows(val_seq)), device)
    val_batches = list(validation_batches(fm["val_files"], fm["val_tokens"], val_seq, staging))
    heldout_batches, heldout_note = _heldout(args, fm, schedule, val_seq, staging, validation_batches)
    print(heldout_note, flush=True)

    class Settings:
        """A model's forward settings: rotary frequencies and scales, windows, the schedule step."""
        def __init__(self, tensors, meta):
            self.freq = {n: tensors[f"yarn.{n}.angular_freq"] for n in YARN_NAMES}
            self.scale = {n: meta["yarn"][n]["attn_scale"] for n in YARN_NAMES}
            self.fwd = meta["forward"]
            self.key = (tuple(self.freq[n].numpy().tobytes() for n in YARN_NAMES), tuple(self.scale.values()),
                        tuple(sorted(self.fwd.items())))

        def cfg(self):
            s = self.fwd["schedule_step"]
            return ForwardScheduleConfig(mtp_weights=schedule.mtp_weights[s], prefix_weight=schedule.prefix_weights[s],
                                         ws_short=self.fwd["ws_short"], ws_long=self.fwd["ws_long"],
                                         train_max_seq_len=self.fwd["train_max_seq_len"])

    def apply_settings(module, s):
        """The rotary tables rebuilt from the saved frequencies (bitwise the trainer's: each row depends only on
        its position and the frequencies, model/attention.py Yarn) and the saved attn_scale."""
        if getattr(module, "_snapshot_settings", None) == s.key:
            return
        for n in YARN_NAMES:
            y = getattr(module, n)
            y.angular_freq = s.freq[n].to(device)
            y.attn_scale = s.scale[n]
            y._build_rows(0, y.max_seq_len)
        module._snapshot_settings = s.key

    # ---------------- (a) record path, the check, low-rank -----------------------------------------------
    model = build(GPT)
    prime_stage_cache()  # as train_gpt_rtx.py, before anything is compiled (the bf16 MLP kernel's num_stages)
    record = torch.compile(model, dynamic=False, fullgraph=True)
    table_gpu = torch.empty(NGRAM_VOCAB_SIZE, NGRAM_DIM, dtype=torch.bfloat16, device=device)
    model.ngram_cache = table_gpu  # as train_gpt_rtx.py: the forward reads the whole table at the row ids

    def record_loss(batches, s):
        apply_settings(model, s)
        cfg = s.cfg()
        loss = torch.zeros((), dtype=torch.float32, device=device)
        with torch.no_grad():
            for b in batches:
                masks = build_window_masks(b.cum_seqlens, val_seq, cfg.ws_short, cfg.ws_long)
                loss += record(b.inputs, b.targets, b.cum_seqlens, b.ngram_ids, cfg, window_masks=masks).mean()
        return (loss / len(batches)).item()

    gpu_states, host_tables, own, rec, rec_own, rec_held = {}, {}, {}, {}, {}, {}
    final_sd = final_table = None
    for label in order:
        t0 = time.time()
        tensors, meta = read_snapshot(files[label])
        sd = {k.removeprefix("model."): v for k, v in tensors.items() if k.startswith("model.")}
        model.load_state_dict(sd, strict=True)
        table_gpu.copy_(tensors["ngram_table"])
        own[label] = Settings(tensors, meta)
        if label == FINAL:
            model.canon_mask.copy_(tensors["canon_mask"])
            final_settings = own[FINAL]
        rec[label] = record_loss(val_batches, final_settings)
        print(f"SNAPVOTE variant=alone models={label} val_loss={rec[label]:.6f} "
              f"delta_vs_final_mnat={mnat(rec[label], rec[FINAL])}", flush=True)
        if label == FINAL:
            diff = abs(rec[FINAL] - meta["final_val_loss"])
            status = "pass" if diff <= args.check_tol else "fail"
            print(f"SNAPVOTE check final_reproduces status={status} eval={rec[FINAL]:.9f} "
                  f"run={meta['final_val_loss']:.9f} abs_diff={diff:.3e} tol={args.check_tol:g}", flush=True)
            if status == "fail":
                fail("final.snap does not reproduce the run's final_val_loss")
        if own[label].key != final_settings.key:
            rec_own[label] = record_loss(val_batches, own[label])
            print(f"SNAPVOTE variant=alone-own models={label} val_loss={rec_own[label]:.6f} "
                  f"delta_vs_final_mnat={mnat(rec_own[label], rec[FINAL])}", flush=True)
        if heldout_batches:
            rec_held[label] = record_loss(heldout_batches, final_settings)
            print(f"SNAPVOTE variant=alone-heldout models={label} val_loss={rec_held[label]:.6f} "
                  f"delta_vs_final_mnat={mnat(rec_held[label], rec_held[FINAL])}", flush=True)
        gpu_states[label] = {k: v.to(device) for k, v in sd.items()}
        host_tables[label] = map_tensor(files[label], "ngram_table")
        if label == FINAL:
            final_sd, final_table = gpu_states[FINAL], table_gpu.clone()
        else:
            _low_rank(label, gpu_states[label], final_sd, table_gpu, final_table, ranks, sv,
                      ATTN_BANK_ORDER, NUM_MLP_SLOTS, NO_MLP_LAYERS, len(VALUE_EMBED_LAYERS))
        del tensors, sd
        print(f"SNAPVOTE loaded models={label} seconds={time.time() - t0:.0f}", flush=True)
    del model, record, table_gpu, final_table
    torch.cuda.empty_cache()

    # ---------------- vote path: HiddenGPT, per-batch n-gram rows ------------------------------------------
    class HiddenGPT(GPT):
        """The record's GPT up to the final norm: returns the [T, D] input of the lm_head instead of the loss."""
        def _loss(self, x, *args):
            return x.view(-1, x.size(-1))

    hidden = build(HiddenGPT)
    hidden_c = torch.compile(hidden, dynamic=False, fullgraph=True)
    cache = hidden.ngram_cache  # [2 x val_seq_len, D]: one forward's rows, as the record's cache
    shifts = torch.arange(8, dtype=torch.uint8, device=device)
    canon = read_snapshot(files[FINAL], names={"canon_mask"})[0]["canon_mask"].to(device)

    def vote_logits(x, weight, canon_mask, input_seq):
        # GPT._loss's validation logits, line for line.
        logits = (23 * torch.sigmoid((x @ weight.type_as(x) + 5) / 7.5)).float()
        dropped = (canon_mask[input_seq, :, None] >> shifts & 1).view(logits.shape).bool()
        return logits.masked_fill(dropped, -60.0)
    vote_logits_c = torch.compile(vote_logits, dynamic=False, fullgraph=True)

    def rows(ngram_ids_cpu):
        ids = torch.from_numpy(ngram_ids_cpu).long()
        uniq, inv = torch.unique(ids, return_inverse=True)
        assert uniq.numel() <= cache.shape[0], "more n-gram rows than the cache holds"
        return uniq, inv.to(torch.int32).to(device)

    def hidden_forward(label, s, inputs, targets, cum, uniq, slots, num_tokens):
        hidden.load_state_dict(gpu_states[label], strict=True)
        apply_settings(hidden, s)
        cache[:uniq.numel()].copy_(host_tables[label].index_select(0, uniq))
        cfg = s.cfg()
        masks = build_window_masks(cum, num_tokens, cfg.ws_short, cfg.ws_long)
        with torch.no_grad():
            return hidden_c(inputs, targets, cum, slots, cfg, window_masks=masks)

    # ---------------- keys (f) ---------------------------------------------------------------------------
    routed = [l for l in order if l.startswith("step-")]
    keys = _keys(routed, headers, fm, schedule, mb, staging, MicrobatchLoader, rows, hidden_forward, own,
                 args.kmeans, sv, torch) if routed else {}

    # ---------------- vote pass --------------------------------------------------------------------------
    t0 = time.time()
    vote_s = {l: (final_settings if args.settings == "final" else own[l]) for l in order}
    K, N = len(order), len(val_batches) * val_seq
    lp, maxlp, ent = (torch.empty(K, N, dtype=torch.float32, device=device) for _ in range(3))
    sims = {kind: torch.empty(len(routed), N, dtype=torch.float32, device=device) for kind in ("mean", "kmeans")
            if routed and (kind == "mean" or args.kmeans)}
    w_pair = floats(args.weights)
    w_all = [1.0 / K] + floats(args.final_weights) if K > 2 else []
    ll_pair = {(l, w): torch.zeros((), dtype=torch.float64, device=device) for l in order[1:] for w in w_pair}
    ll_all = {w: torch.zeros((), dtype=torch.float64, device=device) for w in w_all}
    for bi, b in enumerate(val_batches):
        uniq, slots = rows(b.ngram_ids_cpu)
        hs = [hidden_forward(l, vote_s[l], b.inputs, b.targets, b.cum_seqlens, uniq, slots, val_seq) for l in order]
        base = bi * val_seq
        for kind, out in sims.items():
            out[:, base:base + val_seq] = sv.cosine_sims(hs[0], keys[kind])
        for lo in range(0, val_seq, slab):
            hi, t, inp = lo + slab, b.targets[lo:lo + slab], b.inputs[lo:lo + slab]
            ref = rest = None
            for k, l in enumerate(order):
                logp = sv.log_probs(vote_logits_c(hs[k][lo:hi], gpu_states[l]["lm_head.weight"], canon, inp))
                lp[k, base + lo:base + hi] = sv.at_targets(logp, t)
                maxlp[k, base + lo:base + hi], ent[k, base + lo:base + hi] = sv.context_features(logp)
                if k == 0:
                    ref = logp
                    continue
                for w in w_pair:
                    ll_pair[(l, w)] += sv.loglinear([ref, logp], [1 - w, w], t).double().sum()
                if w_all:
                    rest = logp / (K - 1) if rest is None else rest.add_(logp, alpha=1 / (K - 1))
            for w in w_all:
                ll_all[w] += sv.loglinear([ref, rest], [w, 1 - w], t).double().sum()
        del hs
    torch.cuda.synchronize()
    print(f"SNAPVOTE pass done batches={len(val_batches)} tokens={N} seconds={time.time() - t0:.0f}", flush=True)

    # ---------------- report -----------------------------------------------------------------------------
    loss = lambda x: float(-x.double().mean())
    vote_ref = loss(lp[0])
    for k, l in enumerate(order):
        path = rec[l] if vote_s[l].key == final_settings.key else rec_own.get(l, rec[l])
        d = abs(loss(lp[k]) - path)
        print(f"SNAPVOTE check vote_path models={l} record_path={path:.6f} vote_path={loss(lp[k]):.6f} "
              f"diff_mnat={1000 * d:.4f} tol_mnat={1000 * PATH_TOL:g}", flush=True)
        if d > PATH_TOL:
            fail(f"vote path of {l} differs from its record path by {d:.2e}")
    results = []

    def report(variant, models, value, **extra):
        results.append((value, variant, models))
        tail = "".join(f" {k}={v}" for k, v in extra.items())
        print(f"SNAPVOTE variant={variant} models={models} val_loss={value:.6f} "
              f"delta_vs_final_mnat={mnat(value, vote_ref)}{tail}", flush=True)

    sets = [(f"{FINAL}+{l}", [0, k]) for k, l in enumerate(order) if k] + ([("all", list(range(K)))] if K > 2 else [])
    for name, idx in sets:
        for w in (w_pair if len(idx) == 2 else w_all):
            weights = [1 - w, w] if len(idx) == 2 else [w] + [(1 - w) / (K - 1)] * (K - 1)
            tag = "uniform" if len(idx) > 2 and w == w_all[0] else f"{w:g}"
            report(f"prob:{'w_final' if len(idx) > 2 else 'w_snap'}={tag}", name, loss(sv.prob_vote(lp[idx], weights)))
            acc = ll_pair[(order[idx[1]], w)] if len(idx) == 2 else ll_all[w]
            report(f"loglin:{'w_final' if len(idx) > 2 else 'w_snap'}={tag}", name, float(-acc / N))
        chosen, choice = sv.switch(lp[idx], maxlp[idx])
        report("switch:maxp", name, loss(chosen), picked_final=f"{float((choice == 0).double().mean()):.3f}")
        for score_name, score in (("maxp", maxlp[idx].exp()), ("negent", -ent[idx])):
            for beta in floats(args.betas):
                report(f"soft:{score_name}:beta={beta:g}", name, loss(sv.soft_vote(lp[idx], score, beta)))
    if routed:
        ridx = [order.index(l) for l in routed]
        for kind, s in sims.items():
            best, gap = sv.best_and_gap(s)
            for tq in floats(args.threshold_q):
                thr = sv.lower_quantile(best, tq) if tq > 0 else float("-inf")
                for eq in floats(args.eps_q):
                    eps = sv.lower_quantile(gap, eq) if eq > 0 else 0.0
                    for tau in floats(args.taus):
                        out, fb, top = sv.route(lp[0], lp[ridx], s, tau, thr, eps)
                        frac = ",".join(f"{l}:{float(((top == j) & ~fb).double().mean()):.3f}" for j, l in enumerate(routed))
                        report(f"route:{kind}:tau={tau:g}:thr_q={tq:g}:eps_q={eq:g}", "final+steps", loss(out),
                               thr=f"{thr:.4f}", eps=f"{eps:.4f}", fallback=f"{float(fb.double().mean()):.3f}", routed=frac)
    families = {}
    for value, variant, models in results:
        fam = variant.split(":")[0]
        if fam not in families or value < families[fam][0]:
            families[fam] = (value, variant, models)
    for fam, (value, variant, models) in families.items():
        print(f"SNAPVOTE best family={fam} variant={variant} models={models} val_loss={value:.6f} "
              f"delta_vs_final_mnat={mnat(value, vote_ref)}", flush=True)
    if results:
        value, variant, models = min(results)
        print(f"SNAPVOTE summary best_variant={variant} models={models} val_loss={value:.6f} "
              f"delta_vs_final_mnat={mnat(value, vote_ref)} variants={len(results)} (in-sample: the grid is chosen "
              f"on these tokens)", flush=True)
    print(f"SNAPVOTE status=pass seconds={time.time() - t_start:.0f}", flush=True)


def _mem_available():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _shard_tokens(path):
    with open(path, "rb") as f:
        header = f.read(12)
    return int.from_bytes(header[8:12], "little")


def _heldout(args, fm, schedule, val_seq, staging, validation_batches):
    """A slice of a training shard the run never read: its first token must lie past HELDOUT_MARGIN x the
    tokens the run trained on (the loader reads shards in sorted order and skips at most a document per
    microbatch). Returns (batches or [], note)."""
    if args.heldout_tokens <= 0:
        return [], "SNAPVOTE heldout skipped reason=--heldout-tokens 0"
    if args.heldout_tokens % val_seq:
        return [], f"SNAPVOTE heldout skipped reason=--heldout-tokens is not a multiple of {val_seq}"
    shards = sorted(glob.glob(fm["train_files"]))
    trained = sum(schedule.lookup(s)[0].batch_size for s in range(fm["total_steps"]))
    choice = args.heldout_file or (shards[-1] if shards else "")
    if choice not in shards:
        return [], f"SNAPVOTE heldout skipped reason=shard {choice!r} is not one of the training shards"
    before = sum(_shard_tokens(s) for s in shards[:shards.index(choice)])
    if before < HELDOUT_MARGIN * trained:
        return [], (f"SNAPVOTE heldout skipped reason=shard {choice} starts at token {before}, not past "
                    f"{HELDOUT_MARGIN:g}x the {trained} trained tokens (download more shards or pass --heldout-file)")
    batches = list(validation_batches(choice, args.heldout_tokens, val_seq, staging))
    return batches, (f"SNAPVOTE heldout shard={choice} tokens={args.heldout_tokens} starts_at={before} "
                     f"trained_tokens={trained}")


def _low_rank(label, sd, final_sd, table, final_table, ranks, sv, attn_order, mlp_slots, no_mlp, num_ve):
    """Per matrix type: relative Frobenius change and the energy of the difference in its top singular values."""
    def matrices(state):
        qk = state["qk_bank"][:6 * len(attn_order)]
        vo = state["vo_bank"][:2 * len(attn_order)]
        yield from (("qk", m) for m in qk)
        yield from (("v" if i % 2 == 0 else "o", m) for i, m in enumerate(vo))
        mlp = state["mlp_bank"]
        for slot in range(mlp_slots):
            if slot not in no_mlp:
                yield "mlp_fc", mlp[slot, 0]
                yield "mlp_proj", mlp[slot, 1]
        yield "lm_head", state["lm_head.weight"]
        yield "embed", state["embed.weight"]
        yield from (("value_embeds", m) for m in state["value_embeds"].view(num_ve, -1, state["value_embeds"].shape[-1]))

    acc = {}
    for (kind, m), (_, f) in zip(matrices(sd), matrices(final_sd), strict=True):
        a = acc.setdefault(kind, dict(n=0, sq=[], ref=0.0))
        a["n"] += 1
        a["sq"].append(sv.sq_singular_values(m, f))
        a["ref"] += float(f.double().pow(2).sum())
    a = acc["ngram_table"] = dict(n=1, sq=[sv.sq_singular_values(table, final_table)], ref=0.0)
    for lo in range(0, final_table.shape[0], 1 << 16):
        a["ref"] += float(final_table[lo:lo + (1 << 16)].double().pow(2).sum())
    for kind, a in acc.items():
        total = sum(float(s.sum()) for s in a["sq"])
        kept = [sum(float(s[:r].sum()) for s in a["sq"]) / total if total > 0 else 1.0 for r in ranks]
        rel = (total / a["ref"]) ** 0.5 if a["ref"] > 0 else float("nan")
        print(f"SNAPRANK models={label} type={kind} matrices={a['n']} rel_frob={rel:.5f} "
              + " ".join(f"r{r}={k:.4f}" for r, k in zip(ranks, kept)), flush=True)


def _keys(labels, headers, fm, schedule, mb, staging, MicrobatchLoader, rows, hidden_forward, own, kmeans, sv, torch):
    """Each step snapshot's key: the mean (and k-means centroids) of its final normed hidden state over the
    training tokens of its key window, from a replay of the training loader, CRC-checked against the run."""
    t0 = time.time()
    windows = {l: tuple(headers[l]["meta"]["key_window"]) for l in labels}
    for l, (lo, hi) in windows.items():
        assert (lo, hi) == key_window(int(l.removeprefix("step-"))), l
    need = {s for lo, hi in windows.values() for s in range(lo, hi)}
    crc = {l: 0 for l in labels}
    kept = {}
    loader = MicrobatchLoader(fm["train_files"], mb, staging)
    for step in range(max(hi for _, hi in windows.values())):
        # The trainer's loader reads a fresh shard on its partial BOS index (first 6M tokens) until the full
        # scan lands, far within one step; waiting for the scan here gives the same slices at replay speed.
        loader.shard._ready.wait()
        stage, _ = schedule.lookup(step)
        batches = loader.next_step(stage.batch_size // mb, stage.train_max_seq_len)
        if step in need:
            kept[step] = [(b.inputs, b.targets, b.cum_seqlens, b.ngram_ids_cpu) for b in batches]
            for l, (lo, hi) in windows.items():
                if lo <= step < hi:
                    for b in batches:
                        crc[l] = zlib.crc32(b.inputs_cpu, crc[l])
    for l in labels:
        ok = crc[l] == headers[l]["meta"]["data_crc32"]
        print(f"SNAPKEY models={l} window={windows[l][0]}-{windows[l][1] - 1} data_crc32={crc[l]} "
              f"run={headers[l]['meta']['data_crc32']} status={'pass' if ok else 'fail'}", flush=True)
        if not ok:
            print("SNAPVOTE status=fail reason=the loader replay differs from the run's key window", flush=True)
            raise SystemExit(1)
    means, cents = [], []
    for l in labels:
        lo, hi = windows[l]
        total, count, sample = None, 0, []
        for step in range(lo, hi):
            for inputs, targets, cum, ngram_ids_cpu in kept[step]:
                uniq, slots = rows(ngram_ids_cpu)
                h = hidden_forward(l, own[l], inputs, targets, cum, uniq, slots, mb)
                s = h.double().sum(0)
                total = s if total is None else total + s
                count += h.shape[0]
                sample.append(h[::KMEANS_STRIDE].float())
        means.append((total / count).float()[None])
        if kmeans:
            cents.append(sv.spherical_kmeans(torch.cat(sample), kmeans))
        print(f"SNAPKEY models={l} tokens={count} mean_norm={float(means[-1].norm()):.4f} "
              f"kmeans={kmeans} samples={sum(x.shape[0] for x in sample)}", flush=True)
    keys = {"mean": torch.stack(means)}
    if kmeans:
        keys["kmeans"] = torch.stack(cents)
    print(f"SNAPKEY done models={len(labels)} seconds={time.time() - t0:.0f}", flush=True)
    return keys


if __name__ == "__main__":
    main()
