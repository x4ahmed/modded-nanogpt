"""Locate the first non-finite value of a pr-baseline (PR #414 port) training step in ONE GPU run.

Run inside a one-RTX-5090 allocation (sbatch or tmux), from the checkout root:
    python -u tests/diagnose_pr414.py                 # all cases (~15-25 min)
    python -u tests/diagnose_pr414.py --cases eager   # a subset; --steps / --tokens to narrow further
    python -u tests/diagnose_pr414.py --only moe      # ~2 min: only the MoE kernel check (no trainer, no model)

It builds the production trainer exactly as train_gpt_rtx.py does (stopping before the warmup; the start-up kernel checks
are reported instead of asserted), takes one training microbatch, and runs its forward + backward once per case from
the same weights. Probes sit on every block boundary (n-gram embedding, each attention layer's QKV / FlexAttention /
output, each MLP and MoE, the copy pointer, the loss): forward values are checked in forward order and gradients in
backward order, so the first non-finite gradient names the block whose backward produced it (between the last finite
probe and that one). Switch cases replace one suspect each with a plain-torch version, so the case that turns finite
names the culprit. Every case prints one line:

    DIAG case=<name> step=<s> status=<ok|NONFINITE|error> loss=<sum> fwd_first_bad=<probe> bwd_first_bad=<probe>
         last_good_bwd=<probe> sink=<ok|BAD> bad_grads=<count>:<names>

and the run ends with DIAG_SUMMARY lines. Paste everything that starts with DIAG.
"""
import argparse
import contextlib
import math
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ("kernels", "compiled", "eager", "eager_plain_ce", "eager_copy_detached", "eager_no_ssmax", "eager_mlp_bf16",
         "eager_moe_bf16", "eager_torch_ce", "eager_all_plain", "blocks", "stages")


def configure():
    for key in [k for k in os.environ if k.startswith("RTX_") and k != "RTX_STRATIFIED_SOFTMAX"]:
        del os.environ[key]
    os.environ.pop("NUM_SCHEDULED_ITERATIONS", None)
    os.environ.update(PORTABLE="1", TRAIN_SEED="999", RTX_MAX_STEPS="2", RTX_MICROBATCH_TOKENS="16384",
                      RTX_NGRAM_DIVISOR="32", RTX_VAL_SEQ_LEN="65536", RTX_EVAL_CE_SLAB_ROWS="4096",
                      RTX_WARMUP_MICROBATCHES="2", RTX_MIN_HEADROOM_GIB="1.5",
                      PYTORCH_ALLOC_CONF="expandable_segments:True")


# ---------------------------------------------------------------------------------------------------------------------
# Probes (CPU-testable: tests/test_pr414_port.py)

class ProbeLog:
    """Forward and backward finiteness of named tensors, in the order they happen."""

    def __init__(self):
        self.forward, self.backward = [], []
        self.active = True

    def first_bad(self, entries):
        return next((name for name, ok, _ in entries if not ok), None)

    def last_good_before_bad(self, entries):
        good = None
        for name, ok, _ in entries:
            if not ok:
                return good
            good = name
        return good


def _stats(t):
    import torch
    t = t.detach()
    if t.numel() == 0 or not t.is_floating_point():
        return True, 0.0
    finite = bool(torch.isfinite(t).all())
    amax = float(t.float().abs().nan_to_num(nan=float("inf")).max()) if t.numel() else 0.0
    return finite, amax


def make_probe(log: ProbeLog):
    import torch

    class Probe(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, name):
            ctx.name = name
            log.forward.append((name, *_stats(x)))
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad):
            log.backward.append((ctx.name, *_stats(grad)))
            return grad, None

    def probe(x, name):
        if not log.active or not isinstance(x, torch.Tensor) or not x.is_floating_point():
            return x
        if not x.requires_grad:
            log.forward.append((name, *_stats(x)))
            return x
        return Probe.apply(x, name)
    return probe


# ---------------------------------------------------------------------------------------------------------------------
# Plain-torch stand-ins for the suspects (CPU-testable)

def moe_reference(normed, w_fc, w_proj, router_w, post, num_experts):
    """The MoE layer of model/moe.py in plain torch (top-1, gate * post on the output), differentiable."""
    import torch
    import torch.nn.functional as F
    xin = normed.reshape(-1, normed.shape[-1])
    T = xin.shape[0]
    probs = torch.softmax(F.linear(xin, router_w).float(), dim=-1)
    gate, expert = probs.max(dim=-1)
    scale = gate if post is None else gate * post.float().reshape(())
    out = torch.zeros(T, w_proj.shape[-1], dtype=xin.dtype, device=xin.device)
    for e in range(num_experts):
        rows = (expert == e).nonzero(as_tuple=True)[0]
        if rows.numel():
            hidden = torch.relu(xin[rows] @ w_fc[e].T).square()
            out = out.index_add(0, rows, (hidden @ w_proj[e]) * scale[rows, None].to(xin.dtype))
    counts = torch.bincount(expert, minlength=num_experts)
    aux = num_experts * (counts.float() / T * probs.mean(0)).sum()
    return out.view(normed.shape[:-1] + (w_proj.shape[-1],)), aux


def sampled_ce_reference(x, lm_head_weight, candidates, target_pos, a=23.0, b=5.0, c=7.5):
    """Next-token softcapped CE over the candidate columns (or the full vocabulary), plain torch, per token."""
    import torch
    w = lm_head_weight if candidates is None else lm_head_weight[:, candidates]
    z = a * torch.sigmoid((x.reshape(-1, x.shape[-1]) @ w.type_as(x)).float().add(b) / c)
    return torch.logsumexp(z, dim=-1) - z.gather(1, target_pos[:, None])[:, 0]


# ---------------------------------------------------------------------------------------------------------------------
# The GPU run

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
    parser.add_argument("--tokens", type=int, default=16384)
    parser.add_argument("--steps", nargs="+", type=int, default=[300, 900, 1000, 1040],
                        help="steps of the 'stages' case (the others run step 0)")
    parser.add_argument("--only", choices=["moe"], help="moe: only the start-up MoE kernel check, then exit")
    args = parser.parse_args()
    configure()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import torch
    print(f"DIAG_ENV device={torch.cuda.get_device_name(0)} torch={torch.__version__} cuda={torch.version.cuda} "
          f"cpus={len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()}", flush=True)
    if args.only == "moe":
        from track_1_short.model.moe import MOE_EXPERTS, MOE_TOPK
        from track_1_short.perf.kernels import moe_mlp
        from track_1_short.portable.kernel_checks import check_moe_kernels
        moe_mlp.prime_grouped_stage_cache(MOE_EXPERTS, MOE_TOPK, g3_k=768)
        problem = check_moe_kernels()
        print(f"DIAG case=moe_only status={'ok' if problem is None else 'FAIL'} result={problem} "
              f"pointer_io={moe_mlp._pointer_io(torch.device('cuda'))} lrs_torch={sorted(moe_mlp.LRS_TORCH_FALLBACK)} "
              f"mm_cublas={sorted(str(d) for d in moe_mlp.MM_TORCH_FALLBACK)} "
              f"num_stages={dict(moe_mlp._glrs_stage_cache)}", flush=True)
        print("DIAG_DONE", flush=True)
        return
    summary = []

    def report(line):
        print(line, flush=True)
        summary.append(line)

    # ---- the production trainer, built as train_gpt_rtx.main builds it; start-up checks reported, not asserted
    entry = sys.argv[0]
    sys.argv[0] = str(ROOT / "train_gpt_rtx.py")
    try:
        import train_gpt_rtx as module
    finally:
        sys.argv[0] = entry

    def reporting(name, fn, ok=lambda r: r is None or r is True):
        def wrapped(*a, **k):
            try:
                result = fn(*a, **k)
            except Exception as exc:  # noqa: BLE001 -- reported, the run goes on
                report(f"DIAG case=startup:{name} status=error {type(exc).__name__}: {str(exc)[:300]}")
                return None if name != "ce_lut" else True
            report(f"DIAG case=startup:{name} status={'ok' if ok(result) else 'FAIL'} result={result}")
            return None if name != "ce_lut" else True
        return wrapped
    module.check_ce_lut_matches_plain = reporting("ce_lut", module.check_ce_lut_matches_plain, ok=lambda r: r is True)
    module.check_cplm_lut_matches_plain = reporting("cplm_lut", module.check_cplm_lut_matches_plain)
    module.check_truncated_backward = reporting("flex_truncated_backward", module.check_truncated_backward)
    module.check_moe_kernels = reporting("moe_kernels", module.check_moe_kernels)

    class Ready(Exception):
        pass
    captured = []
    original_init = module.Trainer.__init__

    def capture(self, *a, **k):
        original_init(self, *a, **k)
        captured.append(self)
        raise Ready()
    module.Trainer.__init__ = capture
    try:
        module.main()
    except Ready:
        pass
    finally:
        module.Trainer.__init__ = original_init
    trainer = captured[0]
    model, compiled = trainer.uncompiled, trainer.model
    tm = trainer.training_manager

    from track_1_short.model import attention as attention_mod
    from track_1_short.model import gpt as gpt_mod
    from track_1_short.model.moe import MOE_EXPERTS, MOE_INDEX
    from track_1_short.perf.kernels import cplm, moe_mlp, sampled_head
    from track_1_short.portable.attention import build_training_window_masks

    # ---- one microbatch, and the state every case restarts from (the n-gram table and the canonical mask do not change)
    tokens = args.tokens
    staging = module.PinnedBatchStaging(tokens, module.microbatch_cu_seqlens_rows(tokens), trainer.device)
    loader = module.MicrobatchLoader(module.Hyperparameters().train_files, tokens, staging)
    # Not restored: the n-gram table and the canonical mask (no case changes them), and the YaRN tables and SSMax caps,
    # which the schedule owns (the step-0 cases never move them; the stage cases advance them in step order).
    keep = lambda n: n not in ("ngram_cache", "canon_mask", "_ssmax_cap") and "yarn" not in n
    snapshot = {n: t.detach().to("cpu", copy=True) for n, t in [*model.named_parameters(), *model.named_buffers()]
                if keep(n)}

    def restore():
        with torch.no_grad():
            for n, t in [*model.named_parameters(), *model.named_buffers()]:
                if n in snapshot:
                    t.copy_(snapshot[n])
        model.mlp_quantize_calls = 0
        model.rearm_fp8_bootstrap()
        model.quantize_attn_fp8()
        model.quantize_mlp_fp8(refresh_lm=True)
        model.quantize_moe_full()
        for p in model.parameters():
            p.grad = None
        trainer.value_embeds.grad_accum.zero_()

    batches = {}

    def batch_for(step):
        stage = tm.schedule.lookup(step)[0]
        key = stage.train_max_seq_len
        if key not in batches:
            batches[key] = loader.next_step(1, stage.train_max_seq_len)[0]
        return batches[key]

    log = ProbeLog()
    probe = make_probe(log)

    def run_case(name, step, use_compiled=False):
        """One forward + backward of the microbatch at `step`; one DIAG line."""
        restore()
        log.forward.clear()
        log.backward.clear()
        log.active = not use_compiled
        line = f"DIAG case={name} step={step}"
        try:
            tm.advance_schedule(step)
            sampled_head.STEP_ROWS = tm.schedule.lookup(step)[0].batch_size // 8
            batch = batch_for(step)
            cfg = tm.get_forward_args()
            masks, short = build_training_window_masks(batch.cum_seqlens, tokens, cfg.ws_short, cfg.ws_long,
                                                       cfg.ws_short_bwd)
            sampled = trainer.sampled.prepare(step, batch.targets_cpu, model.lm_head_f8_col)
            sink = trainer.ngram.grad_sink(tokens)
            model.train()
            net = compiled if use_compiled else model
            # Eager only: the in-place bank gradients (moe_bank_grad, mlp_bank_grad) are saved for backward by every
            # MoE / MLP op and written by the backward of the ones before it, which autograd's per-op version check
            # rejects ("modified by an inplace operation"). The compiled graph has one backward and no such check;
            # identity saved-tensor hooks skip the check here, as the graph does.
            hooks = (contextlib.nullcontext() if use_compiled
                     else torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t))
            with hooks:
                losses = net(batch.inputs, batch.targets, batch.cum_seqlens, batch.ngram_ids, tm.get_forward_args(sampled),
                             ngram_sink=sink, value_embed_grad=trainer.value_embeds.grad_accum, window_masks=masks)
            loss = losses.sum()
            loss_value = float(loss.detach())
            if short is not None:
                short.enter_backward()
            loss.backward()
            torch.cuda.synchronize()
            bad = [n for n, p in model.named_parameters() if p.grad is not None and not _stats(p.grad)[0]]
            for n in ("moe_bank_grad", "mlp_bank_grad"):
                if hasattr(model, n) and not _stats(getattr(model, n))[0]:
                    bad.append(n)
            if not _stats(trainer.value_embeds.grad_accum)[0]:
                bad.append("value_embeds.grad_accum")
            sink_ok = sink.grad is not None and _stats(sink.grad)[0]
            fwd_bad, bwd_bad = log.first_bad(log.forward), log.first_bad(log.backward)
            status = "ok" if (sink_ok and not bad and math.isfinite(loss_value)) else "NONFINITE"
            line += (f" status={status} loss={loss_value:.6g} fwd_first_bad={fwd_bad} bwd_first_bad={bwd_bad} "
                     f"last_good_bwd={log.last_good_before_bad(log.backward) if bwd_bad else None} "
                     f"sink={'ok' if sink_ok else 'BAD'} bad_grads={len(bad)}:{','.join(bad[:12])}")
            if status != "ok" and not use_compiled:
                for kind, entries in (("fwd", log.forward), ("bwd", log.backward)):
                    first = next((i for i, (_, ok, _) in enumerate(entries) if not ok), None)
                    if first is not None:
                        lo = max(0, first - 4)
                        trail = " ".join(f"{n}={'ok' if ok else 'BAD'}({m:.3g})" for n, ok, m in entries[lo:first + 3])
                        print(f"DIAG_TRACE case={name} {kind} ... {trail}", flush=True)
            sink.grad = None
        except Exception as exc:  # noqa: BLE001 -- one case failing must not stop the others
            line += f" status=error {type(exc).__name__}: {str(exc)[:300]}"
            traceback.print_exc()
            torch.cuda.empty_cache()
        report(line)

    # ---- probes on every block boundary (eager cases), and the switches
    order = {}

    @contextlib.contextmanager
    def patched(obj, name, value):
        old = getattr(obj, name)
        setattr(obj, name, value)
        try:
            yield
        finally:
            setattr(obj, name, old)

    layer_of = {id(m): int(i) for i, m in model.attn.items()}
    current = {"layer": None}
    orig = dict(attn_forward=attention_mod.CausalSelfAttention.forward, mlp=gpt_mod.GPT._mlp, moe=gpt_mod.GPT._moe,
                loss=gpt_mod.GPT._loss, ngram=gpt_mod.ngram_embedding, ve=gpt_mod.value_embed_lookup,
                qkv=attention_mod.PackedFP8QKV, flex=attention_mod.flex_attention, copy=cplm.copy_sink_probs,
                cplm_loss=gpt_mod.cplm_loss)
    compiled_flex = torch.compile(orig["flex"], dynamic=False, fullgraph=True)
    blocks = {}

    def block(key, fn):
        """The 'blocks' case: each block compiled on its own (fullgraph), probes outside it."""
        if not current.get("blocks"):
            return fn
        if key not in blocks:
            blocks[key] = torch.compile(fn, dynamic=False, fullgraph=True)
        return blocks[key]

    def attn_forward(self, x, attn_args, qk_w, v_w, o_w, qkv_fp8=None):
        layer = layer_of[id(self)]
        current["layer"] = layer
        x = probe(x, f"attn{layer}.in")
        out = block(("attn", layer), orig["attn_forward"].__get__(self))(x, attn_args, qk_w, v_w, o_w, qkv_fp8)
        return probe(out, f"attn{layer}.out")

    def qkv(*a):
        if current.get("blocks"):  # inside a compiled block: no probes (they would break its graph)
            return orig["qkv"](*a)
        q, k, v = orig["qkv"](*a)
        layer = current["layer"]
        return probe(q, f"attn{layer}.q"), probe(k, f"attn{layer}.k"), probe(v, f"attn{layer}.v")

    def flex(q, k, v, **kw):
        if current.get("blocks"):
            return orig["flex"](q, k, v, **kw)
        layer = current["layer"]
        return probe(compiled_flex(q, k, v, **kw), f"attn{layer}.flex_out")

    def mlp(self, x, c_fc, c_proj, fp8_args):
        n = order["mlp"] = order.get("mlp", 0) + 1
        x = probe(x, f"mlp#{n}.in")
        return probe(block(("mlp", n), orig["mlp"].__get__(self))(x, c_fc, c_proj, fp8_args), f"mlp#{n}.out")

    def moe(self, layer, normed, moe_weights, post):
        normed = probe(normed, f"moe{layer}.in")
        out, aux = block(("moe", layer), orig["moe"].__get__(self))(layer, normed, moe_weights, post)
        return probe(out, f"moe{layer}.out"), probe(aux, f"moe{layer}.aux")

    def loss(self, x, *a):
        x = probe(x, "loss.in")
        return probe(block(("loss",), orig["loss"].__get__(self))(x, *a), "loss.out")

    def ngram(*a):
        return probe(orig["ngram"](*a), "ngram_embed.out")

    def copy(*a):
        if current.get("blocks"):
            return orig["copy"](*a)
        p_copy, a_sink = orig["copy"](*a)
        return probe(p_copy, "copy.p_copy"), probe(a_sink, "copy.a_sink")

    probes = [(attention_mod.CausalSelfAttention, "forward", attn_forward), (attention_mod, "PackedFP8QKV", qkv),
              (attention_mod, "flex_attention", flex), (gpt_mod.GPT, "_mlp", mlp), (gpt_mod.GPT, "_moe", moe),
              (gpt_mod.GPT, "_loss", loss), (gpt_mod, "ngram_embedding", ngram), (cplm, "copy_sink_probs", copy)]

    # switches
    def plain_ce():
        return patched(cplm, "CE_LUT_ROWS", 1 << 30)  # n_rows % CE_LUT_ROWS != 0 -> the plain CPLM kernel

    def copy_detached():
        return patched(cplm, "copy_sink_probs", lambda *a: tuple(t.detach() for t in copy(*a)))

    def no_ssmax():
        return patched(attention_mod, "PackedFP8QKV", lambda *a: qkv(*a[:-2], None, None))

    def mlp_bf16():
        def plain(self, x, c_fc, c_proj, fp8_args):
            fold = fp8_args[16] if fp8_args is not None and len(fp8_args) > 16 else None
            out = torch.relu(x @ c_fc.T).square() @ c_proj
            return out * fold if fold is not None else out
        return patched(gpt_mod.GPT, "_mlp", lambda self, x, c_fc, c_proj, fp8_args:
                       probe(plain(self, probe(x, "mlp.in"), c_fc, c_proj, fp8_args), "mlp.out"))

    def moe_bf16():
        def ref(self, layer, normed, moe_weights, post):
            w_fc, w_proj, router = moe_weights[MOE_INDEX[layer]]
            out, aux = moe_reference(probe(normed, f"moe{layer}.in"), w_fc, w_proj, router, post, MOE_EXPERTS)
            return probe(out, f"moe{layer}.out"), aux
        return patched(gpt_mod.GPT, "_moe", ref)

    def torch_ce():
        def ref_loss(m, x, input_seq, target_seq, seqlens, mtp_weights, prefix_weight, sampled_loss, slab_rows):
            n = target_seq.numel()
            if sampled_loss is None:
                return sampled_ce_reference(x, m.lm_head.weight, None, target_seq)
            P = sampled_loss.rows.shape[0]
            return sampled_ce_reference(x, m.lm_head.weight, trainer.sampled.candidates[:P],
                                        sampled_loss.target_pos[:n])
        return patched(gpt_mod, "cplm_loss", ref_loss)

    switches = {"eager": [], "eager_plain_ce": [plain_ce], "eager_copy_detached": [copy_detached],
                "eager_no_ssmax": [no_ssmax], "eager_mlp_bf16": [mlp_bf16], "eager_moe_bf16": [moe_bf16],
                "eager_torch_ce": [torch_ce], "eager_all_plain": [mlp_bf16, moe_bf16, torch_ce]}

    # ---- the cases
    if "kernels" in args.cases:
        try:  # MoE fp8 layer vs plain torch, random c_proj (the model starts with c_proj = 0)
            restore()
            with torch.no_grad():
                bank = model.moe_bank.data.view(len(MOE_INDEX), 2, MOE_EXPERTS, -1, model.moe_bank.shape[-1])
                bank[:, 1].normal_(0, 0.02)
            model.quantize_moe_full()
            layer = next(iter(MOE_INDEX))
            weights = [(*w.unbind(0), r) for w, r in zip(bank.unbind(0), model.moe_router.bfloat16().unbind(0))]
            post = model.post_lambdas[layer, 1].bfloat16()
            x = (torch.randn(tokens, model.moe_bank.shape[-1], device="cuda") * 1.0).bfloat16().requires_grad_(True)
            g = torch.randn(tokens, model.moe_bank.shape[-1], device="cuda").bfloat16()
            model.train()
            out, aux = orig["moe"](model, layer, x, weights, post)
            (out.float() * g.float()).sum().backward()
            dx = x.grad.clone()
            x.grad = None
            ref, _ = moe_reference(x, weights[MOE_INDEX[layer]][0], weights[MOE_INDEX[layer]][1],
                                   weights[MOE_INDEX[layer]][2], post, MOE_EXPERTS)
            (ref.float() * g.float()).sum().backward()
            rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))
            finite = _stats(out)[0] and _stats(dx)[0] and _stats(model.moe_bank_grad)[0]
            report(f"DIAG case=kernels:moe_fp8_vs_torch status={'ok' if finite else 'NONFINITE'} "
                   f"out_rel={rel(out, ref):.3g} dx_rel={rel(dx, x.grad):.3g} out_finite={_stats(out)[0]} "
                   f"dx_finite={_stats(dx)[0]} bank_grad_finite={_stats(model.moe_bank_grad)[0]} "
                   f"num_stages={dict(moe_mlp._glrs_stage_cache)}")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            report(f"DIAG case=kernels:moe_fp8_vs_torch status=error {type(exc).__name__}: {str(exc)[:300]}")
    if "compiled" in args.cases:
        run_case("compiled", 0, use_compiled=True)  # the gate's own path: reproduces (or not) the failure
    with contextlib.ExitStack() as stack:
        for obj, name, value in probes:
            stack.enter_context(patched(obj, name, value))
        for case, switch in switches.items():
            if case in args.cases:
                with contextlib.ExitStack() as inner:
                    for make in switch:
                        inner.enter_context(make())
                    order.clear()
                    run_case(case, 0)
        if "blocks" in args.cases:
            current["blocks"] = True
            order.clear()
            run_case("blocks", 0)
            current["blocks"] = False
        if "stages" in args.cases:
            for step in sorted(args.steps):
                order.clear()
                run_case("stage_eager", step)
    print("DIAG_SUMMARY ---", flush=True)
    for line in summary:
        print("DIAG_SUMMARY " + line, flush=True)
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
