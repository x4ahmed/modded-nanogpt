"""NanoGPT speedrun track 1 (open PR #414, on #406 / #404 / #397 / #396 / #393) on ONE GPU: the RTX 5090 port.

The port of record #92 (rtx-local-v2, branch baseline) carried over to PR #414's trainer: same portable/ layer, plus
what #414 adds that one process has to do itself (the in-place expert / MLP bank gradients, the experts' fp8
publication, the sampled lm_head dW keyed to the record's rows per rank, the truncated attention backward as a
FlexAttention mask).

Launch:  bash run_rtx.sh                    (full run: warmup, then the timed run and final validation)
         RTX_PREFLIGHT=1 bash run_rtx.sh    (memory preflight: warmup + one validation forward, then exit)

The model, optimizer, schedules and kernels are the record's (track_1_short/). What one GPU changes lives
in track_1_short/portable/ (see its __init__): each step runs the record's 8
ranks as K sequential microbatches, attention is FlexAttention instead of the Hopper-only FA3 build, the
n-gram table is whole on the GPU at reduced size, and nothing is captured as a CUDA graph.
"""
import os
import sys

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ.setdefault("PORTABLE", "1")
assert os.environ["PORTABLE"] == "1", "train_gpt_rtx.py is the PORTABLE=1 trainer"
# Plain `python train_gpt_rtx.py` works too: a one-process group needs only these.
for _key, _value in (("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "1"),
                     ("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", "29517")):
    os.environ.setdefault(_key, _value)

from track_1_short.run_log import log_environment, read_source, start_run_log

# Read the source ASAP, for the run log.
code = read_source(sys.argv[0])

import copy
import gc
import time

import torch

torch.empty(1, device=f"cuda:{os.environ['LOCAL_RANK']}", requires_grad=True).backward()  # prevents a bug on some systems
import torch._dynamo as dynamo
import torch.distributed as dist
from torch import nn

from track_1_short.canonical_mask import BackgroundCanonicalMask
from track_1_short.config import (
    LR_COOLDOWN_FRAC,
    SPLIT_EMBED_STAGE,
    TRAINING_STAGES,
    WS_POST_YARN_EXT,
    Hyperparameters,
)
from track_1_short.data import cu_seqlens_rows
from track_1_short.distributed import setup_distributed
from track_1_short.exact_levers import LEVERS as EXACT_LEVERS, MLP_GRAD_IN_PLACE
from track_1_short.model.gpt import GPT
from track_1_short.model.moe import MOE_EXPERTS, MOE_HIDDEN, MOE_TOPK
from track_1_short.model.prefix_prediction import build_prefix_table_bucket
from track_1_short.ngram_table import NGRAM_DIM, NGRAM_VOCAB_SIZE, is_update_step
from track_1_short.optim.anvil import anvil_bank_update
from track_1_short.perf.kernels import cplm, mlp_g3, moe_mlp, sampled_head
from track_1_short.perf.kernels.cross_entropy import (
    CE_KERNEL_VOCAB_SIZE,
    ce_fwd_bwd_kernel,
    ce_fwd_bwd_lut_kernel,
    check_ce_lut_matches_plain,
)
from track_1_short.perf.kernels.mlp import mlp_block_n, prime_stage_cache
from track_1_short.perf.kernels.moe_mlp import prime_grouped_stage_cache
from track_1_short.perf.kernels.sampled_cross_entropy import SAMPLED_CE_KERNELS, SAMPLED_CE_LUT_KERNELS
from track_1_short.perf.pinned_batches import PinnedBatchStaging
from track_1_short.portable import config as rtx
from track_1_short.portable.attention import build_training_window_masks, build_window_masks, check_truncated_backward
from track_1_short.portable.data import MicrobatchLoader, microbatch_cu_seqlens_rows, validation_batches
from track_1_short.portable.grads import GradAccumulator
from track_1_short.portable.kernel_checks import check_cplm_lut_matches_plain, check_moe_kernels
from track_1_short.portable.memory import MemoryReport, gib
from track_1_short.portable.profile_window import ProfileWindow
from track_1_short.portable.sampled import PortableSampledSoftmax
from track_1_short.portable.tables import LocalNgramTable, LocalTables, LocalValueEmbeds
from track_1_short.sampled_softmax import ALL_CANDIDATE_COUNTS
from track_1_short.schedule import TrainingSchedule
from track_1_short.tail_average import TailAverages
from track_1_short.training import TrainingManager

dynamo.config.recompile_limit = 64
PRINT_EVERY = 25
PREFLIGHT = os.environ.get("RTX_PREFLIGHT") == "1"


def to_cpu(obj):
    """Deep copy with every tensor on the host: the warmup backup must not double GPU memory."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


class Trainer:
    """Everything one training step touches, built once in main()."""

    def __init__(self, model, uncompiled, training_manager, sampled, ngram, value_embeds, grads, device):
        self.model = model
        self.uncompiled = uncompiled
        self.training_manager = training_manager
        self.sampled = sampled
        self.ngram = ngram
        self.value_embeds = value_embeds
        self.grads = grads
        self.device = device

    def train_step(self, step: int, batches, tables: LocalTables) -> torch.Tensor:
        """One optimizer step over the step's microbatches; returns the summed training loss (device).
        `tables` decides whether this step is an update event of the n-gram table and value_embeds."""
        tm, model = self.training_manager, self.model
        do_adam = tm.is_adam_step(step)
        windows = tm.get_forward_args()
        # The sampled lm_head dW follows the record's rows per rank on this step, not the microbatch's
        # (perf/kernels/sampled_head.py STEP_ROWS); the compiled graphs specialize on it.
        sampled_head.STEP_ROWS = tm.schedule.lookup(step)[0].batch_size // rtx.VIRTUAL_WORLD
        loss_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        for batch in batches:
            tokens = batch.inputs.numel()
            masks, short_window = build_training_window_masks(batch.cum_seqlens, tokens, windows.ws_short,
                                                              windows.ws_long, windows.ws_short_bwd)
            # After the last fp8 refresh (end of the previous step), so the gathered rows are current.
            sampled_loss = self.sampled.prepare(step, batch.targets_cpu, self.uncompiled.lm_head_f8_col)
            sink = self.ngram.grad_sink(tokens)
            loss = model(batch.inputs, batch.targets, batch.cum_seqlens, batch.ngram_ids, tm.get_forward_args(sampled_loss),
                         ngram_sink=sink, value_embed_grad=self.value_embeds.grad_accum, window_masks=masks).sum()
            if short_window is not None:
                short_window.enter_backward()  # the record's truncated attention backward (stages 1-2)
            loss.backward()
            self.ngram.accumulate_grad(batch.ngram_ids, sink.grad)
            sink.grad = None
            self.grads.collect()
            loss_sum += loss.detach()
        self.grads.release(do_adam)
        deferred = tm.step_optimizers(step, tables, frozenset())
        assert not deferred
        # The record refreshes the fp8 weight caches right before the next forward (deferred_gathers.py);
        # with nothing in flight here, right after the update is the same point, in its order: attention, the
        # experts' column-major cache (their rows were quantized by the optimizer's publication), the MLP. lm_head
        # only changes on Adam steps, so only those refresh its fp8 copies.
        self.uncompiled.quantize_attn_fp8()
        self.uncompiled.build_moe_cols()
        self.uncompiled.quantize_mlp_fp8(refresh_lm=do_adam)
        return loss_sum


def main():
    args = Hyperparameters()
    env = setup_distributed()
    if args.train_seed is not None:
        torch.manual_seed(args.train_seed)
    device = env.device
    mb_tokens = rtx.MICROBATCH_TOKENS
    for stage in TRAINING_STAGES:
        assert stage.batch_size % mb_tokens == 0, f"batch {stage.batch_size} is not a multiple of {mb_tokens}-token microbatches"
    val_seq = rtx.VAL_SEQ_LEN
    assert args.val_tokens % val_seq == 0

    staging = PinnedBatchStaging(max(mb_tokens, val_seq),
                                 max(microbatch_cu_seqlens_rows(mb_tokens), cu_seqlens_rows(val_seq)), device)
    schedule = TrainingSchedule(
        TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations, device=device,
        cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE, ws_post_yarn_ext=WS_POST_YARN_EXT,
    )
    total_steps = schedule.total_steps if rtx.MAX_STEPS is None else min(rtx.MAX_STEPS, schedule.total_steps)
    full_run = total_steps == schedule.total_steps

    print0, flush_log = start_run_log(True, args.run_id)
    log_environment(print0, code)
    memory = MemoryReport(print0, device)
    microbatches = [s.batch_size // mb_tokens for s in TRAINING_STAGES]
    print0(f"rtx-pr414: one GPU ({torch.cuda.get_device_name(device)}), {mb_tokens}-token microbatches "
           f"{microbatches} per step by stage, n-gram table {NGRAM_VOCAB_SIZE:,} rows (1/{rtx.NGRAM_DIVISOR} of the "
           f"record's), validation {val_seq}-token forwards, MLP tile 128x{mlp_block_n()}, eval CE slab "
           f"{rtx.EVAL_CE_SLAB_ROWS} rows, steps {total_steps}/{schedule.total_steps}"
           f"{' (PREFLIGHT)' if PREFLIGHT else ''}", console=True)
    flush_log()

    ########################################
    #          Model and optimizer         #
    ########################################
    model: nn.Module = GPT(
        vocab_size=50257, num_layers=11, num_heads=6, head_dim=128, model_dim=768, max_seq_len=val_seq,
        ngram_dim=NGRAM_DIM, world_size=1, rank=0, device=device,
    ).cuda()
    assert model._moe_f8_col.stride() == (model._moe_f8_col.size(1) * model._moe_f8_col.size(2), 1, model._moe_f8_col.size(1)), \
        f"[moe] the column-major expert cache lost its layout in .cuda(): stride {model._moe_f8_col.stride()}"
    model.cast_matrix_weights_bf16()
    ngram = LocalNgramTable(max_events=schedule.total_steps, device=device)
    # The forward reads the table at the row ids themselves (portable/tables.py): it IS the row cache.
    model.ngram_cache = ngram.table
    memory.mark("after_model_construction")
    model.quantize_attn_fp8()
    model.quantize_mlp_fp8(refresh_lm=True)
    model.quantize_moe_full()  # one process owns the whole expert bank
    # Pipeline depths by trial launch, before compile (the SM120 shared-memory fit), and the Gluon checks: the G3
    # kernels are Hopper wgmma code and fall back to the record's own Triton kernels here.
    prime_stage_cache()
    prime_grouped_stage_cache(MOE_EXPERTS, MOE_TOPK, g3_k=model.lm_head.in_features)
    # Every MoE kernel against torch on this card (a failing grouped GEMM moves to cuBLAS), before anything trains on them.
    assert model.moe_bank.size(1) == MOE_HIDDEN
    print0(f"RTX_MOE pr=422 experts={MOE_EXPERTS} hidden={model.moe_bank.size(1)} topk={MOE_TOPK}", console=True)
    if rtx.CHORUS:
        from track_1_short.portable import chorus
        print0(chorus.startup_line(model), console=True)
        if model.chorus_fused:  # the fused gated add against its fp32 reference on this card, before anything trains on it
            problem = chorus.check_fused_kernel(device)
            assert problem is None, f"[chorus] fused gated add: {problem}"
            print0("RTX_CHORUS fused kernel check ok", console=True)
    problem = check_moe_kernels(print0)
    assert problem is None, f"[moe] {problem}"
    print0(f"[kernels] dense G3 (Gluon) {mlp_g3._g3_ok[0]} ({mlp_g3.G3_FALLBACK_REASON}), grouped MoE G3 {moe_mlp.MOE_G3} "
           f"({moe_mlp.MOE_G3_FALLBACK_REASON}), CPLM LUT cross-entropy {cplm.CPLM_LUT}; "
           f"EXACT_LEVERS={','.join(sorted(EXACT_LEVERS)) or 'none'}", console=True)
    sampled = PortableSampledSoftmax(schedule, model.vocab_size, model.lm_head.in_features, mb_tokens, device)
    sampled_head.init(device, 0)
    cplm.cplm_init(ALL_CANDIDATE_COUNTS)  # nvrtc, untimed
    assert set(cplm.CPLM_CE_KERNELS) == set(cplm.CPLM_LUT_KERNELS) == {CE_KERNEL_VOCAB_SIZE, *ALL_CANDIDATE_COUNTS}
    # The 256-entry-table CE kernels must reproduce the plain ones byte for byte on this card too (as the record checks).
    assert check_ce_lut_matches_plain(ce_fwd_bwd_lut_kernel, ce_fwd_bwd_kernel, CE_KERNEL_VOCAB_SIZE), \
        "[kernels] the LUT cross-entropy kernel differs from the plain one at the full vocabulary"
    for p in ALL_CANDIDATE_COUNTS:
        assert check_ce_lut_matches_plain(SAMPLED_CE_LUT_KERNELS[p], SAMPLED_CE_KERNELS[p], p), \
            f"[kernels] the LUT cross-entropy kernel differs from the plain one at width {p}"
    # The same for the CPLM kernels the training loss runs (upstream checked them offline, on H100 only).
    problem = check_cplm_lut_matches_plain(sorted(cplm.CPLM_CE_KERNELS))
    assert problem is None, f"[kernels] CPLM LUT cross-entropy: {problem}"
    # The truncated attention backward rides on FlexAttention reading its narrowed window in the backward: check that the
    # compiled kernels do (a wrong one would silently train the exact gradient).
    problem = check_truncated_backward(device)
    assert problem is None, f"[attention] {problem}"
    sampled_dw_stages = [i for i, s in enumerate(TRAINING_STAGES)
                         if s.batch_size // rtx.VIRTUAL_WORLD >= sampled_head.MIN_ROWS]
    print0(f"rtx-pr414: sampled lm_head dW (1 row in {sampled_head.GROUP}) on stages {sampled_dw_stages} (record rows per "
           f"rank >= {sampled_head.MIN_ROWS}); truncated attention backward on stages "
           f"{[i for i, s in enumerate(TRAINING_STAGES) if s.bwd_window_short is not None]} (FlexAttention mask); "
           f"steps {schedule.total_steps}", console=True)

    uncompiled = model

    def publish_moe():
        """The experts after moe_bank's update: quantized from the bank (one process owns every matrix), then the
        record's fp8 row gather (a one-rank all-gather) whose futures the optimizer waits for."""
        uncompiled.quantize_moe_local()
        return uncompiled.gather_moe_f8()

    model = torch.compile(model, dynamic=False, fullgraph=True)
    training_manager = TrainingManager(model, schedule, bank_update=anvil_bank_update, moe_publish=publish_moe)
    optimizer = training_manager.optimizer
    value_embeds = LocalValueEmbeds(uncompiled.value_embeds, optimizer, device)
    # The experts' backward (and, with EXACT_LEVERS=bankinplace, the dense MLPs') writes the bank's gradient in place.
    inplace_grads = {uncompiled.moe_bank: uncompiled.moe_bank_grad}
    if MLP_GRAD_IN_PLACE:
        inplace_grads[uncompiled.mlp_bank] = uncompiled.mlp_bank_grad
    grads = GradAccumulator(optimizer.param_cfgs, inplace_grads)
    tail_averages = TailAverages(optimizer, 0, value_embed_updates=is_update_step, total_steps=schedule.total_steps)
    trainer = Trainer(model, uncompiled, training_manager, sampled, ngram, value_embeds, grads, device)
    memory.mark("after_optimizer_construction")
    memory.component("n-gram table + gradient + Adam state", ngram.nbytes)
    memory.component("fp32 gradient accumulators", grads.nbytes)
    memory.component("value_embeds gradient buffer", value_embeds.grad_accum.nbytes)
    memory.component("in-place bank gradient buffers", sum(t.nbytes for t in inplace_grads.values()))

    ########################################
    #            Warmup kernels            #
    ########################################
    print0("Compiling model and warming up kernels (several minutes on first execution)", console=True)
    initial_state = dict(model=to_cpu(uncompiled.state_dict()), optimizer=to_cpu(optimizer.state_dict()))
    # Each stage start and each sampled-softmax count change is a new compiled graph: visit both sides
    # of every transition, and the first Adam steps after the embed split (a new optimizer path).
    transition_steps = sorted(set(training_manager.get_transition_steps()) | set(sampled.count_change_steps()))
    split_step = schedule.split_step
    warmup_steps = sorted({0, 1} | {s + o for s in transition_steps for o in (-2, -1, 0, 1) if s + o >= 2}
                          | {split_step + o for o in (1, 2, 3) if split_step + o < schedule.total_steps})
    missing = sampled.stage_keys(range(schedule.total_steps)) - sampled.stage_keys(warmup_steps)
    assert not missing, f"warmup never compiles (P, stage) {sorted(missing)}"
    print0(f"Warmup steps {warmup_steps}, {rtx.WARMUP_MICROBATCHES} microbatches each", console=True)
    # During warmup the tables update on every Adam step (as the record's warmup does), so their update
    # kernels and value_embeds' compiled Adam (both beta pairs) are built before the clock.
    warmup_tables = LocalTables(ngram, value_embeds, training_manager.is_adam_step)
    warmup_loader = MicrobatchLoader(args.train_files, mb_tokens, staging)
    warmup_start = time.perf_counter()
    for position, step in enumerate(warmup_steps):
        training_manager.advance_schedule(step)
        stage, _ = schedule.lookup(step)
        batches = warmup_loader.next_step(rtx.WARMUP_MICROBATCHES, stage.train_max_seq_len)
        trainer.train_step(step, batches, warmup_tables)
        if position == 0:
            memory.mark("after_first_warmup_step")
    torch.cuda.synchronize()
    print0(f"Warmup done in {time.perf_counter() - warmup_start:.0f}s", console=True)
    memory.mark("after_warmup")
    del warmup_loader

    if PREFLIGHT:
        # One validation forward at full length: the eval graph's peak, which training never reaches.
        model.eval()
        uncompiled.complete_yarn_tables()
        batch = next(validation_batches(args.val_files, args.val_tokens, val_seq, staging))
        cfg = training_manager.get_forward_args()
        with torch.no_grad():
            masks = build_window_masks(batch.cum_seqlens, val_seq, cfg.ws_short, cfg.ws_long)
            loss = model(batch.inputs, batch.targets, batch.cum_seqlens, batch.ngram_ids, cfg, window_masks=masks).mean()
        print0(f"PREFLIGHT validation forward: {val_seq} tokens, loss {loss.item():.4f} (after warmup updates)", console=True)
        memory.mark("after_validation_forward")
        ok = memory.verdict()
        print0(f"PREFLIGHT {'PASS' if ok else 'FAIL'}", console=True)
        flush_log()
        dist.destroy_process_group()
        sys.exit(0 if ok else 1)

    print0("Resetting model", console=True)
    model.zero_grad(set_to_none=True)
    grads.reset()
    uncompiled.load_state_dict(initial_state["model"])
    training_manager.reset(initial_state["optimizer"])
    ngram.reset()
    value_embeds.reset()
    sampled.reset()
    del initial_state
    uncompiled.rearm_fp8_bootstrap()
    uncompiled.quantize_attn_fp8()
    uncompiled.quantize_mlp_fp8(refresh_lm=True)
    uncompiled.quantize_moe_full()
    model.train()

    ########################################
    #        Training and validation       #
    ########################################
    loader = MicrobatchLoader(args.train_files, mb_tokens, staging)
    tables = LocalTables(ngram, value_embeds, is_update_step)
    canon_mask_builder = BackgroundCanonicalMask(model.vocab_size, owner=True, print0=print0)
    # The mask's H2D goes out in chunks between the steps after the last intermediate validation (record #404).
    canon_upload_from = max((s for s in range(total_steps) if s % args.val_loss_every == 0),
                            default=0) if args.val_loss_every > 0 else 0
    gc.collect()
    gc.freeze()
    gc.disable()
    uncompiled.limit_yarn_rebuild(mb_tokens)

    profile_window = ProfileWindow(rtx.PROFILE_STEPS, rtx.PROFILE_OUT, rtx.MAX_STEPS, print0)
    training_time_ms = 0
    loss_window = torch.zeros((), dtype=torch.float32, device=device)
    tokens_window = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    canon_mask_builder.start()
    # Prefix-token table: one process builds every bucket (the record splits them across ranks).
    model.prefix_table.copy_(build_prefix_table_bucket(model.vocab_size, bucket=0, num_buckets=1))
    sampled.set_prefix_table(model.prefix_table.cpu().numpy())
    for step in range(total_steps + 1):
        last_step = step == total_steps
        training_manager.advance_schedule(step)
        if last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0):
            # The experts' bf16 replica (the optimizer publishes them as fp8 rows): before the ship's norms and the
            # validation, on the clock, as in the record.
            training_manager.optimizer.land_bf16_replicas()
            if last_step:
                training_manager.apply_final_ws_ext()
                canon_mask_builder.wait()
                canon_mask_builder.collect(model.canon_mask)
                if full_run:
                    tail_averages.ship()  # on the clock, as in the record
            uncompiled.complete_yarn_tables()
            # Reading the validation data is on the clock (as in the record); the forwards are not.
            val_batches = list(validation_batches(args.val_files, args.val_tokens, val_seq, staging))
            torch.cuda.synchronize()
            training_time_ms += 1000 * (time.perf_counter() - t0)
            if last_step:
                canon_mask_builder.release(model.canon_mask)
            model.eval()
            cfg = training_manager.get_forward_args()
            val_loss = torch.zeros((), dtype=torch.float32, device=device)
            uncompiled.cplm_diag.zero_()
            with torch.no_grad():
                for batch in val_batches:
                    masks = build_window_masks(batch.cum_seqlens, val_seq, cfg.ws_short, cfg.ws_long)
                    val_loss += model(batch.inputs, batch.targets, batch.cum_seqlens, batch.ngram_ids, cfg,
                                      window_masks=masks).mean()
            val_loss /= len(val_batches)
            if last_step and rtx.CHORUS_VAL_BOTH:  # the same weights with the read in bf16 (off the clock)
                diag_fp8 = uncompiled.cplm_diag.clone()
                uncompiled.chorus_exact.fill_(1)
                val_exact = torch.zeros((), dtype=torch.float32, device=device)
                with torch.no_grad():
                    for batch in val_batches:
                        masks = build_window_masks(batch.cum_seqlens, val_seq, cfg.ws_short, cfg.ws_long)
                        val_exact += model(batch.inputs, batch.targets, batch.cum_seqlens, batch.ngram_ids, cfg,
                                           window_masks=masks).mean()
                val_exact /= len(val_batches)
                uncompiled.chorus_exact.fill_(0)
                uncompiled.cplm_diag.copy_(diag_fp8)
                print0(f"RTX_CHORUS_VAL fp8={val_loss.item():.6f} bf16={val_exact.item():.6f} "
                       f"bf16_minus_fp8={val_exact.item() - val_loss.item():+.6f}", console=True)
            if last_step and full_run and rtx.CHORUS:
                from track_1_short.portable.chorus import check_learned
                check_learned(uncompiled, print0)
            del val_batches
            print0(f"step:{step}/{total_steps} val_loss:{val_loss.item():.6f} train_time:{training_time_ms:.0f}ms "
                   f"step_avg:{training_time_ms / max(step, 1):.2f}ms", console=True)
            # CPLM diagnostics, token-averaged (the record's line)
            diag = uncompiled.cplm_diag.clone()
            n_tokens = diag[0].clamp_min(1)
            print0(f"step:{step} cplm_diag nll:{diag[1]/n_tokens:.4f} lm_nll:{diag[2]/n_tokens:.4f} "
                   f"alpha:{diag[3]/n_tokens:.4f} a_sink:{diag[4]/n_tokens:.4f} copy_share:{diag[5]/n_tokens:.4f}",
                   console=True)
            flush_log()
            gc.collect()
            model.train()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        if last_step:
            break

        stage, _ = schedule.lookup(step)
        profile_window.before_step(step)
        batches = loader.next_step(stage.batch_size // mb_tokens, stage.train_max_seq_len)
        loss_window += trainer.train_step(step, batches, tables)
        profile_window.after_step(step, stage.batch_size // mb_tokens)
        tokens_window += stage.batch_size
        if full_run:
            tail_averages.tick(step)
        if step >= canon_upload_from:
            canon_mask_builder.poll_upload(model.canon_mask)

        if (step + 1) % PRINT_EVERY == 0 or step + 1 >= total_steps - 1:
            approx_ms = training_time_ms + 1000 * (time.perf_counter() - t0)
            print0(f"step:{step + 1}/{total_steps} train_loss_per_token:{loss_window.item() / tokens_window:.4f} "
                   f"train_time:{approx_ms:.0f}ms step_avg:{approx_ms / (step + 1):.2f}ms", console=True)
            loss_window.zero_()
            tokens_window = 0
            if rtx.CHORUS_PROBE and uncompiled.chorus_probe.grad is not None:
                from track_1_short.portable.chorus import probe_line
                print0(probe_line(step + 1, uncompiled.chorus_probe), console=True)

    gc.enable()
    print0(f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
           f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB", console=True)
    memory.verdict()
    print0(f"final_val_loss={val_loss.item():.6f} training_time_ms={training_time_ms:.0f} "
           f"peak_memory_allocated={gib(torch.cuda.max_memory_allocated())}", console=True)
    flush_log()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
