"""NanoGPT speedrun track 1, record PR #461, on ONE GPU: the RTX 5090 port (branch rtx-461).

The #414/#422 port (pr422-moe-baseline) carried to #461's trainer: same portable/ layer, extended for what #461 adds.
Launch through run_rtx.sh, which sets #461's own run.sh environment:

    bash run_rtx.sh                                  one trial at TRAIN_SEED (default 500), as #461's run.sh
    SCREEN_SETTINGS='[{"name": "s1400", "seed": 1400, "gains": [0.25, 1]}, ...]' bash run_rtx.sh
                                                     several seeds after ONE warmup (#461's trial loop)
    RTX_PREFLIGHT=1 bash run_rtx.sh                  memory preflight: warmup + one validation forward, then exit

The model, optimizer, schedules and kernels are the record's (track_1_short/). What one GPU changes lives in
track_1_short/portable/ (see its __init__): each step runs the record's 8 rank slices one after another, each as
microbatches; attention is FlexAttention instead of the Hopper-only FA3 / flat_vjp kernels; the n-gram table is whole on
the GPU at reduced size; nothing is captured as a CUDA graph. Every trial prints the record's SCREEN_RESULT line.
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
import json
import time
from pathlib import Path

import torch

torch.empty(1, device=f"cuda:{os.environ['LOCAL_RANK']}", requires_grad=True).backward()  # prevents a bug on some systems
import torch._dynamo as dynamo
import torch.distributed as dist
from torch import nn

from track_1_short import screening
from track_1_short.canonical_mask import BackgroundCanonicalMask
from track_1_short.config import (
    LR_COOLDOWN_FRAC,
    PAIRED_REACH_STAGES,
    SPLIT_EMBED_STAGE,
    TRAINING_STAGES,
    WS_POST_YARN_EXT,
    Hyperparameters,
)
from track_1_short.data import cu_seqlens_rows
from track_1_short.distributed import setup_distributed
from track_1_short.exact_levers import LEVERS as EXACT_LEVERS, MLP_GRAD_IN_PLACE
from track_1_short.model.gpt import ATTN_BANK_ORDER, ATTN_LAYERS, GPT, PAIRED_HEAD_LAYERS, layer_windows
from track_1_short.model.moe import MOE_EXPERTS, MOE_HIDDEN, MOE_TOPK
from track_1_short.model.prefix_prediction import build_prefix_table_bucket
from track_1_short.ngram_table import (NGRAM_ADAM_PERIOD4_START, NGRAM_ADAM_PERIOD8_START, NGRAM_DIM, NGRAM_VOCAB_SIZE,
                                      is_update_step)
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
from track_1_short.portable.attention import build_layer_masks, check_truncated_backward
from track_1_short.portable.data import (
    RankSliceLoader,
    microbatch_count,
    microbatch_cu_seqlens_rows,
    validation_batches,
)
from track_1_short.portable.grads import GradAccumulator
from track_1_short.portable.kernel_checks import check_moe_kernels
from track_1_short.portable.memory import MemoryReport, gib
from track_1_short.portable.qkv_diag import QkvDiag
from track_1_short.portable.sampled import PortableSampledSoftmax
from track_1_short.portable.tables import LocalNgramTable, LocalTables, LocalValueEmbeds
from track_1_short.sampled_softmax import ALL_CANDIDATE_COUNTS
from track_1_short.schedule import TrainingSchedule
from track_1_short.tail_average import TailAverages
from track_1_short.training import TrainingManager, geo_schedule

dynamo.config.recompile_limit = 64
PRINT_EVERY = 25
PREFLIGHT = os.environ.get("RTX_PREFLIGHT") == "1"
MODEL_KW = dict(vocab_size=50257, num_layers=11, num_heads=4, head_dim=128, model_dim=512)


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

    def __init__(self, model, uncompiled, training_manager, sampled, ngram, value_embeds, grads, staging, device):
        self.model = model
        self.uncompiled = uncompiled
        self.training_manager = training_manager
        self.sampled = sampled
        self.ngram = ngram
        self.value_embeds = value_embeds
        self.grads = grads
        self.staging = staging
        self.device = device

    def train_step(self, step: int, slices, tables: LocalTables) -> torch.Tensor:
        """One optimizer step over the given rank slices (all 8 on the clock); returns the summed training loss
        (device). `tables` decides whether this step is an update event of the n-gram table and value_embeds."""
        tm, model, um = self.training_manager, self.model, self.uncompiled
        do_adam = tm.is_adam_step(step)
        windows, windows_bwd = layer_windows(tm.get_forward_args(), True, um.num_layers)
        stage, _ = tm.schedule.lookup(step)
        n = microbatch_count(stage.batch_size)
        loss_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        for rank_slice in slices:
            # The record's candidate set(s) of this rank on this step, from its own slice (portable/sampled.py).
            self.sampled.build_rank(step, rank_slice.rank, rank_slice.targets.numpy(), n)
            for m, batch in enumerate(rank_slice.microbatches(n, self.staging)):
                tokens = batch.inputs.numel()
                masks, live = build_layer_masks(batch.cum_seqlens, tokens, windows, windows_bwd, ATTN_LAYERS,
                                                PAIRED_HEAD_LAYERS)
                # After the last fp8 refresh (end of the previous step), so the gathered rows are current.
                sampled_loss = self.sampled.microbatch(step, m, n, um.lm_head_f8_col)
                sink = self.ngram.grad_sink(tokens)
                loss = model(batch.inputs, batch.targets, batch.cum_seqlens, batch.ngram_ids,
                             tm.get_forward_args(sampled_loss), ngram_sink=sink,
                             value_embed_grad=self.value_embeds.grad_accum, window_masks=masks).sum()
                for window in live:
                    window.enter_backward()  # the record's narrower attention backward windows
                loss.backward()
                self.ngram.accumulate_grad(batch.ngram_ids, sink.grad, um.ngram_sign_pool, um.ng_norm_map[batch.inputs])
                sink.grad = None
                self.grads.collect()
                loss_sum += loss.detach()
        self.grads.release(do_adam)
        deferred = tm.step_optimizers(step, tables, frozenset())
        assert not deferred
        # The record refreshes the fp8 weight caches right before the next forward (deferred_gathers.py); with nothing
        # in flight here, right after the update is the same point, in its order: attention, the experts' column-major
        # cache (their rows were quantized by the optimizer's publication), the MLP. lm_head only changes on Adam steps.
        um.quantize_attn_fp8()
        um.build_moe_cols()
        um.quantize_mlp_fp8(refresh_lm=do_adam)
        return loss_sum


def main():
    args = Hyperparameters()
    env = setup_distributed()
    if args.train_seed is not None:
        torch.manual_seed(args.train_seed)
    device = env.device
    val_seq = rtx.VAL_SEQ_LEN
    assert args.val_tokens % val_seq == 0
    rank_tokens = [s.batch_size // rtx.VIRTUAL_WORLD for s in TRAINING_STAGES]
    mb_tokens = [t // microbatch_count(s.batch_size) for t, s in zip(rank_tokens, TRAINING_STAGES)]
    staging = PinnedBatchStaging(max(max(mb_tokens), val_seq),
                                 max(max(map(microbatch_cu_seqlens_rows, mb_tokens)), cu_seqlens_rows(val_seq)), device)
    schedule = TrainingSchedule(
        TRAINING_STAGES, args.num_scheduled_iterations, args.num_extension_iterations, device=device,
        cooldown_frac=LR_COOLDOWN_FRAC, split_embed_stage=SPLIT_EMBED_STAGE, ws_post_yarn_ext=WS_POST_YARN_EXT,
    )
    total_steps = schedule.total_steps if rtx.MAX_STEPS is None else min(rtx.MAX_STEPS, schedule.total_steps)
    full_run = total_steps == schedule.total_steps

    print0, flush_log = start_run_log(True, args.run_id)
    log_environment(print0, code)
    memory = MemoryReport(print0, device)
    print0(f"rtx-461: one GPU ({torch.cuda.get_device_name(device)}), the record's 8 rank slices per step as "
           f"microbatches {mb_tokens} tokens ({[microbatch_count(s.batch_size) for s in TRAINING_STAGES]} per rank) by "
           f"stage, n-gram table {NGRAM_VOCAB_SIZE:,} rows (1/{rtx.NGRAM_DIVISOR} of the record's), validation "
           f"{val_seq}-token forwards, MLP tile 128x{mlp_block_n()}, eval CE slab {rtx.EVAL_CE_SLAB_ROWS} rows, steps "
           f"{total_steps}/{schedule.total_steps}{' (PREFLIGHT)' if PREFLIGHT else ''}", console=True)
    print0(f"[config] paired-head reach by stage (tokens): {PAIRED_REACH_STAGES}; stage boundaries {schedule.boundaries}",
           console=True)
    events = [s for s in range(schedule.total_steps) if is_update_step(s)]
    print0(f"MULTIRATE run (PR #464 cadence): sparse table updates every 2 steps, every 4 from step "
           f"{NGRAM_ADAM_PERIOD4_START}, every 8 from step {NGRAM_ADAM_PERIOD8_START}; {len(events)} events, "
           f"last at step {events[-1]}", console=True)
    flush_log()

    ########################################
    #          Model and optimizer         #
    ########################################
    model: nn.Module = GPT(**MODEL_KW, max_seq_len=val_seq, ngram_dim=NGRAM_DIM, world_size=1, rank=0,
                           device=device).cuda()
    assert model._moe_f8_col.stride() == (model._moe_f8_col.size(1) * model._moe_f8_col.size(2), 1, model._moe_f8_col.size(1)), \
        f"[moe] the column-major expert cache lost its layout in .cuda(): stride {model._moe_f8_col.stride()}"
    model.cast_matrix_weights_bf16()
    ngram = LocalNgramTable(schedule.scheduled_iterations, schedule.total_steps, device)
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
    assert model.moe_bank.size(1) == MOE_HIDDEN
    print0(f"RTX_MOE pr=461 experts={MOE_EXPERTS} hidden={model.moe_bank.size(1)} topk={MOE_TOPK}", console=True)
    # Every MoE kernel against torch on this card (a failing grouped GEMM moves to cuBLAS), before anything trains on them.
    problem = check_moe_kernels(print0, dim=model.lm_head.in_features)
    assert problem is None, f"[moe] {problem}"
    # The record asserts both G3 paths active; on SM120 they fall back to the record's Triton kernels (a port deviation).
    print0(f"[kernels] dense G3 (Gluon) {mlp_g3._g3_ok[0]} ({mlp_g3.G3_FALLBACK_REASON}), grouped MoE G3 {moe_mlp.MOE_G3}, "
           f"MoE fallbacks lrs={sorted(moe_mlp.LRS_TORCH_FALLBACK)} mm={sorted(map(str, moe_mlp.MM_TORCH_FALLBACK))} routed={sorted(moe_mlp.ROUTED_TORCH_FALLBACK)}, "
           f"CPLM LUT cross-entropy {cplm.CPLM_LUT}; "
           f"EXACT_LEVERS={','.join(sorted(EXACT_LEVERS)) or 'none'}", console=True)
    assert cplm.CPLM_LUT, "[kernels] the CPLM LUT cross-entropy kernel is not active"
    sampled = PortableSampledSoftmax(schedule, model.vocab_size, model.lm_head.in_features, max(rank_tokens), device)
    print0(f"sampled softmax: P by step change {[(s, sampled.counts[s]) for s in [0, *sampled.count_change_steps()]]}; "
           f"stratified steps {min(sampled.stratified_steps, default=None)}-{max(sampled.stratified_steps, default=None)}",
           console=True)
    sampled_head.init(device, 0)
    cplm.cplm_init(ALL_CANDIDATE_COUNTS)  # nvrtc, untimed
    assert set(cplm.CPLM_CE_KERNELS) == set(cplm.CPLM_LUT_KERNELS) == {CE_KERNEL_VOCAB_SIZE, *ALL_CANDIDATE_COUNTS}
    assert cplm.check_stratified_cplm_lut_matches_torch(), "[kernels] stratified CPLM LUT CE kernel failed startup verification"
    # The record's start-up checks: the 256-entry-table CE kernels reproduce the plain ones byte for byte on this card.
    assert check_ce_lut_matches_plain(ce_fwd_bwd_lut_kernel, ce_fwd_bwd_kernel, CE_KERNEL_VOCAB_SIZE), \
        "[kernels] the LUT cross-entropy kernel differs from the plain one at the full vocabulary"
    for p in ALL_CANDIDATE_COUNTS:
        assert check_ce_lut_matches_plain(SAMPLED_CE_LUT_KERNELS[p], SAMPLED_CE_KERNELS[p], p), \
            f"[kernels] the LUT cross-entropy kernel differs from the plain one at width {p}"
    # The narrower attention backward rides on FlexAttention reading its narrowed window in the backward: check that the
    # compiled kernels do (a wrong one would silently train the exact gradient).
    problem = check_truncated_backward(device)
    assert problem is None, f"[attention] {problem}"
    print0(f"rtx-461: sampled lm_head dW (1 row in {sampled_head.GROUP}) at >= {sampled_head.MIN_ROWS} rows per CE call; "
           f"narrower attention backward windows as FlexAttention masks; steps {schedule.total_steps}", console=True)

    uncompiled = model
    # RTX_QKV_DIAG: capture buffers in every attention layer's eval branch, before compile (portable/qkv_diag.py).
    qkv = None
    if rtx.QKV_DIAG:
        assert args.val_loss_every == 0, "RTX_QKV_DIAG reads the final validation's sums: no intermediate validations"
        qkv = QkvDiag.for_model(uncompiled, ATTN_BANK_ORDER, rtx.QKV_DIAG_STEPS, rtx.QKV_DIAG_BATCHES,
                                rtx.QKV_DIAG_SURGERY, print0)

    def publish_moe():
        """The experts after moe_bank's update: quantized from the bank (one process owns every matrix), then the
        record's fp8 row gather (a one-rank all-gather) whose futures the optimizer waits for."""
        uncompiled.quantize_moe_local()
        return uncompiled.gather_moe_f8()

    model = torch.compile(model, dynamic=False, fullgraph=True)
    training_manager = TrainingManager(model, schedule, bank_update=anvil_bank_update, moe_publish=publish_moe)
    switch = round(0.61 * schedule.total_steps)
    (g0, lr0), (g64, _), (g_late, lr_late) = (geo_schedule(s, schedule.total_steps) for s in (0, 64, switch))
    print0(f"GEO run (#466) gains [reader r, reader a, writer r, writer a] step 0 {list(g0)} step 64 {list(g64)} "
           f"step {switch} {list(g_late)}; anvil lr x{lr0} -> x{lr_late} at step {switch}; steps {schedule.total_steps}",
           console=True)
    optimizer = training_manager.optimizer
    value_embeds = LocalValueEmbeds(uncompiled.value_embeds, optimizer, device)
    # The experts' backward (and, with EXACT_LEVERS=bankinplace, the dense MLPs') writes the bank's gradient in place.
    inplace_grads = {uncompiled.moe_bank: uncompiled.moe_bank_grad}
    if MLP_GRAD_IN_PLACE:
        inplace_grads[uncompiled.mlp_bank] = uncompiled.mlp_bank_grad
    grads = GradAccumulator(optimizer.param_cfgs, inplace_grads)
    trainer = Trainer(model, uncompiled, training_manager, sampled, ngram, value_embeds, grads, staging, device)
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
    # Each stage start, window change and sampled-softmax count change is a new compiled graph: visit both sides of
    # every transition, and the first Adam steps after the embed split (a new optimizer path), as the record does.
    transition_steps = sorted(set(training_manager.get_transition_steps()) | set(sampled.count_change_steps()))
    split_step = schedule.split_step
    warmup_steps = sorted({0, 1} | {s + o for s in transition_steps for o in (-2, -1, 0, 1) if s + o >= 2}
                          | {split_step + o for o in (1, 2, 3) if split_step + o < schedule.total_steps})
    sampled.assert_warmup_covers(warmup_steps)
    print0(f"Warmup steps {warmup_steps}, {rtx.WARMUP_RANKS} rank slice(s) each", console=True)
    # During warmup the tables update on every Adam step (as the record's warmup does), so their update
    # kernels and value_embeds' compiled Adam (both beta pairs) are built before the clock.
    warmup_tables = LocalTables(ngram, value_embeds, training_manager.is_adam_step)
    warmup_loader = RankSliceLoader(args.train_files)
    warmup_start = time.perf_counter()
    for position, step in enumerate(warmup_steps):
        training_manager.advance_schedule(step)
        training_manager.optimizer.monitor.step = step
        stage, _ = schedule.lookup(step)
        slices = warmup_loader.next_step(stage.batch_size, stage.train_max_seq_len)[:rtx.WARMUP_RANKS]
        trainer.train_step(step, slices, warmup_tables)
        if position == 0:
            memory.mark("after_first_warmup_step")
    torch.cuda.synchronize()
    print0(f"Warmup done in {time.perf_counter() - warmup_start:.0f}s", console=True)
    memory.mark("after_warmup")
    del warmup_loader

    if PREFLIGHT:
        # One validation forward at full length: the eval graph's peak, which training never reaches.
        model.eval()
        training_manager.apply_final_ws_ext()
        uncompiled.complete_yarn_tables()
        batch = next(validation_batches(args.val_files, args.val_tokens, val_seq, staging))
        cfg = training_manager.get_forward_args()
        with torch.no_grad():
            masks, _ = build_layer_masks(batch.cum_seqlens, val_seq, *layer_windows(cfg, False, uncompiled.num_layers),
                                         ATTN_LAYERS, PAIRED_HEAD_LAYERS)
            loss = model(batch.inputs, batch.targets, batch.cum_seqlens, batch.ngram_ids, cfg, window_masks=masks).mean()
        print0(f"PREFLIGHT validation forward: {val_seq} tokens, loss {loss.item():.4f} (after warmup updates)", console=True)
        memory.mark("after_validation_forward")
        ok = memory.verdict()
        print0(f"PREFLIGHT {'PASS' if ok else 'FAIL'}", console=True)
        flush_log()
        dist.destroy_process_group()
        sys.exit(0 if ok else 1)

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state()
    settings = json.loads(os.environ["SCREEN_SETTINGS"])
    study = Path(os.environ["TRACK1_OUTPUT_DIR"]).resolve()
    for rates in settings:
        if not screening.should_run_trial(study, device):
            break
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)
        print0("SCREEN_BEGIN " + json.dumps(rates), console=True)
        tail_averages = TailAverages(optimizer, 0, value_embed_updates=is_update_step, total_steps=schedule.total_steps)
        uncompiled.canon_mask.zero_()
        model.zero_grad(set_to_none=True)
        grads.reset()
        uncompiled.load_state_dict(initial_state["model"])
        run_seed = int(rates["seed"]) if "seed" in rates else args.train_seed
        if "seed" in rates and run_seed != args.train_seed:
            # The record's per-trial re-initialization (train_gpt.py): a fresh GPT at this seed, its parameters and
            # sign pool copied in place.
            torch.manual_seed(run_seed)
            tmp = GPT(**MODEL_KW, max_seq_len=128, ngram_dim=NGRAM_DIM, world_size=1, rank=0, device=device)
            tmp.cast_matrix_weights_bf16()
            with torch.no_grad():
                fresh = dict(tmp.named_parameters())
                for name, param in uncompiled.named_parameters():
                    if name in fresh:
                        param.copy_(fresh[name].to(param.dtype))
                uncompiled.ngram_sign_pool.copy_(tmp.ngram_sign_pool)
            del tmp, fresh
        training_manager.reset(initial_state["optimizer"])
        screening.apply_rates(training_manager, rates, study)
        ngram.reset()
        value_embeds.reset()
        sampled.reset()
        uncompiled.rearm_fp8_bootstrap()
        uncompiled.quantize_attn_fp8()
        uncompiled.quantize_mlp_fp8(refresh_lm=True)
        uncompiled.quantize_moe_full()
        model.train()

        ########################################
        #        Training and validation       #
        ########################################
        loader = RankSliceLoader(args.train_files)
        tables = LocalTables(ngram, value_embeds, is_update_step)
        canon_mask_builder = BackgroundCanonicalMask(model.vocab_size, owner=True, print0=print0)
        # The mask's H2D goes out in chunks between the steps after the last intermediate validation (record #404).
        canon_upload_from = max((s for s in range(total_steps) if s % args.val_loss_every == 0),
                                default=0) if args.val_loss_every > 0 else 0
        gc.collect()
        gc.freeze()
        gc.disable()
        uncompiled.limit_yarn_rebuild(max(rank_tokens))
        if qkv is not None:
            # The first validation chunks, kept on the GPU for every point (the same tokens each time); before the clock.
            chunks = validation_batches(args.val_files, args.val_tokens, val_seq, staging)
            qkv.begin(study, rates["name"], [next(chunks) for _ in range(rtx.QKV_DIAG_BATCHES)], schedule.boundaries,
                      total_steps)
            del chunks

        def qkv_eval():
            """Per-chunk mean validation loss of the diagnostic chunks: the eval graph at the current windows."""
            cfg = training_manager.get_forward_args()
            windows = layer_windows(cfg, False, uncompiled.num_layers)
            losses = []
            with torch.no_grad():
                for batch in qkv.batches:
                    masks, _ = build_layer_masks(batch.cum_seqlens, val_seq, *windows, ATTN_LAYERS, PAIRED_HEAD_LAYERS)
                    losses.append(model(batch.inputs, batch.targets, batch.cum_seqlens, batch.ngram_ids, cfg,
                                        window_masks=masks).mean())
            return torch.stack(losses)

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
                val_windows = layer_windows(cfg, False, uncompiled.num_layers)
                val_loss = torch.zeros((), dtype=torch.float32, device=device)
                uncompiled.cplm_diag.zero_()
                with torch.no_grad():
                    for batch in val_batches:
                        masks, _ = build_layer_masks(batch.cum_seqlens, val_seq, *val_windows, ATTN_LAYERS,
                                                     PAIRED_HEAD_LAYERS)
                        val_loss += model(batch.inputs, batch.targets, batch.cum_seqlens, batch.ngram_ids, cfg,
                                          window_masks=masks).mean()
                val_loss /= len(val_batches)
                del val_batches
                print0(f"step:{step}/{total_steps} val_loss:{val_loss.item():.7f} train_time:{training_time_ms:.0f}ms "
                       f"step_avg:{training_time_ms / max(step, 1):.2f}ms", console=True)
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
            if qkv is not None and not last_step and step in qkv.points:
                # Off the clock: the bf16 expert replica and the full rotary tables, as a validation would have them,
                # then the eval graph on the diagnostic chunks at the current windows.
                torch.cuda.synchronize()
                training_time_ms += 1000 * (time.perf_counter() - t0)
                training_manager.optimizer.land_bf16_replicas()
                uncompiled.complete_yarn_tables()
                model.eval()
                qkv.measure(step, qkv_eval)
                uncompiled.cplm_diag.zero_()
                model.train()
                flush_log()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            if last_step:
                break

            training_manager.optimizer.monitor.step = step
            stage, _ = schedule.lookup(step)
            slices = loader.next_step(stage.batch_size, stage.train_max_seq_len)
            loss_window += trainer.train_step(step, slices, tables)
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

        gc.enable()
        gc.unfreeze()
        print0(f"final_val_loss={val_loss.item():.6f} training_time_ms={training_time_ms:.0f} "
               f"peak_memory_allocated={gib(torch.cuda.max_memory_allocated())}", console=True)
        screening.record(study, os.environ["SCREEN_SERIES"], rates, run_seed, schedule, float(val_loss),
                         training_time_ms)
        # The record's spectral-filter audit file, after the result is safe (the audit is diagnostics only).
        try:
            training_manager.optimizer.monitor.save()
        except Exception as error:  # noqa: BLE001
            print0(f"WARNING: spectral audit not saved: {error!r}", console=True)
        flush_log()
        if qkv is not None:
            # After the recorded result: the final model's point and the merge test (eval graph, final windows).
            model.eval()
            qkv.finish(step, qkv_eval, args.val_tokens)
            model.train()
            flush_log()
        del tail_averages, loader, canon_mask_builder
        gc.collect()

    print0(f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
           f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB", console=True)
    memory.verdict()
    flush_log()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
