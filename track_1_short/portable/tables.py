"""The two row-sparse tables of the record on one GPU: the hashed n-gram table and value_embeds.

The record shards both across 8 ranks and moves rows between them (ngram_table.py, perf/value_embed_pull.py,
perf/row_prefetch.py). With one process owning every row, all of that collapses:

n-gram table (LocalNgramTable)
  - The whole table sits on the GPU, at 1/RTX_NGRAM_DIVISOR of the record's rows (config.py). The model's
    `ngram_cache` buffer IS the table, so the forward reads it at the row ids themselves: no cycle cache,
    no pulls, no want lists. That is exact for the same reason the record's cache is: the table only
    changes at its update events, so every forward of a cycle reads the same rows either way.
  - Each microbatch's token gradient (the grad of the zero "sink" leaf, [T, 512]) is signed and scatter-added into a
    table-sized fp16 gradient right after its backward by the record's own kernel (signscatter.py: both rows of a
    token, each times its sign-pool row), so nothing per microbatch is held until the event. The rows the cycle read
    are marked.
  - The event runs the record's own merge + row-Adam kernel (perf/kernels/ngram_adam.py merge_adam_rows_) over the
    rows the cycle read, each row one "own" entry holding its summed gradient (no peers), with the record's step
    schedule (ngram_table.ngram_step_schedule: rate, decay, beta2, hit bias and damping). Those are exactly the rows
    the record's owners update at that event (their cycle's want rows), so every row's hit count and lazily replayed
    second moment advance as in the record. The kernel rounds each row's fp16 sum to bf16, as the record's owner
    rounds every addend.
  - grad_mul / sq_mul average over the record's 8 ranks (config.VIRTUAL_WORLD), as the record's do.

value_embeds (LocalValueEmbeds)
  - The backward already adds every microbatch's rows into one persistent fp16 buffer (grad_accum,
    perf/kernels/value_embed.py), so at the event that buffer IS the cycle's summed gradient. It is
    scaled by 1/8 (the record's AVG reduce-scatter) and Adam runs on the whole parameter -- one rank's
    shard is the whole table -- exactly as ValueEmbedPull.adam_update does on a shard.

LocalTables duck-types RowPrefetch.optimizer_event for TrainingManager.step_optimizers, and its event
duck-types optim/anvil.py SparseUpdate (launch_ngram / launch_value_embeds / update / finish).
"""
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from track_1_short.ngram_table import (
    GRAD_ACCUM_DTYPE,
    NGRAM_ADAM_BETA2,
    NGRAM_DIM,
    NGRAM_VOCAB_SIZE,
    ngram_step_schedule,
)
from track_1_short.optim.anvil import AnvilAndAdam
from track_1_short.perf.kernels.ngram_adam import merge_adam_rows_
from track_1_short.perf.kernels.value_embed import GRAD_DTYPE
from track_1_short.portable.config import VIRTUAL_WORLD

assert 0 < NGRAM_ADAM_BETA2 < 1


class LocalNgramTable:
    """The whole n-gram table, its fp16 gradient and its beta1 = 0 row-RMS Adam state, on one GPU."""

    # perf/kernels/signscatter.py launch shape, the record's (ngram_table.NgramTable.accumulate_grad)
    SCATTER_CFG = (1, 256, NGRAM_DIM // 256, 1, 2)

    def __init__(self, scheduled_iters: int, total_steps: int, device: torch.device):
        rows = NGRAM_VOCAB_SIZE
        self.device = device
        self.scheduled_iters, self.total_steps = scheduled_iters, total_steps
        self.table = torch.zeros(rows, NGRAM_DIM, dtype=torch.bfloat16, device=device)
        self.grad = torch.zeros(rows, NGRAM_DIM, dtype=GRAD_ACCUM_DTYPE, device=device)
        self.exp_avg_sq = torch.zeros(rows, dtype=torch.float32, device=device)
        # Low 16 bits: the row's last event; high 15 bits: its update count (perf/kernels/ngram_adam.py).
        self.last_event = torch.zeros(rows, dtype=torch.int32, device=device)
        self.beta2_history = torch.zeros(total_steps + 1, dtype=torch.float32, device=device)
        # The rows the live cycle's forwards read: the record's want rows, the ones its event updates.
        self.read = torch.zeros(rows, dtype=torch.bool, device=device)
        self.no_rows = torch.empty(0, dtype=torch.int32, device=device)
        self.no_grads = torch.empty(0, NGRAM_DIM, dtype=GRAD_ACCUM_DTYPE, device=device)
        self.sinks: dict[int, Tensor] = {}
        self.reset()

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in (self.table, self.grad, self.exp_avg_sq, self.last_event, self.read))

    def reset(self):
        """Back to the initial state, in place (the post-warmup reset). The record also starts at zero."""
        self.table.zero_()
        self.grad.zero_()
        self.exp_avg_sq.zero_()
        self.last_event.zero_()
        self.read.zero_()
        self.adam_events = 0
        self.pending_grads = 0

    def grad_sink(self, num_tokens: int) -> Tensor:
        """The zeros leaf the forward adds to the looked-up rows; its .grad is the rows' gradient."""
        if num_tokens not in self.sinks:
            self.sinks[num_tokens] = torch.zeros(num_tokens, NGRAM_DIM, dtype=torch.bfloat16,
                                                 device=self.device, requires_grad=True)
        sink = self.sinks[num_tokens]
        sink.grad = None
        return sink

    @torch.no_grad()
    def accumulate_grad(self, row_ids: Tensor, sink_grad: Tensor, sign_pool: Tensor, normed_inputs: Tensor):
        """Add one microbatch's gradient ([T, D] per token; its rows `row_ids` [2T], bigram then trigram) into the
        table-sized gradient, each row's share times its sign-pool row (the record's signscatter kernel), and mark
        the rows read. normed_inputs: model.ng_norm_map[inputs], the forward's sign-row key."""
        from track_1_short.signscatter import signed
        assert row_ids.dtype == torch.int32 and row_ids.shape[0] == 2 * sink_grad.shape[0]
        signed(sink_grad, row_ids, sign_pool, normed_inputs, self.grad, self.SCATTER_CFG)
        self.read[row_ids] = True
        self.pending_grads += 1

    def skip_grad(self):
        """A microbatch that fed the table nothing (portable/superpose.py, extras off): counts as its gradient."""
        self.pending_grads += 1

    @torch.no_grad()
    def adam_update(self, step: int, lr: float, weight_decay: float, eps: float):
        """One Adam event over the rows the cycle read (see the module docstring); `lr`, `weight_decay` are Adam's
        scheduled base values, as NgramTable.update takes them."""
        assert self.pending_grads, "Adam event with no gradient since the last one"
        lr_mul, wd_mul, beta2, hit_bias, hit_damp = ngram_step_schedule(step, self.scheduled_iters, self.total_steps)
        lr *= lr_mul
        self.adam_events += 1
        event = self.adam_events
        global_bc = (1.0 - beta2 ** event) ** 0.5
        self.beta2_history[event].fill_(beta2)
        rows = self.read.nonzero().view(-1).to(torch.int32)
        if rows.numel() == 0:
            # A cycle that read no rows (token superposition with the n-gram input off): the event advances the
            # event count and beta2 history only, as it does for every row a cycle does not read.
            self.pending_grads = 0
            return
        own_grad = self.grad.index_select(0, rows)
        merge_adam_rows_(self.table, self.exp_avg_sq, self.last_event, self.beta2_history, own_grad, rows,
                         self.no_grads, self.no_rows, event, beta2=beta2, eps=eps,
                         step_size=lr * global_bc, global_bc=global_bc, hit_bias=hit_bias, hit_damp=hit_damp,
                         decay=lr * lr * weight_decay * wd_mul,
                         grad_mul=1 / VIRTUAL_WORLD, sq_mul=(1 - beta2) / VIRTUAL_WORLD ** 2)
        self.grad.index_fill_(0, rows.long(), 0)  # index_fill_ takes int64 only (the kernel takes int32 rows)
        self.read.zero_()
        self.pending_grads = 0


class LocalValueEmbeds:
    """value_embeds' gradient buffer and its update event, with one process owning every row."""

    def __init__(self, param: nn.Parameter, optimizer: AnvilAndAdam, device: torch.device):
        self.param = param
        self.optimizer = optimizer
        # 309 MB fp16: the live cycle's gradient, written by the backward (perf/kernels/value_embed.py).
        self.grad_accum = torch.zeros(param.shape, dtype=GRAD_DTYPE, device=device)
        self.frozen = False  # idea A (portable/freeze.py, RTX_FREEZE_EMBED=freeze): skip the update events

    def reset(self):
        self.grad_accum.zero_()
        self.frozen = False

    @torch.no_grad()
    def adam_update(self):
        assert self.param.grad is None, "value_embeds got a dense gradient"
        if self.frozen:
            self.grad_accum.zero_()
            return
        grad = self.grad_accum.mul_(1.0 / VIRTUAL_WORLD)  # exact in fp16: a power of two
        self.optimizer.adam_update_shard(self.param, grad)
        grad.zero_()


@dataclass(slots=True)
class LocalTableEvent:
    """Both tables' updates at their place in AnvilAndAdam.step (optim/anvil.py SparseUpdate)."""
    ngram: LocalNgramTable
    value_embeds: LocalValueEmbeds
    step: int
    lr: float
    weight_decay: float
    eps: float

    def launch_ngram(self):
        pass  # nothing to exchange

    def launch_value_embeds(self):
        pass

    def update(self):
        self.value_embeds.adam_update()
        self.ngram.adam_update(self.step, self.lr, self.weight_decay, self.eps)

    def finish(self):
        pass


class LocalTables:
    """Stands in for RowPrefetch in TrainingManager.step_optimizers: the tables update on `is_update`."""

    def __init__(self, ngram: LocalNgramTable, value_embeds: LocalValueEmbeds, is_update):
        self.ngram = ngram
        self.value_embeds = value_embeds
        self.is_update = is_update

    def optimizer_event(self, step: int, lr: float, weight_decay: float, eps: float) -> LocalTableEvent | None:
        if not self.is_update(step):
            return None
        return LocalTableEvent(self.ngram, self.value_embeds, step, lr, weight_decay, eps)
