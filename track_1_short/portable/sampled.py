"""The sampled-softmax candidate sets (sampled_softmax.py, stratified_softmax.py) for one process playing 8 ranks.

The record builds one candidate set per rank per step from that rank's targets: CandidateBuilder (shared negatives from
a stride sweep at the rank's own offset) on the P = 6144 / 10240 / 14336 steps, StratifiedBuilder (two chunks of the
rank's rows, each its own 12,288-wide exact-first set; per-rank target counts and tail RNG) where the record had
P = 24576. Here every virtual rank r keeps the record's own two builders at rank r of 8, fed the record's rank slice
(portable/data.py), so every set is the one rank r would build. A rank slice runs as microbatches_per_rank
microbatches: on a shared-set step they all read the rank's one set; on a stratified step the slice has as many
microbatches as the record has chunks, so microbatch m IS chunk m (a one-chunk ChunkedSampledLoss).
With RTX_NESTED=1 each of the two microbatches subsamples the shared 14,336 set independently (nested.py), at
RTX_NESTED_WIDTH columns, through its own NestedSampledLoss (so a 12,288-wide subset is never taken for a late set).

Each microbatch's rows are gathered from the current fp8 lm_head cache right before its forward, after the step's fp8
refresh. Microbatches run forward and backward one after another on one stream, so a set's buffers are never
rewritten before its backward has read them: the record's race contract, kept by stream order.
"""
import numpy as np
import torch
import triton
from torch import Tensor

from track_1_short.portable import nested
from track_1_short.portable.config import NESTED, VIRTUAL_WORLD
from track_1_short.sampled_softmax import (
    CandidateBuilder,
    ChunkedSampledLoss,
    NestedSampledLoss,
    SampledLoss,
    _gather_dual_fp8_kernel,
    _stage_index,
    candidate_count_at,
)
from track_1_short.schedule import TrainingSchedule
from track_1_short.stratified_softmax import WIDTH as STRATIFIED_WIDTH, StratifiedBuilder, stratified_counts


class PortableSampledSoftmax:
    def __init__(self, schedule: TrainingSchedule, vocab_size: int, model_dim: int, max_rank_rows: int,
                 device: torch.device):
        self.schedule = schedule
        record_counts = [candidate_count_at(schedule, s) for s in range(schedule.total_steps + 1)]
        self.counts = stratified_counts(record_counts)
        self.stratified_steps = {s for s, (rc, c) in enumerate(zip(record_counts, self.counts)) if rc != c}
        if NESTED:
            steps = [s for s, p in enumerate(record_counts) if p == nested.PARENT]
            if steps != list(nested.STEPS) or schedule.total_steps != 1495:
                raise ValueError("RTX_NESTED requires the #464 schedule")
            for step in steps:
                stage, _ = schedule.lookup(step)
                if len(stage.mtp_weights_start) != 1 or schedule.prefix_weight(step) != 0:
                    raise ValueError("Nested sampling supports next-token loss only")
                self.counts[step] = nested.WIDTH
        nested_steps = set(nested.STEPS) if NESTED else set()
        p_values = sorted({c for s, c in enumerate(self.counts) if c and s not in nested_steps})
        assert p_values
        # The host still builds the full 14,336 parent even when the device sees only nested.WIDTH columns.
        max_p = max(max(p_values), nested.PARENT) if NESTED else max(p_values)
        self.builders = [CandidateBuilder(vocab_size, max_p, max_rank_rows) for _ in range(VIRTUAL_WORLD)]
        self.stratified = ([StratifiedBuilder(vocab_size, max_rank_rows, r) for r in range(VIRTUAL_WORLD)]
                           if self.stratified_steps else None)
        self.prefix_table: np.ndarray | None = None
        self.candidates = torch.zeros(max_p, dtype=torch.int64, device=device)
        target_pos = torch.zeros(max_rank_rows, dtype=torch.int64, device=device)
        prefix_pos = torch.full((max_rank_rows,), -1, dtype=torch.int64, device=device)
        vocab_pos = torch.full((vocab_size,), -1, dtype=torch.int32, device=device)
        self.arange = torch.arange(max_p, dtype=torch.int32, device=device)
        e4m3 = torch.float8_e4m3fn
        self.loss_inputs = {}
        for p in p_values:
            rows = torch.zeros(p, model_dim, dtype=e4m3, device=device)
            rows_t = torch.zeros(model_dim, p, dtype=e4m3, device=device)
            if p == STRATIFIED_WIDTH and self.stratified_steps:
                tail_meta = torch.tensor([[float(p), 1.0]], dtype=torch.float32, device=device)
                self.loss_inputs[p] = ChunkedSampledLoss(slabs=(rows, rows_t, vocab_pos), target_pos=target_pos,
                                                         prefix_pos=prefix_pos, tail_meta=tail_meta, chunks=1, width=p)
            else:
                self.loss_inputs[p] = SampledLoss(rows=rows, rows_t=rows_t, target_pos=target_pos,
                                                  prefix_pos=prefix_pos, vocab_pos=vocab_pos)
        self.nested_inputs = None
        if NESTED:
            w = nested.WIDTH
            self.nested_inputs = NestedSampledLoss(
                slabs=(torch.zeros(w, model_dim, dtype=e4m3, device=device),
                       torch.zeros(model_dim, w, dtype=e4m3, device=device), vocab_pos),
                target_pos=target_pos, prefix_pos=prefix_pos,
                tail_meta=torch.tensor([[float(w), 1.0]], dtype=torch.float32, device=device), chunks=1, width=w)
        self.built = None
        self.reset()

    def reset(self):
        for rank, builder in enumerate(self.builders):
            builder.reset(rank, VIRTUAL_WORLD)
        for builder in self.stratified or ():
            builder.reset()
        self.nested_chunks = 0
        self.nested_grown = 0
        self.built = None

    def set_prefix_table(self, prefix_table: np.ndarray):
        self.prefix_table = prefix_table

    def count_change_steps(self) -> list[int]:
        steps = {s for s in range(1, len(self.counts)) if self.counts[s] != self.counts[s - 1]}
        if NESTED:
            # The set's kind changes at both ends of the nested block even where its width does not (12,288 meets
            # the late stratified width at 1254): warm up both sides, so no graph compiles on the clock.
            steps |= {nested.STEPS.start, nested.STEPS.stop}
        return sorted(steps)

    def assert_warmup_covers(self, warmup_steps):
        key = lambda s: (self.counts[s], _stage_index(self.schedule, s))
        missing = {key(s) for s in range(self.schedule.total_steps)} - {key(s) for s in warmup_steps}
        assert not missing, f"warmup never compiles (P, stage) {sorted(missing)}"

    def build_rank(self, step: int, rank: int, targets: np.ndarray, num_microbatches: int):
        """Rank `rank`'s host build for `step` (the record's _stage on that rank); None on full-softmax steps."""
        P = self.counts[step]
        self.built = None
        if not P:
            return
        if NESTED and step in nested.STEPS:
            if num_microbatches != 2 or P != nested.WIDTH:
                raise ValueError("RTX_NESTED expects two 24,576-row microbatches per rank")
            parent, parent_pos, _ = self.builders[rank].build(nested.PARENT, targets, None)
            candidates, target_pos, meta = nested.build_nested(
                parent, parent_pos, self.stratified[rank].counts, step, rank)
            self.built = (step, rank, P, candidates, target_pos, None, meta)
            self.nested_grown += int(np.count_nonzero(meta[:, 0] > nested.EXACT_IDS))
        elif step in self.stratified_steps:
            candidates, target_pos, prefix_pos, tail_meta = self.stratified[rank].build(targets, self.prefix_table)
            assert tail_meta.shape[0] == num_microbatches, \
                f"{num_microbatches} microbatches per rank but {tail_meta.shape[0]} stratified chunks"
            # The builder's views are its scratch: copy what the microbatches read after the next build.
            self.built = (step, rank, P, candidates.copy(), target_pos.copy(),
                          None if prefix_pos is None else prefix_pos.copy(), tail_meta.copy())
        else:
            candidates, target_pos, prefix_pos = self.builders[rank].build(P, targets, self.prefix_table)
            self.built = (step, rank, P, candidates.copy(), target_pos.copy(),
                          None if prefix_pos is None else prefix_pos.copy(), None)
        if self.stratified is not None:
            self.stratified[rank].observe(targets)

    @torch.no_grad()
    def microbatch(self, step: int, m: int, num_microbatches: int, lm_head_f8_col: Tensor):
        """Microbatch m's loss inputs (uploaded, rows gathered from the current fp8 cache); None on full-softmax steps."""
        if not self.counts[step]:
            return None
        built_step, _, P, candidates, target_pos, prefix_pos, tail_meta = self.built
        assert built_step == step
        T = target_pos.shape[0]
        mb = T // num_microbatches
        lo, hi = m * mb, (m + 1) * mb
        nested_step = NESTED and step in nested.STEPS
        inputs = self.nested_inputs if nested_step else self.loss_inputs[P]
        inputs.target_pos[:mb].copy_(torch.from_numpy(target_pos[lo:hi]))
        if prefix_pos is not None:
            inputs.prefix_pos[:mb].copy_(torch.from_numpy(prefix_pos[lo:hi]))
        elif nested_step:
            # The shared buffer can still hold prefix indices from stage 1.
            inputs.prefix_pos[:mb].fill_(-1)
            self.nested_chunks += 1
        if tail_meta is not None:
            cand = candidates[m * P:(m + 1) * P]
            inputs.tail_meta.copy_(torch.from_numpy(tail_meta[m:m + 1]))
            rows, rows_t, vocab_pos = inputs.slabs
        else:
            cand = candidates[:P]
            rows, rows_t, vocab_pos = inputs.rows, inputs.rows_t, inputs.vocab_pos
        self.candidates[:P].copy_(torch.from_numpy(cand))
        self._gather_rows(lm_head_f8_col, self.candidates[:P], rows, rows_t, vocab_pos)
        return inputs

    def _gather_rows(self, lm_head_f8_col: Tensor, cand: Tensor, rows: Tensor, rows_t: Tensor, vocab_pos: Tensor):
        """sampled_softmax.SampledSoftmax._gather_rows: both layouts of the candidates' e4m3 rows, and C's inverse map."""
        P = cand.numel()
        src = lm_head_f8_col.T.view(torch.uint8)
        D = src.shape[1]
        _gather_dual_fp8_kernel[(triton.cdiv(P, 128), triton.cdiv(D, 128))](
            src, cand, rows.view(torch.uint8), rows_t.view(torch.uint8), P, D, src.stride(0),
            BLOCK_P=128, BLOCK_D=128, num_warps=8, num_stages=2,
        )
        vocab_pos.fill_(-1)
        vocab_pos.index_copy_(0, cand, self.arange[:P])
