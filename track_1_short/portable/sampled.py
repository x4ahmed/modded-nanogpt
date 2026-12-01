"""The sampled-softmax candidate sets (sampled_softmax.py) for sequential microbatches.

The record builds one candidate set per rank per step, from that rank's microbatch, on a prep thread
and a side copy stream, and relies on exactly one microbatch per step (its loss keeps no copy of the
gathered rows). Here each microbatch plays one of those ranks: its set is built from its own targets
by the record's CandidateBuilder and uploaded synchronously right before its forward. Microbatches run
forward and backward one after another, so a set's buffers are never rewritten before its backward has
read them -- the record's race contract, kept by construction.

The negatives come from one stride sweep that advances with every build (the record staggers one
sweep per rank instead): consecutive microbatches get disjoint negative windows, and across a run every
class is visited uniformly, which is what the staggering is for.

RTX_STRATIFIED_SOFTMAX=1: the widest steps take PR #403's stratified sets instead (portable/stratified_softmax.py),
one 8192-wide weighted set per microbatch; start_step() hands it the step's targets first.
"""
import time

import numpy as np
import torch
from torch import Tensor

from track_1_short.perf.kernels.transpose import transpose_copy
from track_1_short.portable.config import STRATIFIED_SOFTMAX, VIRTUAL_WORLD
from track_1_short.portable.stratified_softmax import PortableStratified, WeightedSampledLoss
from track_1_short.sampled_softmax import CandidateBuilder, SampledLoss, _stage_index, candidate_count_at
from track_1_short.schedule import TrainingSchedule


class PortableSampledSoftmax:
    def __init__(self, schedule: TrainingSchedule, vocab_size: int, model_dim: int, max_rows: int,
                 device: torch.device):
        self.schedule = schedule
        self.counts = [candidate_count_at(schedule, s) for s in range(schedule.total_steps + 1)]
        self.stratified = None
        if STRATIFIED_SOFTMAX:
            step_rows = [schedule.lookup(s)[0].batch_size // VIRTUAL_WORLD for s in range(schedule.total_steps)]
            self.stratified = PortableStratified(self.counts, step_rows, vocab_size, max_rows)
            self.counts = self.stratified.counts
        p_values = sorted(set(self.counts) - {0})
        assert p_values
        max_p = max(p_values)
        self.builder = CandidateBuilder(vocab_size, max_p, max_rows)
        self.prefix_table: np.ndarray | None = None
        self.candidates = torch.zeros(max_p, dtype=torch.int64, device=device)
        target_pos = torch.zeros(max_rows, dtype=torch.int64, device=device)
        prefix_pos = torch.full((max_rows,), -1, dtype=torch.int64, device=device)
        vocab_pos = torch.empty(vocab_size, dtype=torch.int32, device=device)
        self.arange = torch.arange(max_p, dtype=torch.int32, device=device)
        e4m3 = torch.float8_e4m3fn
        self.loss_inputs = {
            p: SampledLoss(rows=torch.zeros(p, model_dim, dtype=e4m3, device=device),
                           rows_t=torch.zeros(model_dim, p, dtype=e4m3, device=device),
                           target_pos=target_pos, prefix_pos=prefix_pos, vocab_pos=vocab_pos)
            for p in p_values
        }
        if self.stratified is not None:
            # WIDTH appears only on the stratified steps: its sets carry column log weights.
            W = self.stratified.width
            self.loss_inputs[W] = WeightedSampledLoss(
                rows=torch.zeros(W, model_dim, dtype=e4m3, device=device),
                rows_t=torch.zeros(model_dim, W, dtype=e4m3, device=device),
                target_pos=target_pos, prefix_pos=prefix_pos, vocab_pos=vocab_pos,
                col_logw=torch.zeros(W, dtype=torch.float32, device=device))
        self.reset()

    def reset(self):
        self.builder.reset(rank=0, world_size=1)
        if self.stratified is not None:
            self.stratified.reset()

    def set_prefix_table(self, prefix_table: np.ndarray):
        self.prefix_table = prefix_table

    def start_step(self, step: int, batches):
        """RTX_STRATIFIED_SOFTMAX: before a step's first prepare(), the step's microbatch targets in order."""
        if self.stratified is not None:
            self.stratified.start_step(step, [b.targets_cpu.numpy() for b in batches], self.prefix_table,
                                       sampled=bool(self.counts[step]))

    def count_change_steps(self) -> list[int]:
        return [s for s in range(1, len(self.counts)) if self.counts[s] != self.counts[s - 1]]

    def stage_keys(self, steps) -> set[tuple[int, int]]:
        """(P, stage index) of each step: the compiled-graph variants the sampled loss adds."""
        return {(self.counts[s], _stage_index(self.schedule, s)) for s in steps}

    @torch.no_grad()
    def prepare(self, step: int, targets_cpu: Tensor, lm_head_f8_col: Tensor) -> SampledLoss | None:
        """This microbatch's candidate set, uploaded, with its lm_head rows gathered from the current fp8
        cache; None on full-softmax steps. Call after the step's fp8 refresh, right before the forward."""
        P = self.counts[step]
        if not P:
            return None
        inputs = self.loss_inputs[P]
        if self.stratified is not None and step in self.stratified.steps:
            candidates, target_pos, prefix_pos, col_logw = self.stratified.next_set(step, targets_cpu.numpy())
            t0 = time.perf_counter()
            inputs.col_logw.copy_(torch.from_numpy(col_logw))  # the first pageable copy: it waits for the GPU
            self.stratified.record_drain(time.perf_counter() - t0)
        else:
            candidates, target_pos, prefix_pos = self.builder.build(P, targets_cpu.numpy(), self.prefix_table)
        # Pageable H2D copies return once the host source is read, so the builder may reuse its scratch.
        self.candidates[:P].copy_(torch.from_numpy(candidates))
        inputs.target_pos[:target_pos.shape[0]].copy_(torch.from_numpy(target_pos))
        if prefix_pos is not None:
            inputs.prefix_pos[:prefix_pos.shape[0]].copy_(torch.from_numpy(prefix_pos))
        cand = self.candidates[:P]
        torch.index_select(lm_head_f8_col.T.view(torch.uint8), 0, cand, out=inputs.rows.view(torch.uint8))
        transpose_copy(inputs.rows.view(torch.uint8), inputs.rows_t.view(torch.uint8))
        inputs.vocab_pos.fill_(-1)
        inputs.vocab_pos.index_copy_(0, cand, self.arange[:P])
        return inputs
