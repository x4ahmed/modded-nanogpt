"""Data for one process playing the record's 8 ranks: the record's own rank slices, each cut into microbatches, and the
validation stream cut into the per-rank chunks the record evaluates.

Training: the record gives each of 8 ranks one BOS-aligned slice of batch_size / 8 tokens per step (data.py
Shard.next_batch, pack_documents, split_attention_segments at VIRTUAL_SEQ_CAP). The loader here cuts the same 8 slices
from the same shards, so every step trains on exactly the record's tokens, and the n-gram row ids are hashed over the
whole slice, as each rank hashes its own. Each slice is then cut into microbatches_per_rank equal microbatches
(config.py). The cut adds one attention-segment boundary inside a document that straddles it (the document's tokens
after the cut do not attend to the ones before it), and the last MTP targets of a microbatch fall outside it, as at
the end of a record slice. Those are the only differences from the record's batches.

Validation: the record reads val_batch_size tokens per val step, rank r taking the r-th contiguous
chunk of val_batch_size / 8. With VAL_SEQ_LEN = val_batch_size / 8 the chunks here are exactly those,
one forward each, so the validation loss is the record's to the bit of the data.
"""
import glob
from dataclasses import dataclass
from pathlib import Path

import torch

from track_1_short.config import VIRTUAL_SEQ_CAP
from track_1_short.data import (
    BOS_ID,
    Batch,
    Shard,
    _load_data_shard,
    _read_shard,
    cu_seqlens_rows,
    pack_documents,
    split_attention_segments,
)
from track_1_short.model.layers import next_multiple_of_n
from track_1_short.ngram_table import ngram_row_ids
from track_1_short.perf.pinned_batches import PinnedBatchStaging
from track_1_short.portable.config import VIRTUAL_WORLD, microbatches_per_rank


def _files(pattern: str) -> list[Path]:
    files = [Path(f) for f in sorted(glob.glob(pattern))]
    if not files:
        raise FileNotFoundError(f"No files found for pattern: {pattern}")
    return files


def microbatch_cu_seqlens_rows(microbatch_tokens: int) -> int:
    """Rows of a training microbatch's cu_seqlens table: the record's table for this many tokens per rank, or one
    segment per 64 tokens if that is longer (the cuts add a boundary). Only the mask builder reads the table."""
    return max(cu_seqlens_rows(microbatch_tokens), next_multiple_of_n(microbatch_tokens // 64, n=128))


def _upload(inputs: torch.Tensor, targets: torch.Tensor, cum_lengths: torch.Tensor, ngram_ids: torch.Tensor,
            num_tokens: int, max_num_docs: int, staging: PinnedBatchStaging) -> Batch:
    """The record's batch assembly (data._host_batch) with the n-gram ids given."""
    assert len(cum_lengths) < max_num_docs, f"{len(cum_lengths)} segments overflow the {max_num_docs}-row cu_seqlens table"
    _cum_lengths = torch.full((max_num_docs,), num_tokens)
    _cum_lengths[0] = 0
    _cum_lengths[1:len(cum_lengths) + 1] = cum_lengths
    _inputs = inputs.to(dtype=torch.int32)
    _targets = targets.to(dtype=torch.int64)
    _cum_lengths = _cum_lengths.to(dtype=torch.int32)
    _ngram_ids = ngram_ids.to(dtype=torch.int32).contiguous()
    inputs_d, targets_d, cum_seqlens_d, ngram_ids_d = staging.upload(_inputs, _targets, _cum_lengths, _ngram_ids)
    return Batch(inputs=inputs_d, targets=targets_d, cum_seqlens=cum_seqlens_d, ngram_ids=ngram_ids_d,
                 ngram_ids_cpu=_ngram_ids.numpy(), targets_cpu=_targets, inputs_cpu=_inputs.numpy())


def cut_boundaries(cum_lengths: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    """The segment ends of a slice's tokens [lo, hi), relative to lo, ending at hi - lo (the cut adds that end)."""
    inner = cum_lengths[(cum_lengths > lo) & (cum_lengths < hi)] - lo
    return torch.cat([inner, torch.tensor([hi - lo], dtype=cum_lengths.dtype)])


@dataclass
class RankSlice:
    """One record rank's tokens for one step, on the host (targets for the sampled-softmax build)."""
    rank: int
    inputs: torch.Tensor      # [T] token ids
    targets: torch.Tensor     # [T] int64
    cum_lengths: torch.Tensor  # segment ends (the record's, after split_attention_segments), last = T
    ngram_ids: torch.Tensor   # [2T] int32: bigram rows, then trigram rows (hashed over the whole slice)

    def microbatches(self, n: int, staging: PinnedBatchStaging) -> list[Batch]:
        T = self.inputs.numel()
        assert T % n == 0
        mb = T // n
        rows = microbatch_cu_seqlens_rows(mb)
        out = []
        for m in range(n):
            lo, hi = m * mb, (m + 1) * mb
            ids = torch.cat([self.ngram_ids[lo:hi], self.ngram_ids[T + lo:T + hi]])
            out.append(_upload(self.inputs[lo:hi], self.targets[lo:hi], cut_boundaries(self.cum_lengths, lo, hi), ids,
                               mb, rows, staging))
        return out


class RankSliceLoader:
    """Training data: next_step(batch_size, max_seq_len) -> the record's 8 rank slices of that step, in rank order."""

    def __init__(self, pattern: str):
        self.file_iter = iter(_files(pattern))
        # Read whole before the clock (the record streams its first shard from the clock start, record #404).
        self.shard = Shard(_read_shard(next(self.file_iter)), VIRTUAL_WORLD)
        self.next_shard_getter = self._preload()

    def _preload(self):
        try:
            return Shard.load_async(next(self.file_iter), VIRTUAL_WORLD)
        except StopIteration:
            return None

    def next_step(self, batch_size: int, max_seq_len: int, seq_cap: int = VIRTUAL_SEQ_CAP) -> list[RankSlice]:
        """seq_cap: the attention-segment cap (the record's VIRTUAL_SEQ_CAP; token superposition scales it)."""
        assert batch_size % VIRTUAL_WORLD == 0
        num_tokens_local = batch_size // VIRTUAL_WORLD
        while True:
            try:
                starts, ends = self.shard.next_batch(num_tokens_local, max_seq_len)
                break
            except StopIteration:
                assert self.next_shard_getter is not None, "out of training data"
                self.shard = self.next_shard_getter()
                self.next_shard_getter = self._preload()
        tokens = self.shard.tokens
        assert int(ends[-1][-1]) <= self.shard.readable_end(), "batch reads training-shard bytes not yet read"
        slices = []
        for rank in range(VIRTUAL_WORLD):
            inputs, targets, cum_lengths = pack_documents(tokens, starts[rank], ends[rank])
            if max_seq_len > seq_cap:
                cum_lengths = split_attention_segments(cum_lengths, seq_cap)
            assert inputs.numel() == num_tokens_local and int(cum_lengths[-1]) == num_tokens_local
            slices.append(RankSlice(rank, inputs, targets.to(torch.int64), cum_lengths.to(torch.int64),
                                    ngram_row_ids(inputs.to(torch.int32))))
        return slices


def microbatch_count(batch_size: int) -> int:
    return microbatches_per_rank(batch_size // VIRTUAL_WORLD)


def validation_batches(pattern: str, val_tokens: int, seq_len: int, staging: PinnedBatchStaging):
    """The validation stream in chunks of `seq_len` tokens (generator: one chunk uploaded at a time)."""
    assert val_tokens % seq_len == 0
    file_iter = iter(_files(pattern))
    tokens = _load_data_shard(next(file_iter))
    pos = 0
    for _ in range(val_tokens // seq_len):
        if pos + seq_len + 1 >= len(tokens):  # should not occur for val data
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos:pos + seq_len + 1]
        inputs = buf[:-1]
        cum_lengths = torch.nonzero(inputs == BOS_ID)[:, 0]
        pos += seq_len
        # The record's own table size for its per-rank validation chunk.
        yield _upload(inputs, buf[1:], cum_lengths, ngram_row_ids(inputs.to(torch.int32)), seq_len,
                      cu_seqlens_rows(seq_len), staging)
