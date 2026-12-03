"""experiment/ngram-init: start the hashed n-gram table from counts instead of zeros.

What: the record's n-gram table starts at zero (ngram_table.py), so its rows only learn what follows each
bigram / trigram through training. Here, on the clock right after t0, the table is filled from the first
RTX_NGRAM_INIT_TOKENS training tokens (the same stream the run then trains on; validation is never read):

    row[r] = scale * sum_{t -> r} sign_t * (E_hat[y_t] - E_bar) / (c_r + shrink)

over every position t whose bigram (t >= 1) or trigram (t >= 2) hashes to row r, with y_t = token t+1,
sign_t the +-1 sign-pool row the forward multiplies that row by at t (the same hash as
perf/kernels/ngram_embed.py), c_r the number of such positions, E_hat the initial token embedding with
each row scaled to unit RMS (the model's own init: embed is tied to lm_head here), and E_bar its
unigram-weighted mean. Since the signs are +-1, the forward's row * sign gives back, for a context that
owns its row, scale * c / (c + shrink) * (mean next-token embedding - E_bar): at step 0 x0_bigram already
points at the tokens that follow the context, through the tied lm_head. A context that is always
followed by the same token gets RMS ~ scale. Colliding n-grams cancel in part, as their gradients do.

Memory: the fp32 sums are built one block of rows at a time (BLOCK_BYTES), so the transient is under
1 GiB plus the per-position ids; nothing table-sized is ever allocated (the table is 2.64M x 768: an fp32
copy is 7.55 GiB, which the first 5090 smoke ran out of memory on). The cache is emptied afterwards.
Floating-point atomics (index_add_) make the last bits order-dependent on the GPU.

Knobs (portable/config.py): RTX_NGRAM_INIT_SCALE (0 = off, the baseline), RTX_NGRAM_INIT_TOKENS,
RTX_NGRAM_INIT_SHRINK. Proof line: `NGRAM_INIT run scale=... tokens=... shrink=...` (proof_line()).
"""
import glob
import time
from pathlib import Path

import torch
from torch import Tensor

from track_1_short.ngram_table import (
    BIGRAM_ROW_MULS,
    BIGRAM_SIGN_MULS,
    NGRAM_VOCAB_SIZE,
    TRIGRAM_ROW_MULS,
    TRIGRAM_SIGN_MULS,
)

BLOCK_BYTES = 1 << 28   # fp32 sums of one block of rows (peak ~2.5x this per block)
CHUNK_ENTRIES = 32768   # positions gathered per index_add_ (~150 MiB of 768-wide gathers)
CHECK_TOKENS = 1 << 20  # tokens whose device hashes are checked against the host's at start-up


def proof_line(scale: float, tokens: int, shrink: float) -> str:
    """The startup line that proves the init ran with these settings (the smoke gate checks it)."""
    return f"NGRAM_INIT run scale={scale:g} tokens={tokens} shrink={shrink:g}"


def row_ids(x: Tensor, table_rows: int = NGRAM_VOCAB_SIZE) -> tuple[Tensor, Tensor]:
    """(bigram rows [n], trigram rows [n]) int32 of a flat token stream, on x's device.

    The hashes of ngram_table.ngram_row_ids (record #360) for t >= 1 (bigram) and t >= 2 (trigram);
    earlier positions get the reserved last row of their channel, which the init leaves at zero.
    ngram_row_ids' quirk at t = 1 (its bigram reads the reserved id as x[0]) is a batch-start effect the
    init does not copy: the flat stream has no batch starts."""
    x = x.to(torch.int32)
    half = table_rows // 2
    bigram_mod, trigram_mod = half - 1, table_rows - half - 1
    n = x.numel()
    bigram = torch.full((n,), bigram_mod, dtype=torch.int32, device=x.device)
    trigram = torch.full((n,), half + trigram_mod, dtype=torch.int32, device=x.device)
    bigram[1:] = torch.bitwise_xor(BIGRAM_ROW_MULS[0] * x[1:], BIGRAM_ROW_MULS[1] * x[:-1]) % bigram_mod
    trigram[2:] = torch.bitwise_xor(torch.bitwise_xor(TRIGRAM_ROW_MULS[0] * x[2:], TRIGRAM_ROW_MULS[1] * x[1:-1]),
                                    TRIGRAM_ROW_MULS[2] * x[:-2]) % trigram_mod + half
    return bigram, trigram


def sign_ids(x: Tensor, pool_rows: int) -> tuple[Tensor, Tensor]:
    """(bigram, trigram) sign-pool rows [n] int32: perf/kernels/ngram_embed.py `_sign_rows` (row 0 early)."""
    x = x.to(torch.int32)
    mask = pool_rows - 1
    bigram = torch.zeros_like(x)
    trigram = torch.zeros_like(x)
    bigram[1:] = torch.bitwise_xor(BIGRAM_SIGN_MULS[1] * x[:-1], BIGRAM_SIGN_MULS[0] * x[1:]) & mask
    trigram[2:] = torch.bitwise_xor(torch.bitwise_xor(TRIGRAM_SIGN_MULS[2] * x[:-2], TRIGRAM_SIGN_MULS[1] * x[1:-1]),
                                    TRIGRAM_SIGN_MULS[0] * x[2:]) & mask
    return bigram, trigram


def target_vectors(embed: Tensor, targets: Tensor) -> Tensor:
    """E_hat - E_bar [vocab, D] fp32: each embedding row at unit RMS, minus the targets' unigram mean."""
    e = embed.to(torch.float32, copy=True)  # one copy, then in place (never the caller's tensor)
    e.div_(e.square().mean(dim=1, keepdim=True).sqrt_().clamp_min_(1e-12))
    counts = torch.bincount(targets.long(), minlength=e.shape[0]).to(e.dtype)
    return e.sub_((counts @ e) / counts.sum())


@torch.no_grad()
def fill_rows(table: Tensor, rows: Tensor, signs: Tensor, targets: Tensor, sign_pool: Tensor, vectors: Tensor,
              scale: float, shrink: float, block_rows: int | None = None, chunk: int | None = None) -> Tensor:
    """table[r] = scale * sum_{i: rows[i] = r} sign_pool[signs[i]] * vectors[targets[i]] / (c_r + shrink).

    Rows no entry reaches are left as they are (zero after the reset). Returns the per-row counts c."""
    n_rows, dim = table.shape
    assert rows.shape == signs.shape == targets.shape and vectors.shape[1] == dim == sign_pool.shape[1]
    counts = torch.bincount(rows.long(), minlength=n_rows)
    assert counts.numel() == n_rows, "row id outside the table"
    if block_rows is None:
        block_rows = max(1, BLOCK_BYTES // (4 * dim))
    chunk = chunk or CHUNK_ENTRIES
    for lo in range(0, n_rows, block_rows):
        hi = min(lo + block_rows, n_rows)
        sel = torch.nonzero((rows >= lo) & (rows < hi)).squeeze(1)
        if sel.numel() == 0:
            continue
        acc = torch.zeros(hi - lo, dim, dtype=torch.float32, device=table.device)
        for start in range(0, sel.numel(), chunk):
            idx = sel[start:start + chunk]
            contrib = vectors[targets[idx].long()]  # fp32 gather, signed in place
            contrib.mul_(sign_pool[signs[idx].long()])
            acc.index_add_(0, rows[idx].long() - lo, contrib)
            del contrib
        c = counts[lo:hi]
        touched = c > 0
        factor = torch.where(touched, scale / (c.to(torch.float32) + shrink).clamp_min(1e-30), 0.0)
        acc.mul_(factor[:, None])
        block = table[lo:hi]
        block[touched] = acc[touched].to(table.dtype)
        del acc, sel, touched, factor
    return counts


def read_train_tokens(pattern: str, n_tokens: int) -> Tensor:
    """The first n_tokens of the training shards in the loader's (sorted) order, int32 on the host."""
    from track_1_short.data import _load_data_shard

    parts, have = [], 0
    for file in sorted(glob.glob(pattern)):
        shard = _load_data_shard(Path(file))[: n_tokens - have]
        parts.append(shard.to(torch.int32))
        have += shard.numel()
        if have >= n_tokens:
            break
    assert have >= 3, f"no training tokens under {pattern}"
    return torch.cat(parts)


@torch.no_grad()
def init_table(table: Tensor, sign_pool: Tensor, embed: Tensor, train_files: str, n_tokens: int,
               scale: float, shrink: float) -> dict:
    """Fill the (reset, all-zero) n-gram table from the first n_tokens training tokens. Returns stats."""
    start = time.perf_counter()
    alloc_before = torch.cuda.memory_allocated(table.device) if table.is_cuda else 0
    x = read_train_tokens(train_files, n_tokens).to(table.device, non_blocking=True)
    n = x.numel()
    bigram_rows, trigram_rows = row_ids(x, table.shape[0])
    bigram_signs, trigram_signs = sign_ids(x, sign_pool.shape[0])
    # Start-up check: the device's int32 hashes equal the host's (the record hashes rows on the host).
    head = x[:CHECK_TOKENS].cpu()
    for got, want in zip((bigram_rows, trigram_rows, bigram_signs, trigram_signs),
                         (*row_ids(head, table.shape[0]), *sign_ids(head, sign_pool.shape[0]))):
        assert torch.equal(got[:head.numel()].cpu(), want), "device n-gram hash differs from the host's"
    y = x[1:]  # position t predicts token t + 1; the last position has no target
    rows = torch.cat([bigram_rows[1:n - 1], trigram_rows[2:n - 1]])
    signs = torch.cat([bigram_signs[1:n - 1], trigram_signs[2:n - 1]])
    targets = torch.cat([y[1:], y[2:]])
    vectors = target_vectors(embed, y)
    del bigram_rows, trigram_rows, bigram_signs, trigram_signs, head, x, y
    counts = fill_rows(table, rows, signs, targets, sign_pool, vectors, scale, shrink)
    del rows, signs, targets, vectors
    row_rms, _ = table_rms(table)  # blockwise: never a table-sized copy
    stats = dict(tokens=n, rows_touched=int((counts > 0).sum()), rows=table.shape[0], row_rms=row_rms)
    del counts
    if table.is_cuda:
        torch.cuda.synchronize(table.device)
        torch.cuda.empty_cache()  # hand the build's transient blocks back before training allocates
        stats["alloc_before_gib"] = alloc_before / 2**30
        stats["alloc_after_gib"] = torch.cuda.memory_allocated(table.device) / 2**30
    stats["build_ms"] = 1000 * (time.perf_counter() - start)
    return stats


@torch.no_grad()
def table_rms(table: Tensor, block_rows: int = 1 << 16) -> tuple[float, int]:
    """(RMS over the nonzero rows, number of nonzero rows), blockwise (~200 MiB fp32 per block of 768-wide
    rows): the build's stats and the end-of-run diagnostic. Zero rows add nothing to the sum of squares."""
    total, count = 0.0, 0
    for lo in range(0, table.shape[0], block_rows):
        block = table[lo:lo + block_rows].to(torch.float32, copy=True)  # copy: never square the table
        total += float(block.square_().sum())
        count += int((block.amax(dim=1) > 0).sum())  # squares: a row is nonzero iff its max is > 0
        del block
    return ((total / (count * table.shape[1])) ** 0.5 if count else 0.0), count
