"""Subsample the ordinary #464 stage 2a/b softmax inside each 24,576-row microbatch.

The original stride sweep still chooses a sorted parent set once per virtual rank.
Conditioned on that set, the weighted sum of exponentials estimates its normalizer
without bias. Taking the log or dividing by that estimate introduces bias.
WIDTH is RTX_NESTED_WIDTH: 8,192 (default) or 12,288 (6,144 exact + 6,144 tail at the floor).
"""
import numpy as np

from track_1_short.config import COPY_TOKEN_ID
from track_1_short.portable.config import NESTED_WIDTH
from track_1_short.stratified_softmax import CHUNK_ROWS, EXACT_IDS, MIN_TAIL_IDS

PARENT = 14336
WIDTH = NESTED_WIDTH
STEPS = range(883, 1254)  # zero based, pinned to the 1,495-update #464 schedule


def build_nested(parent, parent_pos, counts, step, rank):
    """Return two exact-first sets, remapped targets and the two LUT weight pairs.

    parent_pos indexes parent, and counts is the rank's target histogram *before*
    this step. Prefix weight is zero and there is only one prediction per row.
    """
    if parent.shape != (PARENT,) or parent_pos.shape != (2 * CHUNK_ROWS,):
        raise ValueError(f"Unexpected #464 parent or target shape: {parent.shape}, {parent_pos.shape}")
    copy = np.searchsorted(parent, COPY_TOKEN_ID)
    if copy == PARENT or parent[copy] != COPY_TOKEN_ID:
        raise ValueError("Parent set missing <copy>")
    # Separate from both #464's stride sweep and the late stratified RNG.
    rng = np.random.default_rng([464, step, rank])
    candidates = np.empty((2, WIDTH), dtype=np.int64)
    positions = np.empty_like(parent_pos)
    meta = np.empty((2, 2), dtype=np.float32)
    required = np.empty(PARENT, dtype=bool)
    remap = np.empty(PARENT, dtype=np.int64)
    frequency = counts[parent]
    for k in range(2):
        rows = slice(k * CHUNK_ROWS, (k + 1) * CHUNK_ROWS)
        local = parent_pos[rows]
        required.fill(False)
        required[local] = True
        required[copy] = True
        n = np.count_nonzero(required)
        # A vector load in the FP8 kernel spans eight columns of one weight.
        exact = (max(n, EXACT_IDS) + 7) // 8 * 8
        tail = WIDTH - exact
        if tail < MIN_TAIL_IDS:
            raise ValueError(f"Nested set overflow at step {step}, rank {rank}, chunk {k}: {n} required")
        if exact > n:
            free = np.flatnonzero(~required)
            top = np.argpartition(-frequency[free], exact - n - 1)[:exact - n]
            required[free[top]] = True
        keep = np.flatnonzero(required)
        sample = rng.choice(np.flatnonzero(~required), size=tail, replace=False)
        candidates[k, :exact] = parent[keep]
        candidates[k, exact:] = parent[sample]
        remap[keep] = np.arange(exact)
        positions[rows] = remap[local]
        meta[k] = (exact, (PARENT - exact) / tail)
    return candidates.ravel(), positions, meta
