"""Stratified candidate sets for the widest sampled-softmax steps (PR #403's idea, here on PR #414).

What: on the steps where the record's candidate set is 24576 wide (the last third of stage 2: steps
845-969 of the default 1049-step run), the training CE normalizes over WIDTH = EXACT_IDS + TAIL_IDS
columns instead (13184 by default). A rank's 49152-row microbatch is split into 3 chunks of 16384 rows,
each with its own candidate set:
  - the exact part, EXACT_IDS ids at weight 1: every class that is a target in the chunk and the CPLM
    <copy> gate (config.COPY_TOKEN_ID, forced in as #414's own CandidateBuilder forces it), filled up
    with the classes this rank has seen most often as targets so far in the run;
  - the tail, TAIL_IDS ids drawn uniformly without replacement from ALL the remaining classes, each at
    weight w = (remaining classes) / TAIL_IDS (39168 / 2048 = 19.125 by default).
The loss normalizes over Z_hat = sum_exact exp(z) + w * sum_tail exp(z), an unbiased estimate of the
full-vocabulary normalizer, so every class is still pushed down with the right strength on average.
The CE kernel gets one log weight per column (0 for exact columns, log w for tail columns); the CPLM
mixture reads only the target and <copy> columns, both exact.

Why: the logit GEMM, the CE kernel and both gradient GEMMs of these steps run at 13184 columns instead
of 24576. The record's set must hold a 49152-row microbatch's distinct targets (~10k) plus unweighted
negatives; 16384 rows hold at most ~5.3k distinct targets, and the weighted tail stands in for every
class left out. The 11136-wide exact part (PR #403 used 6144) is the setting that kept the loss on the
RTX 5090 port of #414 (docs/stratified-414-h100.md).

Why chunks of the loss only: the model's forward and backward still run once over the whole microbatch;
only the lm_head GEMMs and the CE kernel run per chunk (perf/kernels/stratified_cplm.py). #414's sampled
lm_head dW stays on: its decision is the rank's 49152 rows, not the chunk's 16384.

Host-side and numpy-only, like CandidateBuilder: it runs on the same prep thread
(perf/sampled_softmax_overlap.py). The sets of a step are returned concatenated, chunk after chunk.

Knobs (environment, read at import): STRATIFIED_SOFTMAX=0 turns it off: every step then runs #414's own
sets, the same computation as #414 (for same-node baselines); default 1. STRATIFIED_EXACT_IDS sets the
exact part (default 11136).
"""
import os

import numpy as np

from track_1_short.config import COPY_TOKEN_ID

_enabled = os.environ.get("STRATIFIED_SOFTMAX", "1")
assert _enabled in ("0", "1"), f"STRATIFIED_SOFTMAX must be 0 or 1, got {_enabled!r}"
ENABLED = _enabled == "1"
DEFAULT_EXACT_IDS = 11136
EXACT_IDS = int(os.environ.get("STRATIFIED_EXACT_IDS", str(DEFAULT_EXACT_IDS)))
assert ENABLED or EXACT_IDS == DEFAULT_EXACT_IDS, "STRATIFIED_EXACT_IDS needs STRATIFIED_SOFTMAX=1"
# The record candidate count these sets replace (sampled_softmax.CANDIDATES_BY_STAGE: stage 2's last third).
REPLACED_COUNT = 24576
RECORD_WIDTHS = (10240, 14336, 24576)  # the record's own candidate counts: a stratified width must differ
TAIL_IDS = 2048
MIN_EXACT_IDS = 6144                   # PR #403's exact part
CHUNK_ROWS = 16384
# A chunk with more distinct targets (and <copy>) than EXACT_IDS grows its exact part and shrinks its
# tail (still unbiased); the tail never goes below this.
MIN_TAIL_IDS = 256
# The tail draws have their own generator, seeded per rank: no global RNG stream is touched.
TAIL_SEED = 20011
# How many steps ahead the prep thread builds while a stratified step is near (#414 builds one step ahead).
# The build is ~3 ms of numpy but runs while the main thread launches the optimizer in Python, so it waits
# on the GIL and took ~35 ms per step on the H100 node with one step of lead; two steps give it room.
# Other steps keep #414's one-step lead. 1 restores it everywhere; at most 3 (CandidateStaging's 4 slots).
PREP_LOOKAHEAD = int(os.environ.get("STRATIFIED_PREP_LOOKAHEAD", "2"))
assert 1 <= PREP_LOOKAHEAD <= 3, f"STRATIFIED_PREP_LOOKAHEAD must be 1-3, got {PREP_LOOKAHEAD}"


def width_of(exact_ids: int) -> int:
    """The set width for `exact_ids` exact columns plus the tail, checked: at least PR #403's exact part,
    whole 128-column blocks (the CE kernel loads 8 columns per thread and guards a partial last pass; the
    fp8 GEMMs need multiples of 16), narrower than the set it replaces, and none of the record's widths
    (each P is its own compiled graph and loss_inputs slot)."""
    width = exact_ids + TAIL_IDS
    assert exact_ids >= MIN_EXACT_IDS, f"STRATIFIED_EXACT_IDS={exact_ids} < {MIN_EXACT_IDS}"
    assert width % 128 == 0, f"width {width} is not a whole number of 128-column blocks"
    assert width < REPLACED_COUNT, f"width {width} is not narrower than the replaced {REPLACED_COUNT}"
    assert width not in RECORD_WIDTHS, f"width {width} is a record candidate count {RECORD_WIDTHS}"
    return width


WIDTH = width_of(EXACT_IDS)  # 13184 by default


def stratified_counts(record_counts: list[int], enabled: bool = ENABLED, width: int = WIDTH) -> list[int]:
    """The run's candidate count per step: `width` where the record's is REPLACED_COUNT (if enabled)."""
    if not enabled:
        return list(record_counts)
    assert width not in record_counts, f"{width} is already a record candidate count"
    return [width if count == REPLACED_COUNT else count for count in record_counts]


def weighted_kernel_source(source: str) -> str:
    """The CE kernel source (perf/kernels/cross_entropy.py CE_KERNEL_SOURCE) with a per-column log weight
    added inside every exp(): the forward sum, the dense gradient and the sparse target correction. With
    col_logw all zero it computes what the unweighted kernel computes. (PR #403's patch, unchanged; the CPLM
    patches of perf/kernels/cplm.py apply on top of it.)"""
    swaps = [
        ("    const float* __restrict__ prefix_weight_ptr,\n",
         "    const float* __restrict__ prefix_weight_ptr,\n    const float* __restrict__ col_logw,\n"),
        ("thread_sum += __expf(tmp - A);", "thread_sum += __expf(tmp - A + col_logw[idx + k]);"),
        ("          float sigmoid_u = __half2float(sigmoid_us[j + t]);\n"
         "          float z = A * sigmoid_u;\n"
         "          float p = __expf(z - lse);\n",
         "          float sigmoid_u = __half2float(sigmoid_us[j + t]);\n"
         "          float z = A * sigmoid_u;\n"
         "          float p = __expf(z - lse + col_logw[idx + j + t]);\n"),
        ("    float sigmoid_u = __half2float(smem[target]);\n"
         "    float z = A * sigmoid_u;\n"
         "    float p = __expf(z - lse);\n",
         "    float sigmoid_u = __half2float(smem[target]);\n"
         "    float z = A * sigmoid_u;\n"
         "    float p = __expf(z - lse + col_logw[target]);\n"),
    ]
    for old, new in swaps:
        assert source.count(old) == 1, f"CE kernel source changed: {old!r}"
        source = source.replace(old, new)
    return source


def class_order(counts: np.ndarray, k: int) -> np.ndarray:
    """A prefix of np.argsort(-counts, kind="stable") at least k long, computed without sorting every class:
    the classes whose count reaches the k-th largest (all ties included), stably sorted. Stable sorting
    keeps ascending class ids within equal counts, and flatnonzero lists them ascending, so this is
    exactly the full order's first len(result) entries (~0.3 ms instead of ~1.7 ms on 50k classes)."""
    V = counts.shape[0]
    if k >= V:
        return np.argsort(-counts, kind="stable")
    kth = np.partition(counts, V - k)[V - k]
    head = np.flatnonzero(counts >= kth)
    return head[np.argsort(-counts[head], kind="stable")]


class StratifiedBuilder:
    """Host build of one rank's stratified sets (PR #403's, plus <copy> in the exact part). Scratch is
    reused, so one build runs at a time."""

    def __init__(self, vocab_size: int, max_rows: int, rank: int, exact_ids: int = EXACT_IDS):
        assert max_rows % CHUNK_ROWS == 0 and COPY_TOKEN_ID < vocab_size
        self.vocab_size = V = vocab_size
        self.rank = rank
        self.exact_ids, self.width = exact_ids, width_of(exact_ids)
        max_chunks = max_rows // CHUNK_ROWS
        self.counts = np.zeros(V, dtype=np.int64)       # this rank's targets so far: the ranking's data
        self.mark = np.zeros(V + 1, dtype=bool)         # the chunk's exact part
        self.is_tail = np.zeros(V, dtype=bool)
        # class -> position in the chunk's set; entry V stays -1, the "no prefix target" sentinel.
        self.pos = np.empty(V + 1, dtype=np.int64)
        self.pos[V] = -1
        self.arange = np.arange(self.width, dtype=np.int64)
        self.candidates = np.empty(max_chunks * self.width, dtype=np.int64)
        self.col_logw = np.empty(max_chunks * self.width, dtype=np.float32)
        self.target_pos, self.prefix_pos = np.empty((2, max_rows), dtype=np.int64)
        self.reset()

    def reset(self):
        self.counts.fill(0)
        self.rng = np.random.Generator(np.random.PCG64([TAIL_SEED, self.rank]))
        self.grown_chunks = 0  # chunks whose distinct targets (and <copy>) exceeded the exact part

    def observe(self, targets: np.ndarray):
        """Count a step's targets. Called for every sampled step, after its set is built."""
        self.counts += np.bincount(targets, minlength=self.vocab_size)

    def build(self, targets: np.ndarray, prefix_table: np.ndarray | None):
        """(candidates, target_pos, prefix_pos, col_logw) for one microbatch; views into scratch.

        candidates and col_logw hold the chunks' sets back to back, WIDTH entries each, ids ascending
        within a set. target_pos / prefix_pos are positions in the row's own chunk's set; a prefix
        target outside the exact part is dropped (-1), as the record drops one outside its set.
        prefix_pos is None when there is no prefix table yet (warmup).
        """
        V, mark, is_tail, pos = self.vocab_size, self.mark, self.is_tail, self.pos
        width, exact_ids = self.width, self.exact_ids
        T = targets.shape[0]
        assert T % CHUNK_ROWS == 0, f"{T} rows is not a whole number of {CHUNK_ROWS}-row chunks"
        chunks = T // CHUNK_ROWS
        # Classes by how often this rank has seen them as targets, most frequent first (before this step):
        # the first `width` or more of the full stable order, enough for any fill below (class_order).
        order = class_order(self.counts, width)
        for k in range(chunks):
            rows = slice(k * CHUNK_ROWS, (k + 1) * CHUNK_ROWS)
            cols = slice(k * width, (k + 1) * width)
            chunk_targets = targets[rows]
            mark.fill(False)
            mark[chunk_targets] = True
            mark[COPY_TOKEN_ID] = True  # the CPLM <copy> gate is always an exact candidate (PR #414)
            num_targets = int(np.count_nonzero(mark[:V]))
            num_exact = max(exact_ids, num_targets)
            num_tail = width - num_exact
            assert num_tail >= MIN_TAIL_IDS, f"{num_targets} distinct targets leave a tail of {num_tail}"
            self.grown_chunks += num_targets > exact_ids
            if num_exact != num_targets:
                fill = order[~mark[order]][:num_exact - num_targets]
                assert fill.shape[0] == num_exact - num_targets, "class_order prefix too short for the fill"
                mark[fill] = True
            rest = np.flatnonzero(~mark[:V])
            tail = self.rng.choice(rest, size=num_tail, replace=False)
            is_tail.fill(False)
            is_tail[tail] = True
            candidates = np.flatnonzero(mark[:V] | is_tail)  # ascending
            self.candidates[cols] = candidates
            self.col_logw[cols] = np.where(is_tail[candidates], np.float32(np.log(rest.size / num_tail)),
                                           np.float32(0.0))
            pos[:V].fill(-1)
            pos[candidates] = self.arange
            np.take(pos, chunk_targets, out=self.target_pos[rows])
            if prefix_table is not None:
                pos[tail] = -1  # prefix targets stay exact: a tail column is no prefix target
                np.take(pos, np.take(prefix_table, chunk_targets), out=self.prefix_pos[rows])
        prefix_pos = None if prefix_table is None else self.prefix_pos[:T]
        return self.candidates[:chunks * width], self.target_pos[:T], prefix_pos, self.col_logw[:chunks * width]
