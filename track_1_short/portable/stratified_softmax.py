"""PR #403's stratified sampled softmax on the PR #414 port (RTX_STRATIFIED_SOFTMAX=1; default off).

What (PR #403, track_1_short/stratified_softmax.py on experiment/vocab-prune-h100): on the steps where the record's
candidate set is 24576 wide, the training CE normalizes over 8192 columns instead. A rank's microbatch is split into
16384-row chunks, each with its own candidate set:
  - the exact part, 6144 ids at weight 1: every class that is a target in the chunk, filled up with the classes this
    rank has seen most often as targets so far in the run;
  - the tail, 2048 ids drawn uniformly without replacement from ALL the remaining classes, each at weight
    w = (remaining classes) / 2048.
The loss normalizes over Z_hat = sum_exact exp(z) + w * sum_tail exp(z), an unbiased estimate of the full normalizer;
the CE kernel gets one log weight per column (0 exact, log w tail).

Mapped onto PR #414 (1049 steps): the widest stage is P = 24576 on steps 845-969 (stage 2's last third, 125 steps,
49152 rows per rank = 3 chunks), so those steps run the stratified sets. Two #414 pieces meet it:
  - CPLM: the <copy> gate (config.COPY_TOKEN_ID) is forced into every chunk's EXACT part (weight 1), as #414's own
    CandidateBuilder forces it into its sets; the kernel is #414's plain CPLM CE kernel with #403's column-weight
    patch (portable/stratified_ce.py).
  - Sampled lm_head dW (#371/#382): #414 samples the dW's positive part on these steps (49152 rows per rank >=
    sampled_head.MIN_ROWS). It stays on: the decision is the step's (sampled_head.STEP_ROWS), not the 16384-row chunk's.
    The two estimators compose (columns of the normalizer, rows of the dW gradient); both are unbiased.

On one GPU: the record's rank r is the port's microbatches [r * K/8, (r + 1) * K/8) of a K-microbatch step (K = 24 on
these steps, so 3 microbatches per rank = its 3 chunks). Each of the 8 virtual ranks keeps its own builder -- its own
target counts and its own tail RNG stream, seeded with its rank -- and builds its 3 chunks in ONE call from its 3
microbatches' targets, then counts them (after the build, as in #403). Every sampled step is counted, stratified or not.
A microbatch is exactly one chunk, so the loss itself needs no chunking. Builds run lazily at a rank's first
microbatch, on the host, while the GPU still runs the previous microbatch.

Host-side and numpy-only; the GPU half is portable/stratified_ce.py.
"""
import time
from dataclasses import dataclass

import numpy as np
from torch import Tensor

from track_1_short.config import COPY_TOKEN_ID
from track_1_short.portable.config import STRATIFIED_EXACT_IDS, STRATIFIED_FAST_ORDER, VIRTUAL_WORLD
from track_1_short.sampled_softmax import SampledLoss

# The record candidate count these sets replace (sampled_softmax.CANDIDATES_BY_STAGE: stage 2's last third).
REPLACED_COUNT = 24576
RECORD_WIDTHS = (10240, 14336, 24576)  # the record's own candidate counts: a stratified width must differ from them
DEFAULT_EXACT_IDS = 6144               # PR #403's
TAIL_IDS = 2048
SM120_SHARED_MEMORY = 101376           # bytes per block on the RTX 5090
CHUNK_ROWS = 16384


def width_of(exact_ids: int) -> int:
    """The set width for `exact_ids` exact columns (RTX_STRATIFIED_EXACT_IDS) plus the tail, checked: at least PR
    #403's exact part, whole 128-column blocks, narrower than the set it replaces and none of the record's widths (each P
    is its own compiled graph and loss_inputs slot), and the plain CE kernel's fp16 row (2 B per column, plus its
    statics) inside SM120's shared memory."""
    width = exact_ids + TAIL_IDS
    assert exact_ids >= DEFAULT_EXACT_IDS, f"RTX_STRATIFIED_EXACT_IDS={exact_ids} < {DEFAULT_EXACT_IDS}"
    assert width % 128 == 0, f"width {width} is not a whole number of 128-column blocks"
    assert width < REPLACED_COUNT, f"width {width} is not narrower than the replaced {REPLACED_COUNT}"
    assert width not in RECORD_WIDTHS, f"width {width} is a record candidate count {RECORD_WIDTHS}"
    assert 2 * width + 1024 <= SM120_SHARED_MEMORY, f"width {width}: the CE kernel's row does not fit SM120"
    return width


EXACT_IDS = STRATIFIED_EXACT_IDS
WIDTH = width_of(EXACT_IDS)  # 8192 by default: a legal CE kernel width (a multiple of 8)
# A chunk with more distinct targets than EXACT_IDS grows its exact part and shrinks its tail (still
# unbiased); the tail never goes below this.
MIN_TAIL_IDS = 256
# The tail draws have their own generator, seeded per rank: no global RNG stream is touched.
TAIL_SEED = 20011


def stratified_counts(record_counts: list[int], width: int = WIDTH) -> list[int]:
    """The run's candidate count per step: `width` where the record's is REPLACED_COUNT."""
    assert width not in record_counts, f"{width} is already a record candidate count"
    return [width if count == REPLACED_COUNT else count for count in record_counts]


def weighted_kernel_source(source: str) -> str:
    """The CE kernel source (perf/kernels/cross_entropy.py) with a per-column log weight added inside
    every exp(): the forward sum, the dense gradient and the sparse target correction. With col_logw
    all zero it computes what the unweighted kernel computes. (PR #403, unchanged.)"""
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


def rank_order(counts: np.ndarray, fast: bool, width: int = WIDTH) -> np.ndarray:
    """Classes by count, most frequent first, ties by id: np.argsort(-counts, kind="stable"), or with `fast` an exact
    prefix of it (RTX_STRATIFIED_FAST_ORDER): every class whose count reaches the WIDTH-th largest, sorted the same way.
    All ties at that count are in, so it is the full order's first len(prefix) >= WIDTH entries; the fill never reads
    past WIDTH (it needs num_exact <= WIDTH - MIN_TAIL_IDS ids, the targets among them). An all-equal count makes the
    prefix the whole vocabulary (correct, just no faster)."""
    V = counts.shape[0]
    if not fast or V <= width:
        return np.argsort(-counts, kind="stable")
    kth = np.partition(counts, V - width)[V - width]
    head = np.flatnonzero(counts >= kth)
    return head[np.argsort(-counts[head], kind="stable")]


class StratifiedBuilder:
    """Host build of one rank's stratified sets (PR #403's, plus <copy> in the exact part). Scratch is reused, so one
    build runs at a time."""

    def __init__(self, vocab_size: int, max_rows: int, rank: int, fast_order: bool = False,
                 exact_ids: int = EXACT_IDS):
        assert max_rows % CHUNK_ROWS == 0 and COPY_TOKEN_ID < vocab_size
        self.vocab_size = V = vocab_size
        self.rank = rank
        self.fast_order = fast_order
        self.exact_ids, self.width = exact_ids, width_of(exact_ids)
        WIDTH = self.width
        max_chunks = max_rows // CHUNK_ROWS
        self.counts = np.zeros(V, dtype=np.int64)       # this rank's targets so far: the ranking's data
        self.mark = np.zeros(V + 1, dtype=bool)         # the chunk's exact part
        self.is_tail = np.zeros(V, dtype=bool)
        # class -> position in the chunk's set; entry V stays -1, the "no prefix target" sentinel.
        self.pos = np.empty(V + 1, dtype=np.int64)
        self.pos[V] = -1
        self.arange = np.arange(WIDTH, dtype=np.int64)
        self.candidates = np.empty(max_chunks * WIDTH, dtype=np.int64)
        self.col_logw = np.empty(max_chunks * WIDTH, dtype=np.float32)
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
        """(candidates, target_pos, prefix_pos, col_logw) for one rank's rows; views into scratch.

        candidates and col_logw hold the chunks' sets back to back, WIDTH entries each, ids ascending
        within a set. target_pos / prefix_pos are positions in the row's own chunk's set; a prefix
        target outside the exact part is dropped (-1), as the record drops one outside its set.
        prefix_pos is None when there is no prefix table yet (warmup).
        """
        V, mark, is_tail, pos = self.vocab_size, self.mark, self.is_tail, self.pos
        WIDTH, EXACT_IDS = self.width, self.exact_ids
        T = targets.shape[0]
        assert T % CHUNK_ROWS == 0, f"{T} rows is not a whole number of {CHUNK_ROWS}-row chunks"
        chunks = T // CHUNK_ROWS
        # Classes by how often this rank has seen them as targets, most frequent first (before this step).
        order = rank_order(self.counts, self.fast_order, WIDTH)
        for k in range(chunks):
            rows = slice(k * CHUNK_ROWS, (k + 1) * CHUNK_ROWS)
            cols = slice(k * WIDTH, (k + 1) * WIDTH)
            chunk_targets = targets[rows]
            mark.fill(False)
            mark[chunk_targets] = True
            mark[COPY_TOKEN_ID] = True  # the CPLM <copy> gate is always an exact candidate (PR #414)
            num_targets = int(np.count_nonzero(mark[:V]))
            num_exact = max(EXACT_IDS, num_targets)
            num_tail = WIDTH - num_exact
            assert num_tail >= MIN_TAIL_IDS, f"{num_targets} distinct targets leave a tail of {num_tail}"
            self.grown_chunks += num_targets > EXACT_IDS
            if num_exact != num_targets:
                fill = order[~mark[order]][:num_exact - num_targets]
                assert fill.size == num_exact - num_targets, "the class order is shorter than the exact fill"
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
        return self.candidates[:chunks * WIDTH], self.target_pos[:T], prefix_pos, self.col_logw[:chunks * WIDTH]


@dataclass(slots=True)
class WeightedSampledLoss(SampledLoss):
    """A SampledLoss whose columns carry log weights: cplm_loss runs the column-weighted CPLM CE on it
    (portable/stratified_ce.py)."""
    col_logw: Tensor = None  # (WIDTH,) fp32, 0 for exact columns, log w for the tail


class PortableStratified:
    """The 8 virtual ranks' builders and the step's sets, handed out one microbatch (= one chunk) at a time."""

    def __init__(self, record_counts: list[int], step_rows: list[int], vocab_size: int, microbatch_rows: int,
                 fast_order: bool = STRATIFIED_FAST_ORDER, exact_ids: int = EXACT_IDS):
        """record_counts: the record's candidate count per step; step_rows: the record's rows per rank per step."""
        assert microbatch_rows == CHUNK_ROWS, f"a microbatch must be one {CHUNK_ROWS}-row chunk, not {microbatch_rows}"
        self.exact_ids, self.width, self.vocab_size = exact_ids, width_of(exact_ids), vocab_size
        self.counts = stratified_counts(record_counts, self.width)
        self.steps = frozenset(s for s in range(len(step_rows)) if self.counts[s] != record_counts[s])
        rank_rows = {step_rows[s] for s in self.steps}
        assert len(rank_rows) == 1 and all(r % CHUNK_ROWS == 0 for r in rank_rows), \
            f"stratified steps need one rank batch size, a multiple of {CHUNK_ROWS} rows: {rank_rows}"
        self.rank_rows = rank_rows.pop()
        self.fast_order = fast_order
        self.builders = [StratifiedBuilder(vocab_size, self.rank_rows, rank, fast_order, exact_ids)
                         for rank in range(VIRTUAL_WORLD)]
        self.step = None
        self.served = 0  # microbatches that took a stratified set since the last reset
        self.reset_timers()

    def reset_timers(self):
        """Host time counters (no syncs added): the builds (build + observe in next_set) and the wait of each stratified
        microbatch's first pageable copy in PortableSampledSoftmax.prepare (it drains the GPU), split by whether the
        microbatch is its virtual rank's first (chunk 0, which built) or not."""
        self.build_s, self.build_steps = 0.0, set()
        self.drain_s, self.drain_n = [0.0, 0.0], [0, 0]
        self.last_chunk = None

    def record_drain(self, seconds: float):
        first = 0 if self.last_chunk == 0 else 1
        self.drain_s[first] += seconds
        self.drain_n[first] += 1

    def describe(self) -> str:
        # The nominal tail weight only off the default, so the default's line is unchanged.
        w = "" if self.exact_ids == DEFAULT_EXACT_IDS else f", w={(self.vocab_size - self.exact_ids) / TAIL_IDS:.2f}"
        return (f"steps {min(self.steps)}-{max(self.steps)} ({len(self.steps)}) run P={self.width} "
                f"({self.exact_ids} exact incl. <copy> + {TAIL_IDS} weighted tail{w}) per {CHUNK_ROWS}-row chunk, "
                f"{self.rank_rows // CHUNK_ROWS} chunks per virtual rank, {VIRTUAL_WORLD} virtual ranks, "
                f"fast_order={'on' if self.fast_order else 'off'}")

    def summary(self) -> str:
        steps = max(1, len(self.build_steps))
        drain = " ".join(f"{name} {1000 * s:.1f} ms / {n} ({1000 * s / max(1, n):.2f} ms each)"
                         for name, s, n in zip(("chunk0", "other"), self.drain_s, self.drain_n))
        return (f"served={self.served} stratified microbatch sets; chunks with a grown exact part "
                f"{sum(b.grown_chunks for b in self.builders)}; fast_order={'on' if self.fast_order else 'off'} "
                f"build {1000 * self.build_s:.1f} ms total, {1000 * self.build_s / steps:.2f} ms per stratified step "
                f"({len(self.build_steps)} steps); drain-wait {drain}")

    def reset(self):
        for builder in self.builders:
            builder.reset()
        self.step = None
        self.served = 0
        self.reset_timers()

    def start_step(self, step: int, targets: list[np.ndarray], prefix_table: np.ndarray | None, sampled: bool):
        """Before a step's first microbatch: its microbatches' targets, in order. A sampled step that is not
        stratified only counts each virtual rank's targets (the record counts every sampled step)."""
        num = len(targets)
        self.step, self.targets, self.prefix_table = step, targets, prefix_table
        self.next_microbatch = 0
        self.rank_sets = None
        if not sampled:
            return  # full softmax (the batch-20 taper too): no sets, nothing counted
        assert num % VIRTUAL_WORLD == 0 or num < VIRTUAL_WORLD, f"{num} microbatches do not split over the ranks"
        self.per_rank = max(1, num // VIRTUAL_WORLD)  # 1 in the warmup's short steps: a rank per microbatch
        if step not in self.steps:
            for rank in range(num // self.per_rank):
                self.builders[rank].observe(self._rank_targets(rank))

    def _rank_targets(self, rank: int) -> np.ndarray:
        return np.concatenate(self.targets[rank * self.per_rank:(rank + 1) * self.per_rank])

    def next_set(self, step: int, targets: np.ndarray):
        """The next microbatch's (candidates, target_pos, prefix_pos, col_logw), one chunk of its rank's sets."""
        assert step == self.step and step in self.steps
        m = self.next_microbatch
        self.next_microbatch += 1
        assert np.array_equal(targets, self.targets[m]), "microbatches prepared out of order"
        rank, chunk = divmod(m, self.per_rank)
        self.last_chunk = chunk
        if chunk == 0:
            t0 = time.perf_counter()
            rank_targets = self._rank_targets(rank)
            self.rank_sets = self.builders[rank].build(rank_targets, self.prefix_table)
            self.builders[rank].observe(rank_targets)  # after the build: a step's ranking is the targets before it
            self.build_s += time.perf_counter() - t0
            self.build_steps.add(step)
        candidates, target_pos, prefix_pos, col_logw = self.rank_sets
        self.served += 1
        W = self.width
        cols, rows = slice(chunk * W, (chunk + 1) * W), slice(chunk * CHUNK_ROWS, (chunk + 1) * CHUNK_ROWS)
        return candidates[cols], target_pos[rows], None if prefix_pos is None else prefix_pos[rows], col_logw[cols]
