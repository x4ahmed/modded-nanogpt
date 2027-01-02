"""Settings of the single-GPU port, from the environment (read once, at import).

PORTABLE=1 selects the port everywhere the record's modules branch on it. The other knobs only matter
under PORTABLE and default to values sized for one 32 GB RTX 5090:

  RTX_MAX_MICROBATCH_TOKENS  the longest microbatch (default 24576). Each of the record's 8 rank slices of a step is
                         cut into the fewest equal microbatches not longer than this (microbatches_per_rank): with
                         the default, stage by stage 16384 -> 1, 32768 -> 2 x 16384, 49152 -> 2 x 24576, the
                         taper's 40960 -> 2 x 20480, so on the stratified stages every microbatch is exactly one of
                         the record's two candidate chunks (stratified_softmax.py).
  RTX_NGRAM_DIVISOR      the n-gram table keeps 84,602,880 / divisor rows (default 32 -> 2.64M rows,
                         2.7 GB in bf16 plus the same again for its gradient). Power of two, <= 2048.
  RTX_VAL_SEQ_LEN        tokens per validation forward (default 262144: what each of the record's 8
                         ranks reads, so the metric is computed exactly as the record computes it).
  RTX_EVAL_CE_SLAB_ROWS  rows per slab of the validation logits (default 4096; fp32 [rows, 50304]).
  RTX_WARMUP_RANKS       rank slices per warmup step (default 1: compiles every graph and exercises the
                         accumulation path; the warmup is untimed and its state is discarded).
  RTX_MAX_STEPS          stop after this many optimizer steps (smoke tests); the run then validates.
  RTX_QKV_DIAG           1 to measure how far each attention layer's Q, K and V can be computed from one another
                         (portable/qkv_diag.py, docs/qkv-share-466.md). Diagnostic only; default 0 = the base run.
  RTX_QKV_DIAG_STEPS     mid-run points: 'stages' (default: step 0 and every stage end), 'final' (none), or a comma
                         list of steps. The final model is always measured.
  RTX_QKV_DIAG_BATCHES   validation chunks (RTX_VAL_SEQ_LEN tokens each) for the mid-run points and the merge test
                         (default 8).
  RTX_QKV_DIAG_SURGERY   the merge test after the final validation: full (default, 109 variants) | quick (4) | off.
"""
import math
import os

PORTABLE = os.environ.get("PORTABLE") == "1"

# The record's world: gradients are averaged over 8 ranks, so a step's summed microbatch gradients
# are scaled by 1/8, whatever the number of microbatches.
VIRTUAL_WORLD = 8

MAX_MICROBATCH_TOKENS = int(os.environ.get("RTX_MAX_MICROBATCH_TOKENS", "24576"))
NGRAM_DIVISOR = int(os.environ.get("RTX_NGRAM_DIVISOR", "32"))
VAL_SEQ_LEN = int(os.environ.get("RTX_VAL_SEQ_LEN", "262144"))
EVAL_CE_SLAB_ROWS = int(os.environ.get("RTX_EVAL_CE_SLAB_ROWS", "4096"))
WARMUP_RANKS = int(os.environ.get("RTX_WARMUP_RANKS", "1"))
MAX_STEPS = int(os.environ["RTX_MAX_STEPS"]) if os.environ.get("RTX_MAX_STEPS") else None
if os.environ.get("RTX_QKV_DIAG", "0") not in ("0", "1"):
    raise ValueError("RTX_QKV_DIAG must be 0 or 1")
QKV_DIAG = os.environ.get("RTX_QKV_DIAG", "0") == "1"
QKV_DIAG_STEPS = os.environ.get("RTX_QKV_DIAG_STEPS", "stages").strip()
QKV_DIAG_BATCHES = int(os.environ.get("RTX_QKV_DIAG_BATCHES", "8"))
QKV_DIAG_SURGERY = os.environ.get("RTX_QKV_DIAG_SURGERY", "full")
if QKV_DIAG_STEPS not in ("stages", "final") and not all(s.strip().isdigit() for s in QKV_DIAG_STEPS.split(",")):
    raise ValueError(f"RTX_QKV_DIAG_STEPS must be 'stages', 'final' or a comma list of steps, got {QKV_DIAG_STEPS!r}")
if QKV_DIAG_SURGERY not in ("full", "quick", "off"):
    raise ValueError(f"RTX_QKV_DIAG_SURGERY must be full, quick or off, got {QKV_DIAG_SURGERY!r}")
assert QKV_DIAG_BATCHES >= 2, "the merge test's standard error needs at least two chunks"

assert MAX_MICROBATCH_TOKENS % 2048 == 0, "microbatches are whole 2048-token units"
assert NGRAM_DIVISOR >= 1 and NGRAM_DIVISOR & (NGRAM_DIVISOR - 1) == 0 and NGRAM_DIVISOR <= 2048
assert VAL_SEQ_LEN % 128 == 0, "validation forwards are whole attention blocks"
assert EVAL_CE_SLAB_ROWS > 0 and 1 <= WARMUP_RANKS <= VIRTUAL_WORLD
assert MAX_STEPS is None or MAX_STEPS >= 1


def microbatches_per_rank(rank_tokens: int) -> int:
    """The fewest equal microbatches of at most MAX_MICROBATCH_TOKENS one rank slice is cut into; each is a whole
    number of attention blocks."""
    n = math.ceil(rank_tokens / MAX_MICROBATCH_TOKENS)
    assert rank_tokens % n == 0 and (rank_tokens // n) % 128 == 0, f"{rank_tokens} tokens do not cut into {n} microbatches"
    return n
