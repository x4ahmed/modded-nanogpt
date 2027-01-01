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
  RTX_NESTED             1 to subsample the #464 stage 2a/b candidate sets, 0 for the original port.
  RTX_NESTED_WIDTH       with RTX_NESTED=1, the subsets' width: 8192 (default) or 12288 (a 3x longer tail).
  RTX_PROFILE_STEPS      a:b, a diagnostic profile of steps a .. 2b-a-1 (portable/nested_profile.py); needs
                         RTX_MAX_STEPS >= 2b-a. Default off.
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
if os.environ.get("RTX_NESTED", "0") not in ("0", "1"):
    raise ValueError("RTX_NESTED must be 0 or 1")
NESTED = os.environ.get("RTX_NESTED", "0") == "1"
NESTED_WIDTH = int(os.environ.get("RTX_NESTED_WIDTH", "8192"))
if NESTED_WIDTH not in (8192, 12288):
    raise ValueError("RTX_NESTED_WIDTH must be 8192 or 12288")
if "RTX_NESTED_WIDTH" in os.environ and not NESTED:
    raise ValueError("RTX_NESTED_WIDTH needs RTX_NESTED=1")
PROFILE_STEPS = os.environ.get("RTX_PROFILE_STEPS", "")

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
