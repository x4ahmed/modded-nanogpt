"""Settings of the single-GPU port, from the environment (read once, at import).

PORTABLE=1 selects the port everywhere the record's modules branch on it. The other knobs only matter
under PORTABLE and default to values sized for one 32 GB RTX 5090:

  RTX_MICROBATCH_TOKENS  tokens per microbatch (default 16384). Every stage's batch must be a multiple:
                         the record's batches are 8/16/24/20/8 x 16384, so 16384 and 8192 both work.
  RTX_NGRAM_DIVISOR      the n-gram table keeps 84,602,880 / divisor rows (default 32 -> 2.64M rows,
                         4.1 GB in bf16 plus the same again for its gradient). Power of two, <= 2048.
  RTX_VAL_SEQ_LEN        tokens per validation forward (default 262144: what each of the record's 8
                         ranks reads, so the metric is computed exactly as the record computes it).
  RTX_EVAL_CE_SLAB_ROWS  rows per slab of the validation logits (default 4096; fp32 [rows, 50304]).
  RTX_WARMUP_MICROBATCHES  microbatches per warmup step (default 2: compiles every graph and exercises
                         the accumulation path; the warmup is untimed and its state is discarded).
  RTX_MAX_STEPS          stop after this many optimizer steps (smoke tests); the run then validates.
  RTX_HC_DELTA           experiment/hc-delta: 0 (default) = the record's one residual stream; 1 = n static streams
                         in the lean form, the record's stream plus n - 1 deviation streams D_k (portable/hc_delta.py).
                         With 1 only: RTX_HC_DELTA_STREAMS (default 2; 2, 3 or 4), RTX_HC_DELTA_LAST_LAYER (default 6,
                         range 0-10, 7 = 6: D is dropped after that layer's last read), RTX_HC_DELTA_A_INIT (default
                         0.75: n = 2 read gains +a, -a, +a, ...; n > 2 favourite / other stream weight (1 + a) / (1 - a),
                         |a| < 1) and RTX_HC_DELTA_D_INIT (default 0: write gains; 0 = the record's forward at init).
"""
import os

PORTABLE = os.environ.get("PORTABLE") == "1"

# The record's world: gradients are averaged over 8 ranks, so a step's summed microbatch gradients
# are scaled by 1/8, whatever the number of microbatches.
VIRTUAL_WORLD = 8

MICROBATCH_TOKENS = int(os.environ.get("RTX_MICROBATCH_TOKENS", "16384"))
NGRAM_DIVISOR = int(os.environ.get("RTX_NGRAM_DIVISOR", "32"))
VAL_SEQ_LEN = int(os.environ.get("RTX_VAL_SEQ_LEN", "262144"))
EVAL_CE_SLAB_ROWS = int(os.environ.get("RTX_EVAL_CE_SLAB_ROWS", "4096"))
WARMUP_MICROBATCHES = int(os.environ.get("RTX_WARMUP_MICROBATCHES", "2"))
MAX_STEPS = int(os.environ["RTX_MAX_STEPS"]) if os.environ.get("RTX_MAX_STEPS") else None
HC_DELTA = int(os.environ.get("RTX_HC_DELTA") or "0")
HC_DELTA_STREAMS = int(os.environ.get("RTX_HC_DELTA_STREAMS") or "2")
HC_DELTA_LAST_LAYER = int(os.environ.get("RTX_HC_DELTA_LAST_LAYER") or "6")
HC_DELTA_A_INIT = float(os.environ.get("RTX_HC_DELTA_A_INIT") or "0.75")
HC_DELTA_D_INIT = float(os.environ.get("RTX_HC_DELTA_D_INIT") or "0")

assert MICROBATCH_TOKENS % 2048 == 0, "microbatches are whole 2048-token units"
assert NGRAM_DIVISOR >= 1 and NGRAM_DIVISOR & (NGRAM_DIVISOR - 1) == 0 and NGRAM_DIVISOR <= 2048
assert VAL_SEQ_LEN % 128 == 0, "validation forwards are whole attention blocks"
assert EVAL_CE_SLAB_ROWS > 0 and WARMUP_MICROBATCHES >= 1
assert MAX_STEPS is None or MAX_STEPS >= 1
assert HC_DELTA in (0, 1), "RTX_HC_DELTA: 0 (off) or 1"
assert HC_DELTA or not any(os.environ.get(f"RTX_HC_DELTA_{k}") for k in ("STREAMS", "LAST_LAYER", "A_INIT", "D_INIT")), \
    "RTX_HC_DELTA_STREAMS / _LAST_LAYER / _A_INIT / _D_INIT need RTX_HC_DELTA=1"
assert HC_DELTA_STREAMS in (2, 3, 4), "RTX_HC_DELTA_STREAMS: 2, 3 or 4"
assert 0 <= HC_DELTA_LAST_LAYER <= 10, "RTX_HC_DELTA_LAST_LAYER: 0-10 (7 = 6: layer 7 has no compute sublayer)"
assert HC_DELTA_STREAMS == 2 or -1 < HC_DELTA_A_INIT < 1, "RTX_HC_DELTA_A_INIT: |a| < 1 with more than 2 streams"
