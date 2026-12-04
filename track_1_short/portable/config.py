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
  RTX_PAIRED_REACH       experiment/paired-window: 0 (default) = the record's masks; R > 0 caps the paired-head
                         layers' (0, 2, 5) attention reach at R tokens (their mask window, in doubled positions,
                         becomes min(ws_short, 2R)), every stage and the final validation. A multiple of 64.
                         Masks only (portable/attention.py build_window_masks).
  RTX_PAIRED_REACH_STAGES experiment/paired-window: a comma list, one reach per training stage (5; 0 = the record's
                         window in that stage), in place of RTX_PAIRED_REACH during training (not both).
  RTX_PAIRED_REACH_VAL   the paired layers' reach at validation (0 = the record's window). Unset = the last
                         training stage's reach. Validation forwards are off the clock.
  RTX_SHORT_REACH        caps the normal short-window layers' (1, 8) window at R tokens, every stage and the
                         validation; 0 (default) = the record's. A multiple of 64.
  RTX_PAIRED_CONV_LAYERS experiment/paired-window: empty (default) = off; a comma list of paired layers (subset
                         of 0,2,5) that get a causal, document-local depthwise convolution over their values
                         (model/attention.py causal_doc_conv; new Adam parameter paired_conv).
  RTX_PAIRED_CONV_MODE   replace (default): the convolution replaces the layer's attention; add: attention
                         (with RTX_PAIRED_REACH if set) plus the convolution, which starts at zero.
  RTX_PAIRED_CONV_KERNEL taps of the convolution (default 8: the token itself and 7 before it), 2..64.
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
PAIRED_REACH = int(os.environ.get("RTX_PAIRED_REACH") or "0")
PAIRED_REACH_STAGES = tuple(int(x) for x in (os.environ.get("RTX_PAIRED_REACH_STAGES") or "").split(",") if x.strip())
PAIRED_REACH_VAL = int(os.environ["RTX_PAIRED_REACH_VAL"]) if os.environ.get("RTX_PAIRED_REACH_VAL") else None
SHORT_REACH = int(os.environ.get("RTX_SHORT_REACH") or "0")
PAIRED_CONV_CHOICES = (0, 2, 5)  # model/gpt.py PAIRED_HEAD_LAYERS (tests/test_paired_conv.py checks they agree)
PAIRED_CONV_LAYERS = tuple(int(x) for x in (os.environ.get("RTX_PAIRED_CONV_LAYERS") or "").split(",") if x.strip())
PAIRED_CONV_MODE = os.environ.get("RTX_PAIRED_CONV_MODE") or "replace"
PAIRED_CONV_KERNEL = int(os.environ.get("RTX_PAIRED_CONV_KERNEL") or "8")

assert MICROBATCH_TOKENS % 2048 == 0, "microbatches are whole 2048-token units"
assert NGRAM_DIVISOR >= 1 and NGRAM_DIVISOR & (NGRAM_DIVISOR - 1) == 0 and NGRAM_DIVISOR <= 2048
assert VAL_SEQ_LEN % 128 == 0, "validation forwards are whole attention blocks"
assert EVAL_CE_SLAB_ROWS > 0 and WARMUP_MICROBATCHES >= 1
assert MAX_STEPS is None or MAX_STEPS >= 1
assert PAIRED_REACH >= 0 and PAIRED_REACH % 64 == 0, f"RTX_PAIRED_REACH={PAIRED_REACH}: 0 or a positive multiple of 64"
for _reach in (*PAIRED_REACH_STAGES, PAIRED_REACH_VAL or 0, SHORT_REACH):
    assert _reach >= 0 and _reach % 64 == 0, f"reach {_reach}: 0 or a positive multiple of 64"
assert not (PAIRED_REACH and PAIRED_REACH_STAGES), "set RTX_PAIRED_REACH or RTX_PAIRED_REACH_STAGES, not both"
assert set(PAIRED_CONV_LAYERS) <= set(PAIRED_CONV_CHOICES) and len(set(PAIRED_CONV_LAYERS)) == len(PAIRED_CONV_LAYERS), \
    f"RTX_PAIRED_CONV_LAYERS={PAIRED_CONV_LAYERS}: distinct layers from {PAIRED_CONV_CHOICES}"
PAIRED_CONV_LAYERS = tuple(sorted(PAIRED_CONV_LAYERS))
assert PAIRED_CONV_MODE in ("replace", "add"), f"RTX_PAIRED_CONV_MODE={PAIRED_CONV_MODE!r}: replace or add"
assert 2 <= PAIRED_CONV_KERNEL <= 64, f"RTX_PAIRED_CONV_KERNEL={PAIRED_CONV_KERNEL}: 2..64"
