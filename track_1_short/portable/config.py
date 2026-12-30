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
"""
import os

PORTABLE = os.environ.get("PORTABLE") == "1"
# Chorus n-gram value read on attention layers 2 and 8 (portable/chorus.py); default off = the #422 port.
CHORUS_MODE = os.environ.get("RTX_CHORUS", "off")
if CHORUS_MODE not in ("off", "identity", "proj", "lowrank", "fp8", "stacked"):
    raise ValueError("RTX_CHORUS must be off, identity, proj, lowrank, fp8 or stacked")
CHORUS = PORTABLE and CHORUS_MODE != "off"
# Chorus speed variants (docs/chorus.md, "Speed variants"); the defaults are the runs so far. proj and fp8 only.
#   RTX_CHORUS_LAYERS  read layers: 2,8 (default), 2 or 8
#   RTX_CHORUS_NARROW  1: layer 8's read stays 64 wide per head (no pad); its aux_v is passed at that width
#   RTX_CHORUS_FUSED   1: one Triton kernel for aux_v = g_ve ve + g r and one for its backward (implies NARROW)
#   RTX_CHORUS_SCALE   dynamic (default) | static: fp8 only; the read's gradient in e4m3 at a fixed scale 2/448
#                      (#422's attention gradient scale 1/448 times the gate's bound 2), no amax pass
CHORUS_LAYERS = tuple(int(x) for x in os.environ.get("RTX_CHORUS_LAYERS", "2,8").split(","))
CHORUS_NARROW = os.environ.get("RTX_CHORUS_NARROW", "0") == "1"
CHORUS_FUSED = os.environ.get("RTX_CHORUS_FUSED", "0") == "1"
CHORUS_SCALE = os.environ.get("RTX_CHORUS_SCALE", "dynamic")
if CHORUS_LAYERS not in ((2, 8), (2,), (8,)):
    raise ValueError("RTX_CHORUS_LAYERS must be 2,8, 2 or 8")
if CHORUS_SCALE not in ("dynamic", "static"):
    raise ValueError("RTX_CHORUS_SCALE must be dynamic or static")
for _name, _value in (("RTX_CHORUS_NARROW", CHORUS_NARROW), ("RTX_CHORUS_FUSED", CHORUS_FUSED)):
    if os.environ.get(_name, "0") not in ("0", "1"):
        raise ValueError(f"{_name} must be 0 or 1")
if (CHORUS_LAYERS != (2, 8) or CHORUS_NARROW or CHORUS_FUSED) and CHORUS_MODE not in ("off", "proj", "fp8"):
    raise ValueError("RTX_CHORUS_LAYERS, _NARROW and _FUSED need RTX_CHORUS=proj or fp8")
if CHORUS_SCALE == "static" and CHORUS_MODE not in ("off", "fp8"):
    raise ValueError("RTX_CHORUS_SCALE=static needs RTX_CHORUS=fp8")
# Diagnostics for the #461 defaults (2026-12-30), off by default; they leave training's math unchanged:
#   RTX_CHORUS_PROBE     1: the real gradient range at the static scale, every 25 steps (RTX_CHORUS_PROBE lines;
#                        syncs the GPU there, so the run's time is not comparable)
#   RTX_CHORUS_VAL_BOTH  1: the final validation also with the read in bf16 (RTX_CHORUS_VAL line, off the clock);
#                        final_val_loss stays the fp8 read's
CHORUS_PROBE = os.environ.get("RTX_CHORUS_PROBE", "0") == "1"
CHORUS_VAL_BOTH = os.environ.get("RTX_CHORUS_VAL_BOTH", "0") == "1"
for _name in ("RTX_CHORUS_PROBE", "RTX_CHORUS_VAL_BOTH"):
    if os.environ.get(_name, "0") not in ("0", "1"):
        raise ValueError(f"{_name} must be 0 or 1")
if CHORUS_PROBE and not (CHORUS_MODE == "fp8" and CHORUS_SCALE == "static"):
    raise ValueError("RTX_CHORUS_PROBE needs RTX_CHORUS=fp8 RTX_CHORUS_SCALE=static")
if CHORUS_VAL_BOTH and not (CHORUS_MODE == "fp8" and CHORUS_NARROW and not CHORUS_FUSED):
    raise ValueError("RTX_CHORUS_VAL_BOTH needs RTX_CHORUS=fp8 RTX_CHORUS_NARROW=1 (not FUSED)")
# Kernel profile of steps start:end into RTX_PROFILE_OUT (portable/profile_window.py); short runs only, default off.
PROFILE_STEPS = os.environ.get("RTX_PROFILE_STEPS", "")
PROFILE_OUT = os.environ.get("RTX_PROFILE_OUT", "")

# The record's world: gradients are averaged over 8 ranks, so a step's summed microbatch gradients
# are scaled by 1/8, whatever the number of microbatches.
VIRTUAL_WORLD = 8

MICROBATCH_TOKENS = int(os.environ.get("RTX_MICROBATCH_TOKENS", "16384"))
NGRAM_DIVISOR = int(os.environ.get("RTX_NGRAM_DIVISOR", "32"))
VAL_SEQ_LEN = int(os.environ.get("RTX_VAL_SEQ_LEN", "262144"))
EVAL_CE_SLAB_ROWS = int(os.environ.get("RTX_EVAL_CE_SLAB_ROWS", "4096"))
WARMUP_MICROBATCHES = int(os.environ.get("RTX_WARMUP_MICROBATCHES", "2"))
MAX_STEPS = int(os.environ["RTX_MAX_STEPS"]) if os.environ.get("RTX_MAX_STEPS") else None

assert MICROBATCH_TOKENS % 2048 == 0, "microbatches are whole 2048-token units"
assert NGRAM_DIVISOR >= 1 and NGRAM_DIVISOR & (NGRAM_DIVISOR - 1) == 0 and NGRAM_DIVISOR <= 2048
assert VAL_SEQ_LEN % 128 == 0, "validation forwards are whole attention blocks"
assert EVAL_CE_SLAB_ROWS > 0 and WARMUP_MICROBATCHES >= 1
assert MAX_STEPS is None or MAX_STEPS >= 1
