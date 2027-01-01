# Canonical copy mass (#464 port)

Branch `experiment/canon-copy-464` from `experiment/multirate-461` c374595 (the #464 port; local baseline 3.298781 ±
0.000937, 835.2 s, seeds 1400-1404). Knob `RTX_CANON_COPY=1` (off = the #464 port). Idea 3 of the idea review of
2027-01-01. Code: `track_1_short/portable/canon_copy.py` (math, references), `perf/kernels/cplm.py` (two eval-only
kernels, the renormalized validation NLL), `model/gpt.py` (diagnostic buffer), `train_gpt_rtx.py` (proof and
diagnostic lines). Status: **built, CPU-tested, not yet run on a GPU.**

## What changes

Record #350's canonical mask drops, at the final validation, every token GPT-2's tokenizer never emits after the
current token. The #464 trainer fills those LM logits with -60, but the copy pointer's mass on a dropped token and the
#461 continuation's mass stay on that impossible token (the code comment says so: "the pointer's mass on a dropped
token is not lost: it goes to that (impossible) token"). With the knob, every part loses its mass on dropped tokens and
the mixture is renormalized over the tokens that can occur:

    p'(y) = p(y) / (1 - lost),   lost = (1 - w) A d_lm + (1 - w) alpha d_ptr + w d_cont

- d_ptr: the pointer's attention mass on sources whose token is dropped after the query's token (a second pass of the
  validation pointer kernel with one more accumulator; it also recomputes p_copy, checked against the trainer's).
- d_cont: the share of the continuation's tied tokens that are dropped (the continuation kernel with one more counter;
  freq and weight stay bit-identical). Expected 0: the continuation proposes x[j] only after a match with x[j - 1] ==
  x[i], so the pair already occurred in the document and a correct mask never drops it. It is a mask check, not a gain.
  **The gain can only come from the pointer**, which copies any earlier token whatever preceded it.
- d_lm: the LM's own leftover mass on dropped tokens (~e^-60).
- A dropped target gets zero from every part; `dropped_targets` counts them and must be 0.

For a target that can occur this only raises p(y). Training and every earlier validation are untouched (only the final
validation has a mask), and the validation forwards are off the clock, so the time cost is zero.

## Pre-registration (before any run)

The gain is measured exactly inside the run: `CANON_COPY_DIAG` gives the base NLL and the new one on the same model
and the same tokens (`gain_mnat`), so training noise does not enter it. Priced at 93 ms per mnat (#461), no time cost.

- **GO** (check on 8xH100 next to a PR): gain ≥ 3.2 mnat (≥ 0.3 s on its own).
- **Small** (keep as a free add-on for a later PR, no pool of its own): 1 ≤ gain < 3.2 mnat.
- **Close**: gain < 1 mnat, or any dropped target (the mask would be wrong for real text). lost_cont > 0 means
  the same (the mask drops pairs the text contains): report it.
- Control: the paired off run (same seed, same session) should give a final loss about `gain` above the on run, within
  the port's same-seed rerun noise (~1 mnat), and the same time within drift.

## Commands (RTX 5090)

Setup once (login node):

```bash
cd ~/speed-run/modded-nanogpt && git fetch -q origin && git worktree add ../modded-nanogpt-canon-copy-464 experiment/canon-copy-464 && mkdir -p ../modded-nanogpt-canon-copy-464/logs
```

In a GPU shell (`srun --gres=gpu:rtx5090:1 --time=04:00:00 --pty bash`, inside tmux):

```bash
. ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt-canon-copy-464 && export DATA_PATH=$HOME/speed-run/modded-nanogpt
bash tools/smoke_canon_copy_464.sh
RTX_LABEL=canon-off RTX_SEEDS=1400 bash run_rtx.sh; RTX_CANON_COPY=1 RTX_LABEL=canon-on RTX_SEEDS=1400 bash run_rtx.sh; grep -h "^SCREEN_RESULT\|CANON_COPY_DIAG" logs/rtx461-canon-*/console.txt
```
