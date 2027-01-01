# Adaptive continuation weight per document (#464 port)

Branch `experiment/adapt-cont-464` from `experiment/multirate-461` c374595 (the #464 port; local baseline 3.298781 ±
0.000937, 835.2 s, seeds 1400-1404). Knob `RTX_ADAPT_CONT=1` (off = the #464 port). Idea 2 of the idea review of
2027-01-01. Code: `track_1_short/portable/adapt_cont.py`, used in `perf/kernels/cplm.py` (validation branch of
`cplm_loss`), `model/gpt.py` (diagnostic buffer), `train_gpt_rtx.py` (proof and diagnostic lines). Status: **built,
CPU-tested, not yet run on a GPU.**

## What changes

#461 mixes the document-local continuation into the validation distribution with a fixed weight,
`w = 0.5 (best / 16)^2.5` (best = longest suffix match, up to 16 tokens). With the knob the validation runs K experts
`w_k = min(c_k w, 0.95)` and predicts with their Bayesian mixture inside each document: expert k's posterior at token
i is its prior times the probability it gave every earlier target of the same document. Causal (token i reads targets
t < i only), no parameters, no training change, validation forwards off the clock: zero time cost.

| Choice | Value | Source |
|---|---|---|
| Experts | c = 0, 0.5, 1, 1.5, 2 times #461's weight (`RTX_ADAPT_SCALES`) | own adaptation |
| Cap | w_k ≤ 0.95 | own adaptation |
| Prior | 0.5 on c = 1 (the record's formula), the rest split evenly (`RTX_ADAPT_PRIOR`) | own adaptation |
| Memory | full Bayes per document, restarted at each document start of a validation forward | own adaptation |

Per document the mixture's total loss is at most the best expert's plus -log prior (0.69 nats for c = 1, 2.08 for
the others, spread over the document's tokens); the experts agree wherever there is no match (w = 0), so those tokens
cost nothing. Short documents pay most of that bound; long repetitive ones gain most.

## Pre-registration (before any run)

Measured exactly inside the run: `ADAPT_CONT_DIAG` gives the record's NLL (`nll_base`) and the mixture's (`nll_mix`)
on the same model and tokens (`gain_mnat`), plus every expert's mean NLL and mean posterior weight. Priced at 93 ms per
mnat (#461), no time cost.

- **GO** (check on 8xH100 next to a PR): gain ≥ 3.2 mnat (≥ 0.3 s on its own).
- **Small** (free add-on for a later PR): 1 ≤ gain < 3.2 mnat.
- **Close**: gain < 1 mnat.
- Read too: if one fixed expert (c ≠ 1) beats the mixture, the fixed formula is mistuned; a new constant must then be
  chosen on training data, not from this validation number.
- Control: the paired off run (same seed) should be about `gain` above the on run, within ~1 mnat, same time within
  drift.

## Commands (RTX 5090)

Setup once (login node):

```bash
cd ~/speed-run/modded-nanogpt && git fetch -q origin && git worktree add ../modded-nanogpt-adapt-cont-464 experiment/adapt-cont-464 && mkdir -p ../modded-nanogpt-adapt-cont-464/logs
```

In a GPU shell (`srun --gres=gpu:rtx5090:1 --time=04:00:00 --pty bash`, inside tmux):

```bash
. ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt-adapt-cont-464 && export DATA_PATH=$HOME/speed-run/modded-nanogpt
bash tools/smoke_adapt_cont_464.sh
RTX_LABEL=adapt-off RTX_SEEDS=1400 bash run_rtx.sh; RTX_ADAPT_CONT=1 RTX_LABEL=adapt-on RTX_SEEDS=1400 bash run_rtx.sh; grep -h "^SCREEN_RESULT\|ADAPT_CONT_DIAG" logs/rtx461-adapt-*/console.txt
```
