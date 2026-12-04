# Attention diagnostic (analysis/attn-diag)

Question (user, 2026-12-04): should the 7 attention layers use different mechanisms (score function, write
into the residual stream) by role? First measure what each layer and head actually does in a trained model.

Analysis only, no training and no experiment knob. Branch analysis/attn-diag from experiment/snapshot-vote
(42eaa2b), because it reads that branch's `final.snap` (seed-999 run 41067c14-d23b-4fe5-b0f3-eab63419b1fc)
with the same model code that wrote it (snapshot-vote's trainer = baseline with the knob off).

- `track_1_short/portable/attn_diag.py`: exact recompute of the record's masked attention for sampled
  queries (same document, causal, q - kv <= window; paired layers in doubled positions) and per-head sums.
- `tools/attn_diagnostic.py`: loads final.snap, runs `--batches` validation batches eager with FlexAttention
  compiled, captures q/k/v per attention layer, writes `ATTNDIAG` lines and logs/attn-diag/<run_id>/summary.{json,md}.
- Checks: eager vs compiled loss on the same batches (1 mnat), recomputed mask == BlockMask mask_mod,
  recomputed attention and per-head writes vs the kernel/module outputs (2% relative).
- Metrics per head: entropy (normalized), effective keys, top-1 weight, mean distance, mass by distance
  bucket (0, 1, 2-7, 8-63, 64-255, 256-1023, 1024+), sink, duplicate-token and induction mass (and x chance),
  paired cross-copy mass, gate and tanh(xsa) means, write RMS and share of the layer's write.
- CPU tests: tests/test_attn_diag.py (7; dense float64 reference with loops).

## Command (Sarmata 5090, own GPU allocation, in tmux)
Uses its own worktree, so a run going on in ~/speed-run/modded-nanogpt is not touched (no branch switch there).
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin
git worktree add ~/speed-run/modded-nanogpt-attn-diag origin/analysis/attn-diag
cd ~/speed-run/modded-nanogpt-attn-diag && ln -s ~/speed-run/modded-nanogpt/data/fineweb10B data/fineweb10B
RUN=~/speed-run/modded-nanogpt/logs/snapshots/41067c14-d23b-4fe5-b0f3-eab63419b1fc; ls -la "$RUN"/final.snap && nvidia-smi --query-gpu=index,memory.used --format=csv
mkdir -p logs && python -u tools/attn_diagnostic.py "$RUN" 2>&1 | tee logs/attn-diag-seed-999.console.txt
grep -E "ATTNDIAG (start|ref|check|status)" logs/attn-diag-seed-999.console.txt; cat logs/attn-diag/41067c14-d23b-4fe5-b0f3-eab63419b1fc/summary.md
```
Defaults: 4 batches x 4096 queries, final validation windows (from final.snap). `--ws-short/--ws-long` (tokens)
measure at other windows, e.g. the training end windows.

## Prior art (checked 2026-12-04; GitHub search API + web; upstream "attention" search read ~half of 114 hits)
- Upstream, per-layer attention variants already in the record: paired heads (#191), mixed q/k widths (#344, #360),
  learnable XSA per head (#264, #317), long vs short windows, layers 8/10 read cache[7] (#241), MUDD into V (#259).
- Upstream, score function: #409 Centered Mask-Aware SSMax (per-head log-visibility slope on the logits; open,
  -0.48 s on #360's base; inside #413/#414 = the frontier we port). No upstream PR on sigmoid/ReLU scores,
  differential attention, stick-breaking, linear attention, Mamba/DeltaNet or short convs replacing attention.
- Upstream, negatives: #393 removed the 3/10 output gate (val-neutral, faster) and reports MoE in attention and
  sigmoid gates worse; #166 found folding sa_lambda into W_O hurt; #49 GQA no net gain.
- Papers: hybrid stacks mix layer types (local/global 3:1-5:1 in Gemma-style models, SWAN, RATTENTION; linear +
  full in Kimi Linear; parallel attention + SSM heads in Hymba); gated attention (NeurIPS 2025) best of 30 variants;
  stick-breaking beats softmax at 1-3B; SSMax beats softmax on length; sigmoid attention worse as a dense LM;
  Canon layers / dynamic short convs help. None assigns different score functions per layer by measured role.

## Result (2026-12-04, Sarmata 5090)
Model: new seed-999 frozen-settings run 3fd92749-2bf0-405f-93ec-8ed90eed8125 (RTX_SNAPSHOT_STEPS=1180), final_val_loss
3.295058 (the old 41067c14 final.snap was gone). Diagnostic at the final validation windows (short 768, long 2560
tokens; paired layers 384 tokens), 4 batches x 4096 queries, seed 0. ALL CHECKS PASS: eager vs compiled loss 5.6e-4
(tol 1e-3), mask mismatches 0, attention rel err <= 1.8e-3, write rel err <= 5.4e-3. Full per-head table:
cluster logs/attn-diag/3fd92749-.../summary.md (pasted in the session 2026-12-04).

Per layer (mean over 6 heads; mass by token distance; ind = induction mass, x = times chance; write = RMS of the
head's write, not normalized by the residual):

| layer | kind | Hn | eff keys | mean dist | <8 | <64 | 256+ | sink | ind (x) | cross | write |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | short paired | 0.61 | 50 | 33 | 0.52 | 0.85 | 0.02 | 0.011 | 0.012 (1.1) | 0.53 | 1.3 |
| 1 | short, xsa | 0.64 | 47 | 102 | 0.39 | 0.66 | 0.14 | 0.040 | 0.014 (1.4) | - | 5.6 |
| 2 | short paired, ve | 0.55 | 34 | 28 | 0.59 | 0.88 | 0.02 | 0.016 | 0.013 (1.2) | 0.51 | 6.9 |
| 3 | long, xsa, gate | 0.59 | 45 | 228 | 0.34 | 0.58 | 0.22 | 0.031 | 0.118 (11.8) | - | 7.9 |
| 5 | short paired | 0.61 | 44 | 27 | 0.55 | 0.89 | 0.02 | 0.014 | 0.015 (1.4) | 0.55 | 10.1 |
| 8 | short, ve, in=cache7 | 0.66 | 49 | 87 | 0.34 | 0.68 | 0.11 | 0.034 | 0.015 (1.5) | - | 5.3 |
| 10 | long, ve, gate, in=cache7 | 0.81 | 136 | 321 | 0.07 | 0.36 | 0.32 | 0.060 | 0.067 (6.6) | - | 16.0 |

Roles: paired layers 0/2/5 are local (85-89% of mass within 64 tokens, ~2% beyond 256; previous-token heads 0.4-0.5
at L0 h4, L2 h0; about half the mass on the other copy). Layer 1: duplicate-token heads (h1 12x, h4 8x chance), XSA
near full (tanh 0.8-1.0 on 5 of 6 heads). Layer 3: the induction layer (heads 3/4 at 19x/31x chance, 0.19/0.31 mass).
Layer 8: mid-range, diffuse, no induction. Layer 10: the most diffuse (Hn 0.81, ~136 keys, top-1 ~0.1), a third of the
mass beyond 256, mild induction (7-9x on 4 heads), output gates ~1.7-2.3 (amplifying), largest writes. Sinks small
everywhere (1-6%). Limits: one model, validation windows (training ends at long 1664), write RMS not relative to the
residual stream.

