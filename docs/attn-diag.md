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

## Result
2026-12-04: final.snap of run 41067c14 no longer exists on the cluster (no final.snap anywhere under ~/speed-run).
New model: a seed-999 frozen-settings run from this worktree with RTX_SNAPSHOT_STEPS=1180 (smallest setting that
saves final.snap; step-1180 and final-preavg deleted right after), then the diagnostic on its final.snap. Not run yet.
