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

## Command (Sarmata 5090, inside the allocation, in tmux)
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch analysis/attn-diag && git pull --ff-only
RUN=logs/snapshots/41067c14-d23b-4fe5-b0f3-eab63419b1fc
ls -la "$RUN"/final.snap
python -u tools/attn_diagnostic.py "$RUN" 2>&1 | tee logs/attn-diag-seed-999.console.txt
grep -E "ATTNDIAG (start|ref|check|status)" logs/attn-diag-seed-999.console.txt
cat logs/attn-diag/41067c14-d23b-4fe5-b0f3-eab63419b1fc/summary.md
```
Defaults: 4 batches x 4096 queries, final validation windows (from final.snap). `--ws-short/--ws-long` (tokens)
measure at other windows, e.g. the training end windows.

## Result
Not run yet.
