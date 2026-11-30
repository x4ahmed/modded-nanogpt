# PR #414 on one RTX 5090 (branch pr-baseline)

Base: upstream PR #414 head `5df6c16` (atveit, Stage-3 Taper sampled lm_head dW + fused SSMax; stacked on #406
`e233546` -> #404 -> #397 -> #396 -> #393; all on record #92 `4ea6b93`). Fetched with
`git fetch https://github.com/KellerJordan/modded-nanogpt pull/414/head:pr414-upstream`.
Port: the rtx-local-v2 layer of the frozen `baseline` (5be1ba0) applied on top (`track_1_short/portable/`,
`train_gpt_rtx.py`, `run_rtx.sh`, tests), plus what #414 needs from a one-process trainer. Recipe otherwise #414's:
1049 steps (981 + 48 + 20), MoE on layers 1/3/5/6/8, CPLM, normalized n-gram hashes, SSMax, EXACT_LEVERS all on.

## What one RTX 5090 (SM120) changes
Carried over from the record #92 port: 8 ranks -> K sequential 16384-token microbatches (fp32 gradient sums / 8);
FA3 -> FlexAttention with prebuilt masks (pinned tiles); n-gram table whole on the GPU at 1/32 rows; dense row Adam;
no CUDA graphs; fused-MLP 128x128 tiles with pointer stores (f466280); eval CE slabs of 4096 rows; validation in
65536-token forwards.

New for #414:
- Gluon G3 kernels (dense MLP, grouped MoE) are Hopper wgmma code: their own start-up check falls back to the
  record's Triton kernels (printed on the `[kernels]` line). The grouped MoE Triton kernels fit SM120 by their own
  stage retry; `anvil_opt.py`'s gram / polynomial / tall-step kernels (H100 tiles) now step their pipeline depth
  down on an OutOfResources the same way (arithmetic unchanged).
- NVRTC CE kernels (CPLM plain and LUT): compiled for compute_90 PTX as before (JIT to SM120). Plain kernel shared
  memory unchanged (704 B headroom at 50304); LUT kernels 66.6 KB. The start-up LUT == plain byte checks run here too.
- In-place bank gradients: the experts' backward writes `moe_bank_grad` (and, with the bankinplace lever, the dense
  MLPs `mlp_bank_grad`), overwriting every backward; `portable/grads.py` folds them into fp32 accumulators per
  microbatch like any `.grad`.
- Experts' fp8 publication: the optimizer's `moe_publish` quantizes the whole bank (one owner) and runs the one-rank
  fp8 gather; the column-major cache is rebuilt after the step (record order: attention, experts, MLP).
- Sampled lm_head dW (#371/#382, #414's Stage-3 Taper): the record decides by rows per rank (>= 32768). The port's
  microbatches are 16384 rows, so the decision follows the record's rows per rank on the step (`sampled_head.STEP_ROWS`
  = stage batch / 8), read in the CE forwards (compiled graphs specialize on it): sampled on stages 1, 2, 3, dense on
  0 and 4, as on 8xH100. Per microbatch: 1 row in 4, counter advanced per call.
- Truncated attention backward (#404, stages 1-2, short layers 384->256 and 640->384 tokens): FlexAttention's backward
  rebuilds P from the forward's LSE under mask_mod, so the short masks read their window from a device scalar that the
  trainer narrows between forward and backward (`portable/attention.py` ShortWindow). CPU test: equals an fp64
  reference of FA3's truncated estimator to 1e-9. At start-up the trainer checks the same on the GPU with compiled
  FlexAttention (`check_truncated_backward`), so a backward that ignored the narrowed window fails loudly.
- Canonical mask (#404): posix_spawn builder and chunked upload between steps, as in the record.
- n-gram Adam: the record's merge + Adam kernel (`merge_adam_rows_`) over every row, each its own entry.

## Known deviations from 8xH100 #414 (both arms of a pair share them)
- MoE load-balancing loss is computed per 16384-token microbatch (the record: per rank, 16384-49152 tokens).
- Microbatch slicing, n-gram table size, validation packing: as in the record #92 port.
- The first shard is read before the clock (the record streams it from the clock start); the final validation batches
  are read on the clock (the record prefetches them mid-run). Both are timing-only.
- Untested on a GPU so far: every kernel fit above, `torch._grouped_mm` (bf16 MoE validation) on SM120, peak memory
  (MoE adds ~1.3 GB of state) against the 1.5 GiB headroom gate.
