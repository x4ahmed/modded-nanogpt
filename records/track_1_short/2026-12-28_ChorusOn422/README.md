# Chorus n-gram value read on #422: 8xH100 test kit

Not a record write-up yet: the node kit for two same-node pools of this branch (`experiment/chorus-h100`, fp8)
against PR #422 (`fc772cf`, 27.837 s, val 3.277981 +/- 0.001874, n=16), within a two-hour node budget.

## The change
#422 builds a hashed n-gram vector z per token (signed bigram + trigram rows, 768 wide) and adds it to the residual
stream. Chorus (arXiv 2611.23386, Eq. 4) also adds it, projected and gated per head, to the attention values of
layers 2 and 8, next to their value embeddings:

    v_h <- v_h + g_h (P_l z)_h,     g = 2 sigmoid(G_l [norm(h)[:6], z[:6]])

P_2 is [768, 768], P_8 [384, 768] (layer 8's values are 64 wide per head); P and G start at zero, so step 0 is
#422. 884,880 parameters, replicated Adam (G as #422's ve_gate_bank, P as MUDD's projections).
`CHORUS=fp8` (the branch default) runs the three GEMMs of P z in fp8 with per-tensor amax scales; `CHORUS=proj`
runs them in bf16; `CHORUS=off` is #422.

RTX 5090 port of #422 (five seeds each, paired): proj -3.90 +/- 0.81 mnat, fp8 -4.48 +/- 0.99 mnat, both lower on 5/5.
Profiled GPU work there: proj +0.711 ms, fp8 +0.558 ms per 16k-token microbatch (+1.8% / +1.4% of the run).

## Files
- `node.sh smoke | pool1 [seeds] | pool2 <scheduled> [runs] [first] | stats`: stack check (torch 2.10.0+cu128,
  Triton 3.6.0 with Gluon, tiktoken, cuBLASLt 12, 8x H100, driver >= 580), data, offline FA3 cache, then
  `gpu_check.py` + one fp8 run (seed 99, not in a pool), or a pool and the statistics.
- `run_pool.sh`:
  - `pool1 [4]`: per seed, #422 (from `../modded-nanogpt-record-422` at `fc772cf`) and CHORUS=fp8, both at 1049
    steps with that TRAIN_SEED, alternating order: 8 runs.
  - `pool2 <scheduled> [12] [first]`: CHORUS=fp8 with NUM_SCHEDULED_ITERATIONS=<scheduled> (#422: 981), seeds
    100+i, one #422 leg after every 2nd/6th/10th... cut run: 15 runs. Time left: rerun with first = runs done.
  - Logs land in `baseline_422/`, `fp8/`, `fp8_cut/`. `POOL_DRY_RUN=1` prints the legs only.
- `pool_statistics.py`: every log counts; checks the proof lines (`CHORUS mode=fp8 layers=2,8 heads=6
  params=884880` and `CHORUS_CHECK learned=1 ...`) and step counts; pool 1's paired gain and time cost; the
  pre-registered step cut for pool 2 (largest cut whose predicted mean stays one SE under the 12-run rule-2 bar, at
  120 ms per mnat); pool 2's rule 2 and its time against every #422 run (Welch).
- `gpu_check.py`: on every GPU, `torch._scaled_mm` against the same quantization in fp32, and the fp8 read against the
  bf16 read, forward and both gradients, at one rank's shapes.
- `stage_time.py [fp8|proj]` (`node.sh insights`): the arm's extra time against #422 per stage, paired by seed, and
  a fit into a cost per 16k tokens per rank and a cost per step; reads the logs only.
- `chorus_bench.py` (`node.sh insights`, pool stopped): the read alone on one GPU at the per-rank token counts, proj
  vs fp8, kernel and wall ms per call and the top kernels.
- `node.sh proj`: one CHORUS=proj run (seed 0, 1049 steps) into `proj/`, timed against pool 1's #422 seed 0.
