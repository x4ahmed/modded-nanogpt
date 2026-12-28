# Chorus n-gram value read on #422: 8xH100 test kit

Not a record write-up yet: the node kit for a same-node, three-arm test of this branch (`experiment/chorus-h100`)
against PR #422 (`fc772cf`, 27.837 s, val 3.277981 +/- 0.001874, n=16).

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
- `node.sh smoke | pool <seeds> | stats`: stack check (torch 2.10.0+cu128, Triton 3.6.0 with Gluon, tiktoken,
  cuBLASLt 12, 8x H100, driver >= 580), data, offline FA3 cache, then `gpu_check.py` + one fp8 run (seed 0), or the
  pool and its statistics.
- `run_pool.sh <seeds> [first]`: for each seed, #422 (from `../modded-nanogpt-record-422` at `fc772cf`), CHORUS=proj
  and CHORUS=fp8, all with that TRAIN_SEED, in rotating order; logs land in `baseline_422/`, `proj/`, `fp8/`.
  Planned: 8 seeds (24 runs). `POOL_DRY_RUN=1` prints the legs only.
- `pool_statistics.py`: every log counts; checks the proof lines (`CHORUS mode=<arm> layers=2,8 heads=6
  params=884880` and `CHORUS_CHECK learned=1 ...`); per arm rule 2 (one-sided p < 0.01 under 3.28); per candidate the
  paired-by-seed loss (mnat) and time change against #422 and the net value at 120/164/250 ms per mnat; fp8 vs proj.
- `gpu_check.py`: on every GPU, `torch._scaled_mm` against the same quantization in fp32, and the fp8 read against the
  bf16 read, forward and both gradients, at one rank's shapes.
