# Chorus lean (layer 8) on #422: 8xH100 test kit

Not a record write-up yet: the node kit for two same-node pools of `experiment/chorus-h100` with `CHORUS=lean` (the
branch default) against PR #422 (`fc772cf`). It follows the 2026-12-28 kit (`../2026-12-28_ChorusOn422/`), whose
two-layer fp8 read gained -4.90 mnat on 8xH100 but cost +0.80 s, so no step cut paid.

## The change
#422 builds a hashed n-gram vector z per token (signed bigram + trigram rows, 768 wide) and adds it to the residual
stream. Chorus (arXiv 2611.23386, Eq. 4) also adds it, projected and gated per head, to the attention values of
layer 8, next to its value embedding:

    v_h <- v_h + g_h (P z)_h,     g = 2 sigmoid(G [norm(h)[:6], z[:6]]),     P [384, 768]

P and G start at zero, so step 0 is #422; 294,984 parameters, replicated Adam (G as #422's ve_gate_bank, P as MUDD's
projections). The three GEMMs of P z run in fp8; the read stays 64 wide per head (layer 8's values are 64 wide, so
no pad); the gradient is cast to e4m3 at the fixed scale 2/448 (#422's attention gradient scale 1/448 times the
gate's bound 2; an own choice), so there is no amax pass. `CHORUS=fp8` / `proj` are the two-layer reads,
`CHORUS=off` is #422.

RTX 5090 port of #422 (paired, seeds 999-1003): -2.85 +/- 0.37 mnat, lower on 5/5; GPU work +0.117 ms per 16k-token
microbatch (the two-layer fp8 read: +0.548). Estimated 8xH100 cost 0.13-0.23 s (fp8 measured 0.80 s); at 120 ms per
mnat the gain buys about 0.34 s.

## Files
- `node.sh smoke | pool1 [seeds] | pool2 <scheduled> [runs] [first] | stats | insights`: as in the 2026-12-28 kit
  (stack check, data, offline FA3 cache), then `gpu_check.py` + one lean run (seed 99, not in a pool), a pool and
  the statistics, or `stage_time.py lean`.
- `run_pool.sh`: `pool1 [4]` (#422 and CHORUS=lean per seed at 1049 steps, alternating: 8 runs) and
  `pool2 <scheduled> [12] [first]` (lean at the cut, seeds 100+i, one #422 leg per four cut runs: 15 runs). Logs
  land in `baseline_422/`, `lean/`, `lean_cut/`. `POOL_DRY_RUN=1` prints the legs only.
- `pool_statistics.py`: the 2026-12-28 rules unchanged (every log counts; proof lines `CHORUS mode=lean layers=8
  heads=6 params=294984` and `CHORUS_CHECK learned=1 mode=lean layers=8`; the pre-registered step cut at 120 ms
  per mnat under the 12-run rule-2 bar; pool 2's rule 2 and Welch time test).
- `gpu_check.py`: on every GPU, lean's layer-8 aux_v and all its gradients against the CPU emulation (2%) and the
  exact read (6% / 10%), and a zero P against #422's aux_v exactly.
- `stage_time.py [lean]`: lean's extra time per stage and the tokens/steps fit, from the logs.
