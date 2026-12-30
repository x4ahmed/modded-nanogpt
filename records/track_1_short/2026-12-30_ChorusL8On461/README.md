# Chorus n-gram value read, layer 8, on PR #461: 8xH100 pool kit

Not a record write-up yet: the node kit for two same-node pools of `experiment/chorus-461` (PR #461 `6a5a4e7` +
Chorus lean) against PR #461 itself (24.974 s, val 3.278169 +/- 0.001932, n=16), in #461's protocol.

## The change (36 lines in 5 files + track_1_short/chorus.py)
Layer 8's attention values get the hashed n-gram vector z (x0_bigram, 512 wide), projected and gated per head, next
to the value embedding (Chorus, arXiv 2611.23386, Eq. 4):

    v_h <- v_h + g_h (P z)_h,     g = 2 sigmoid(G [norm(h)[:6], z[:6]]),     P [4 heads x 64, 512]

P and G start at zero (step 0 = #461); 131,120 parameters, replicated Adam (G as ve_gate_bank, P as mudd_w1). The
three GEMMs of P z run in fp8 (`torch._scaled_mm`; z and P at their amax, the gradient in e4m3 at a fixed 2/448);
the read stays 64 wide per head (layer 8's values are 64 wide). `CHORUS=off` is #461. Evidence so far: RTX 5090 port
of #422, -2.85 +/- 0.37 mnat (5/5); 8xH100 on #422, pool 1 under way (one pair: -3.7 mnat, +0.24 s).

## Node (the user's SSH session; Docker)
```bash
cd ~ && git clone -b experiment/chorus-461 https://github.com/x4ahmed/modded-nanogpt.git chorus-461 && cd chorus-461
# only on a node without the modded-nanogpt image: sudo docker build -t modded-nanogpt .
sudo docker build -t chorus461 -f records/track_1_short/2026-12-30_ChorusL8On461/Dockerfile .
sudo docker run --rm --name chorus461 --gpus all --ipc=host --ulimit memlock=-1:-1 -v $(pwd)/..:/work -w /work/chorus-461 chorus461 bash records/track_1_short/2026-12-30_ChorusL8On461/node.sh poolA 2>&1 | tee poolA.log
```
The trees and blocks go to `~/chorus461/`, the attention kernel cache to `~/hf-cache/` (shared with earlier kits).
Then the `node.sh poolB <scheduled>` line pool A's statistics print (or NO CUT: stop). `node.sh stats` any time
(`sudo docker exec chorus461 bash records/track_1_short/2026-12-30_ChorusL8On461/node.sh stats` from a second shell).

## Files
- `Dockerfile`: QuACK 0.6.5, CUTLASS DSL 4.8.0 (torch held at 2.10.0+cu128), polar-switch `6f382f1e` in
  /opt/polar-switch (where #461's ozl_polar.py looks), scipy.
- `node.sh poolA | poolB <scheduled> | stats`: stack check, data, offline FA3 cache, the base/ (#461) and cand/
  (HEAD) trees from git, `gpu_check.py`, the pool, the statistics.
- `runner.py`: #461's runner adapted: ABBA blocks of 8 seeds per process (pool A 1400-1415, pool B 1416-1431), proof
  lines checked per block, finished blocks kept on a rerun, `runs.csv`.
- `pool_stats.py`: pool A's paired gain and cost and the pre-registered step cut (multiple of 4 steps, 0.18 mnat per
  step from #435, one SE under the 16-run rule-2 bar); pool B's rule 2 and time vs #461.
- `gpu_check.py`: on every GPU, the read and all gradients vs the CPU emulation (2%) and the exact read (6%/10%).
- `test_chorus.py`: the CPU tests (read, knob, hooks, kit).
