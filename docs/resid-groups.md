# Per-group residual decay (Phase 3, idea P1)

Branch: `experiment/resid-groups`, directly from frozen `baseline` (`5be1ba0`); code `5b07221`, branch head
`73885d4`. Inspired by mHC (arXiv 2512.24880) and Frac-Connections (arXiv 2503.14125). User approved 2026-11-27.

Status (2026-11-28): one seed-999 pair done. Loss -0.0014 (better, inside the 0.002 bar), time +1.10%
(+9.4 s). It fails the pre-registered rule on both counts. Not yet read: the learned per-group lambdas
and the per-window step times. Whether to continue is the user's decision.

## Idea

The record scales the residual stream before each sublayer by one learned number per layer and sublayer
(`resid_lambdas`, shape [11, 2], init sqrt(1.1)). P1 splits it into G numbers, one per group of 768/G
channels, so different channel slices can keep memory over different depths (a cheap cousin of the
multi-stream mixing in mHC / Frac-Connections). Knob `RTX_RESID_GROUPS=G` (0 = off, the record's path).
G = 12: shape [11, 2, 12], 64 channels per group, every group starts at sqrt(1.1).

Implementation (`track_1_short/perf/residual_fusion.py`): new autograd Functions `_ScaleResidualGrouped`
and `_ScaleAddResidualGrouped`. Forward `x * r.repeat_interleave(64)`; backward forms the G group sums in
fp32. Unchanged: post_lambdas, the fp8 fold_p, MUDD mu, injections, optimizer config (Adam lr_mul 5,
wd 0). Proof line `RTX_RESID_GROUPS=12 resid_lambdas=(11,2,12)`; after the result line, off the clock,
`RESID_GROUPS layer=N attn=... mlp=...` (attn rows 6, 10 and mlp row 10 are unused and stay at init).
CPU: tests/test_resid_groups.py (18 tests), suite 52/52.

Researcher's estimate: ~0% time, loss 0 to -1.5 millinats (mnat; 1 mnat = 0.001 loss).

Pre-registered rule: Go (seeds 1000-1003) if loss delta < -0.002 AND |time change| <= 0.5%; otherwise Kill.

## Seed-999 pair (2026-11-27)

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/resid-groups && git pull --ff-only && (git show-ref --verify --quiet refs/heads/baseline || git branch baseline origin/baseline) && python -u tools/run_pair.py --seeds 999 --label resid-groups-12 --candidate-env RTX_RESID_GROUPS=12 2>&1 | tee logs/pair-resid-groups-12.console.txt
```

### Result (2026-11-27, seed 999, branch head 73885d4 / code 5b07221; Sarmata RTX 5090)

Folder `logs/pairs/20261127T225400Z/seed-999.json`; W&B `baseline-for-resid-groups-12-1gpu-seed-999`,
`resid-groups-12-1gpu-seed-999`. The pair completed, so the smoke gate passed and both arms ran the
full 1,194 updates.

| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| G = 12 | 3.295015 / 861.244 | 3.293613 / 870.675 | -0.001402 | +9.431 s (+1.095%) |

- Rule: loss -0.0014 is not below -0.002, and +1.10% time is over 0.5%. Fails on both counts.
- Loss noise: paired-delta SD on the port is 0.45 mnat (five-seed pairs, pooled) to 0.59 mnat (adding the
  three-seed 13,184 pairs); 20 earlier seed-999 baselines have SD 0.59 mnat (null pair SD ~0.84 mnat).
  So -1.40 mnat is 1.7-3.1 SD below zero on one seed: suggestive, not proven. This baseline (3.295015)
  sits at the seed-999 mean (3.295098); the candidate is the lowest seed-999 loss on record (old min 3.294017).
- Time noise: pair time-change SDs were 0.16-0.39%, so +1.10% is 3-7 SD: most likely real. The researcher
  predicted ~0%, so the cost is probably the implementation, not the idea (unchecked).
- Price: the step-cut control (1,168 updates: +0.0043 / -1.85%) gives 0.43% time per mnat (0.429 and 0.428
  per seed). +1.095% is worth 2.55 mnat, so at equal time the candidate is ~1.15 mnat worse. Break-even
  time cost for a -1.40 mnat gain: ~0.60% (~5.2 s).
- Earlier rows: the best paired loss change of any architecture idea so far (Q/K whitening -0.0010 /
  +0.1%, layer smear -0.0009 / +4%); the vocab 13,184 setting reached -0.00119 mean on three seeds, also
  inside noise.

### Where the +9.4 s may come from (for the engineer; not checked)

1. The grouped backward reduces each row in 64-channel slices ([rows, G]), then transposes and
   concatenates with p's row sums. Inductor may no longer fuse it into the pass that forms `r * grad`,
   the fusion record #360 added; an extra read of grad and x per residual site would cost time.
2. `repeat_interleave` of r, once in the forward and twice in the backward: an index/gather op or an extra
   small kernel per site. A broadcast view (`x.unflatten(-1, (G, 64)) * r[:, None]`) avoids it.
3. The fp32 [G+1, rows] intermediate from `torch.cat` (vs [2, rows] in the scalar path) and a second reduction.
4. A [768] vector scale may stop the residual op fusing with its neighbours (rms_norm), or cause graph
   breaks / recompiles (TORCH_LOGS=graph_breaks,recompiles would show them).
5. Session noise: per-window step times tell a uniform overhead (implementation) from one slow window
   (interference).

Free first check, on any node with the checkout: per-window step times, proof line and learned lambdas.

```bash
cd ~/speed-run/modded-nanogpt && python3 - logs/pairs/20261127T225400Z/seed-999.json <<'PY'
import json, re, sys
r = json.load(open(sys.argv[1]))
print('status', r['status'], 'commits', r['baseline']['commit'][:7], r['candidate']['commit'][:7])
logs = {k: open(r[k]['console_log']).read() for k in ('baseline', 'candidate')}
for k, t in logs.items():
    print(k, 'step-0 val', re.findall(r'step:0/\d+ val_loss:([\d.]+)', t)[:1],
          'proof line', 'RTX_RESID_GROUPS=12 resid_lambdas=(11,2,12)' in t)
pat = r'step:(\d+)/\d+ train_loss_per_token:[\d.]+ train_time:(\d+)ms'
b, c = ({int(s): float(ms) for s, ms in re.findall(pat, logs[k])} for k in ('baseline', 'candidate'))
prev, pb, pc = 0, 0.0, 0.0
for s in sorted(set(b) & set(c)):
    db, dc = b[s] - pb, c[s] - pc
    print(f'steps {prev:4d}-{s:4d}: base {db/(s-prev):7.1f} ms/step  cand {dc/(s-prev):7.1f}  diff {(dc-db)/1000:+6.2f} s')
    prev, pb, pc = s, b[s], c[s]
print('\n'.join(l for l in logs['candidate'].splitlines() if 'RESID_GROUPS layer=' in l))
PY
```
