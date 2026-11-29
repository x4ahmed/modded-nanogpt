# Per-group residual decay (Phase 3, idea P1)

Branch: `experiment/resid-groups`, directly from frozen `baseline` (`5be1ba0`); code `5b07221` (later commits are
docs only). Inspired by mHC (arXiv 2512.24880) and Frac-Connections (arXiv 2503.14125). User approved 2026-11-27.

Status (2026-11-29): Step L done (seeds 1000-1002, re-registered rule). Mean paired loss change -0.41
+/- 1.36 mnat SD (SE 0.78), which misses the -0.7 mnat Go line, so the rule says Kill; Step T (fused
backward) is not triggered. Time +1.00% +/- 0.37% SD. The seed-999 pilot (-1.40 mnat / +1.10%) stays
outside the decision. Closing the idea or running a follow-up is the user's decision.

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

## Re-registration (2026-11-28, user-approved)

After the researcher's review of the lambdas and step times: the +1.1% is the grouped backward (per-group
reductions cannot join the fused row reduction), which is fixable, so loss and time are tested apart.

- Step L (loss only, current code 5b07221): seeds 1000 1001 1002, label `resid-groups-12-loss`. Go if the
  mean paired loss delta <= -0.7 mnat; else Kill. Seed 999 is reported, not part of the decision.
- Step T (only after Go): fused masked-row backward behind `RTX_RESID_GROUPS_REDUCE=rows`, bench gate
  <= +0.08 ms/microbatch, then a seed-1003 pair: Go if time <= +0.4% and the 4-seed mean <= -0.7 mnat;
  Kill if time > +0.6%.

## Step L (2026-11-28 to 2026-11-29)

Pair command for the registered label and knob (the seeds ran in more than one session; for one seed
use `--seeds <seed>`):

```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git fetch origin && git switch experiment/resid-groups && git pull --ff-only && (git show-ref --verify --quiet refs/heads/baseline || git branch baseline origin/baseline) && python -u tools/run_pair.py --seeds 1000 1001 1002 --label resid-groups-12-loss --candidate-env RTX_RESID_GROUPS=12 2>&1 | tee logs/pair-resid-groups-12-loss.console.txt
```

### Result (2026-11-29, seeds 1000-1002, code 5b07221; Sarmata RTX 5090)

Seed 1002 from the pasted `PAIR_COMPLETE` line (W&B `baseline-for-resid-groups-12-loss-1gpu-seed-1002`,
`resid-groups-12-loss-1gpu-seed-1002`). Seeds 1000 and 1001: only the deltas were passed on; their arm
losses, seconds and pair folders are not recorded yet (the label summary command below prints them).

| Seed | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| 1000 | not recorded | not recorded | +0.000977 | +0.569% |
| 1001 | not recorded | not recorded | -0.000483 | +1.223% |
| 1002 | 3.296487 / 829.254 | 3.294755 / 839.229 | -0.001732 | +9.975 s (+1.203%) |
| Mean +/- SD (n=3) | | | -0.000413 +/- 0.001356 (SE 0.000783) | +0.998% +/- 0.372% (SE 0.215%) |

- Rule: mean -0.41 mnat does not reach -0.7 mnat, so Step L says Kill and Step T is not triggered. t = -0.53
  (p = 0.65 two-sided against zero); 95% CI -3.8 to +3.0 mnat. The loss change is inside the noise.
- The spread between seeds (SD 1.36 mnat) is 2-3x the port's usual paired-delta SD (0.45-0.59 mnat): one seed
  is worse (+0.98), two are better. Adding the seed-999 pilot (outside the rule) gives -0.66 +/- 1.21 mnat
  (n=4, SE 0.61), still short of -0.7 and inside the noise.
- Time: +1.00% on every seed (0.57-1.22%), t = +4.65: a real cost of the current grouped backward, as
  found on seed 999. Price at 0.43% port time per mnat (step-cut control): 2.3 mnat, so at equal time the
  candidate is ~1.9 mnat worse.
- Compared with seed 999 (-1.40 mnat / +1.10%): the time cost repeats; the loss gain shrank to a third and
  is not separable from zero. Seed 1002's baseline ran 829 s against 861 s on seed 999 (session drift; the
  comparison stays inside each pair).

Label summary (any node with the checkout; prints the missing seed 1000/1001 rows):

```bash
cd ~/speed-run/modded-nanogpt && python3 - resid-groups-12-loss <<'PY'
import glob, json, statistics as st, sys
rows = []
for p in sorted(glob.glob('logs/pairs/*/seed-*.json')):
    r = json.load(open(p))
    if r.get('label') != sys.argv[1] or r.get('status') != 'complete':
        continue
    b, c = r['baseline'], r['candidate']
    rows.append((r['loss_delta'], r['time_change_percent']))
    print(f"{p.split('/')[-2]} seed {b['seed']} base {b['final_val_loss']:.6f} / {b['training_seconds']:.1f}s "
          f"cand {c['final_val_loss']:.6f} / {c['training_seconds']:.1f}s dloss {r['loss_delta']:+.6f} "
          f"dtime {r['time_change_percent']:+.3f}% commit {c['commit'][:7]}")
if len(rows) > 1:
    d, t = zip(*rows)
    print(f"n={len(rows)} dloss {st.mean(d):+.6f} +/- {st.stdev(d):.6f} SD  dtime {st.mean(t):+.3f} +/- {st.stdev(t):.3f}% SD")
PY
```

### Options the researcher named (2026-11-29; not chosen yet)

- More streams are unlikely to pay on top of this baseline: MUDD, the cache[7] lane and the skips already
  capture most of what multi-stream mixing gives.
- n=4 no-mixing ceiling probe: one seed-999 pair, loss only; Go at -7 mnat or better, Kill if worse than -3.
- Or move to copy-from-context output (like upstream #379) or optimizer ideas.
