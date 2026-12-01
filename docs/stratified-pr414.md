# PR #403 (stratified sampled softmax) on the PR #414 port (branch pr-vocab-prune)

**Status (2026-12-01):** seed-999 pair done: +0.381 mnat / -4.314 s (-0.607%). Gray zone of the pre-registration (go needs time <= -0.7%, kill is time worse than -0.5%); the loss is noise-level. Only ~43% of the forecast -10 s showed up. Pending: the per-window time breakdown of the two logs (below), then the user decides on seeds 1000-1003.

Base: `pr-baseline` (PR #414 on one RTX 5090, docs/pr414-port.md). Knob: `RTX_STRATIFIED_SOFTMAX` = 0 (default,
#414's own candidate sets, same computation as pr-baseline) | 1 (this idea). Code: `track_1_short/portable/
stratified_softmax.py` (host builder, PR #403's plus `<copy>`), `portable/stratified_ce.py` (weighted CPLM CE),
wiring in `portable/sampled.py`, `perf/kernels/cplm.py` (one dispatch), `train_gpt_rtx.py`.

## Mapping (#92 -> #414)
| | #403 on #92 | here, on #414 |
|---|---|---|
| widest sampled stage (record P = 24576) | steps 965-1106 (142) | steps 845-969 (125), stage 2's last third |
| rows per rank on those steps | 49152 = 3 chunks of 16384 | same; the port's 24 microbatches = 8 virtual ranks x 3 |
| set per chunk | 8192 = 6144 exact + 2048 tail x (rest/2048) | same; `<copy>` forced into the exact part |
| exact fill | most frequent targets seen by this rank | same, per virtual rank (own counts, own tail RNG seeded by rank) |
| CE kernel | #92 CE + column log weights | #414 plain CPLM CE + the same column log weights |

Each virtual rank builds its 3 chunks in one call from its 3 microbatches' targets (lazily, at its first microbatch)
and counts them after the build; every sampled step is counted, as in #403. A microbatch is one chunk, so the loss
needs no chunking. Start-up GPU check: weights 0 == #414's plain CPLM kernel byte for byte; a weighted tail matches an
fp64 reference.

## Overlap with #414 and how it is resolved
- Sampled lm_head dW (#371/#382, kept by #414 on these steps: 49152 rows per rank >= 32768). Both cut lm_head work on
  the same steps: #403 cuts the columns of every lm_head GEMM and the CE kernel 3x, the sampled dW cuts the rows of the
  dW GEMM 4x. They compose (column sampling of the normalizer, row sampling of the dW's positive part; both unbiased;
  the target, `<copy>` and negative parts stay exact). Kept both: the dW decision is the step's (record rows per rank),
  not #403's 16384-row chunk's, which would have switched #414's sampled dW off on these steps. The overlap means
  #403's saving on the dW GEMM is smaller than on #92.
- CPLM `<copy>` gate: must be a column of every set (its logit is the mixture's alpha). Forced into the exact part at
  weight 1, so the mixture's closed forms read only exact columns.
- LUT CE kernels (#397): their 256-entry tables are per e4m3 byte and cannot carry a per-column weight, so these steps
  run #414's plain CPLM kernel (8192 wide) with the weights; #414's other steps keep the LUT kernels.

## Run
`run_pair.py --candidate-env RTX_STRATIFIED_SOFTMAX=1` pairs pr-baseline (4059ed7) with this branch, 1049 updates.
Proof lines: `STRATIFIED_SOFTMAX on: steps 845-969 (125) ...`, `STRATIFIED_SOFTMAX warmup served=8 ...`,
`STRATIFIED_SOFTMAX run served=3000 ...` (125 steps x 24 microbatches).

## Seed-999 pair (2026-12-01)
Question: does #403's stratified tail still save time on #414 at matched loss? Pre-registered (researcher, before the
result): time -10 s (-6 to -13), about -1.4% (-0.8 to -1.8%), each stratified step ~80-90 ms faster; loss +0.9 mnat
(single seed -0.3 to +2.0). Seed 999 go (expand to 1000-1003): dloss <= +2.0 mnat AND time <= -0.7%. Kill: time worse
than -0.5% or dloss > +2.0 mnat. Five-seed bar: mean dloss <= +2 mnat and <= 1.2 mnat per 1% time saved.
Command (label and knob as in the pair output):
```bash
source ~/venvs/nanogpt/bin/activate && cd ~/speed-run/modded-nanogpt && git switch pr-vocab-prune && python -u tools/run_pair.py --seeds 999 --label pr414-stratified --candidate-env RTX_STRATIFIED_SOFTMAX=1
```

### Result (2026-12-01, seed 999, baseline pr-baseline 4059ed7, candidate c7d646d)
| Run | Baseline loss / s | Candidate loss / s | Loss delta | Time delta |
| --- | --- | --- | --- | --- |
| RTX_STRATIFIED_SOFTMAX=1, seed 999 | 3.297411 / 711.015 | 3.297792 / 706.701 | +0.000381 | -4.314 s (-0.607%) |

Cluster: `logs/pairs/20261201T094857Z/seed-999.json`; W&B baseline-for-pr414-stratified-1gpu-seed-999,
pr414-stratified-1gpu-seed-999. Baseline arm: no torch fallback in use (lrs_torch=[] mm_cublas=[]).
- Gray zone: the loss passes (+0.38 mnat, inside same-seed noise ~1 mnat, n=1); the time is between the go line (-0.7%)
  and the kill line (-0.5%). Neither rule fires.
- Short of the forecast: -4.3 s vs -10 s (-0.61% vs -1.4%). Spread over the 125 stratified steps that is 34.5 ms per
  step, against 80-90 ms modelled; 5.7 s is missing.
- Price: 0.63 mnat per 1% saved on this seed (bar 1.2). At the forecast loss (+0.9 mnat) the saving would have to be
  >= 0.75% to pass. On #92 (965-1106, five seeds) #403 gave +1.00 mnat / -2.12%; here the saving is ~3.5x smaller.
- 8xH100 guess by the one transfer point (0.62): ~-0.38%, ~-0.11 s on #414's 29.858 s; #414's loss margin under 3.28 is
  only ~1.3 mnat.
- STRATIFIED_SOFTMAX proof lines (on / warmup served=8 / run served=3000) not yet pasted.

### Window breakdown (pending)
Per-step time before / in / after steps 845-969 for both arms, recompile and torch._dynamo lines, and the
STRATIFIED_SOFTMAX lines. Prints are every 25 steps, so the window is read as 850-949 (all stratified) plus two edge
blocks. Recompiles are logged only when the recompile limit is hit (no TORCH_LOGS), so a timing spike outside the window
is the stronger signal. Runs on any node with the checkout (antemurale or tujestpolin):
```bash
cd ~/speed-run/modded-nanogpt && python3 - logs/pairs/20261201T094857Z/seed-999.json <<'PY'
import json, re, sys
r = json.load(open(sys.argv[1]))
step_re = re.compile(r"^step:(\d+)/\d+ (?:train_loss_per_token|val_loss):\S+ train_time:(\d+)ms")
flag_re = re.compile(r"recompil|dynamo|graph.?break|cache_size_limit|recompile_limit|UserWarning|inductor", re.I)
arms = {}
for arm in ("baseline", "candidate"):
    a = r[arm]
    lines = open(a["console_log"], errors="replace").read().splitlines()
    t = {}
    for line in lines:
        m = step_re.match(line)
        if m:
            t[int(m.group(1))] = int(m.group(2))
    fin = [int(x) for l in lines for x in re.findall(r"final_val_loss=\S+ training_time_ms=(\d+)", l)]
    end = max(t)
    if fin:
        t[end] = fin[-1]
    arms[arm] = (t, lines)
    print(f"{arm}: {a['console_log']} commit {a['commit'][:7]} loss {a['final_val_loss']:.6f} "
          f"time {a['training_seconds']:.3f} s, last step {end}, {len(t)} timing points")
tb, tc = arms["baseline"][0], arms["candidate"][0]
end = max(tb)
assert end == max(tc), "arms ended at different steps"
print("\nWindows (prints every 25 steps; stratified steps are 845-969). ms = on-clock time; d = candidate - baseline")
rows = [("on clock before step 0", None, 0), ("steps 0-824 (none)", 0, 825), ("steps 825-849 (5 stratified)", 825, 850),
        ("steps 850-949 (all 100 stratified)", 850, 950), ("steps 950-974 (20 stratified)", 950, 975),
        (f"steps 975-{end - 1} + final (none)", 975, end)]
total = 0
for name, a, b in rows:
    if a is None:
        xb, xc, n = tb[b], tc[b], 1
    else:
        xb, xc, n = tb[b] - tb[a], tc[b] - tc[a], b - a
    total += xc - xb
    print(f"  {name:38s} base {xb:9d} ms ({xb / n:7.2f}/step)  cand {xc:9d} ms ({xc / n:7.2f}/step)  "
          f"d {xc - xb:+7d} ms ({(xc - xb) / n:+7.2f} ms/step)")
print(f"  {'sum of d (= total)':38s} {total:+d} ms; in-window estimate 845-969 = 850-949 rate x 125 = "
      f"{(tc[950] - tc[850] - tb[950] + tb[850]) / 100 * 125:+.0f} ms")
print("\n25-step blocks with |d| >= 75 ms, or touching 825-975:")
pts = sorted(set(tb) & set(tc))
for a, b in zip(pts, pts[1:]):
    d = (tc[b] - tc[a]) - (tb[b] - tb[a])
    if abs(d) >= 75 or (b > 825 and a < 975):
        print(f"  {a:4d}-{b - 1:4d}  base {(tb[b] - tb[a]) / (b - a):7.2f}  cand {(tc[b] - tc[a]) / (b - a):7.2f} ms/step  d {d:+6d} ms")
for arm, (t, lines) in arms.items():
    hits = [l for l in lines if flag_re.search(l)]
    print(f"\n{arm}: {len(hits)} recompile / dynamo / warning lines" + (" (first 15):" if hits else ""))
    for l in hits[:15]:
        print("   ", l[:220])
    for l in lines:
        if "STRATIFIED_SOFTMAX" in l:
            print("   ", l[:220])
print("\nExpected candidate: 'STRATIFIED_SOFTMAX on: steps 845-969 (125)', warmup served=8, run served=3000.")
PY
```
