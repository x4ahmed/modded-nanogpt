#!/usr/bin/env bash
# Smoke checks of the canonical copy mass on the #464 port (branch experiment/canon-copy-464, docs/canon-copy-464.md),
# inside a one-RTX-5090 allocation:   bash tools/smoke_canon_copy_464.sh
# 1. tests/check_canon_copy.py: the two drop kernels against the trainer's kernels and the references.
# 2. tests/check_rtx5090.py with the knob off (no proof line) and on: warmup, 2 updates, the final validation with the
#    canonical mask. The on check needs its proof line and a CANON_COPY_DIAG line with dropped_targets=0,
#    ptr_check < 1e-4, gain_mnat >= 0 and lost_ptr > 0 (the mask reached the pointer: not a vacuous pass). lost_cont > 0
#    is printed as a warning (a correct mask never drops a pair the document already contains).
# 3. RTX_PREFLIGHT=1 run_rtx.sh with the knob: memory at the real validation length (262,144 tokens).
# Waits first until no train_gpt_rtx.py runs. Ends with SMOKE_SUMMARY; start the runs only if it says all=pass.
set -u
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here"
export DATA_PATH="${DATA_PATH:-$HOME/speed-run/modded-nanogpt}"
ls "$DATA_PATH"/data/fineweb10B/fineweb_val_*.bin >/dev/null 2>&1 || { echo "SMOKE stop: no data under $DATA_PATH"; exit 1; }
while pgrep -f train_gpt_rtx.py >/dev/null; do
    echo "SMOKE waiting for the running training to finish ($(date -u +%H:%M:%S) UTC)"; sleep 120
done
mkdir -p logs
echo "SMOKE start $(date -u +%FT%TZ) commit=$(git rev-parse --short HEAD)"
summary=() all=pass
mark() { if [[ $2 == 1 ]]; then summary+=("$1=pass"); else summary+=("$1=FAIL"); all=FAIL; fi; }

echo "SMOKE kernels"
log=logs/smoke-canon-kernels.txt
python tests/check_canon_copy.py > "$log" 2>&1
cat "$log" | cut -c1-240 | tail -5
grep -q "CANON_COPY_CHECK status=pass" "$log" && mark kernels 1 || mark kernels 0

for name in off on; do
    log="logs/smoke-canon-$name.txt"
    if [[ $name == on ]]; then env_args=(--env RTX_CANON_COPY=1); else env_args=(); fi
    echo "SMOKE check $name"
    python tests/check_rtx5090.py "${env_args[@]}" > "$log" 2>&1
    grep -E "RTX5090_CHECK|CANON_COPY|Error|error:" "$log" | cut -c1-300
    ok=1
    grep -q "RTX5090_CHECK status=pass" "$log" || ok=0
    if [[ $name == off ]]; then
        grep -q "CANON_COPY run" "$log" && { echo "SMOKE off: the knob was on"; ok=0; }
    else
        grep -q "CANON_COPY run" "$log" || { echo "SMOKE on: no proof line"; ok=0; }
        diag=$(grep "CANON_COPY_DIAG" "$log" | tail -1)
        [[ -n $diag ]] || { echo "SMOKE on: no CANON_COPY_DIAG line"; ok=0; }
        if [[ -n $diag ]]; then
            python - "$diag" <<'EOF' || ok=0
import re, sys
f = dict(re.findall(r"(\w+)=([-+0-9.e]+)", sys.argv[1]))
bad = []
if float(f["dropped_targets"]) != 0: bad.append("dropped_targets != 0 (the mask drops a real target)")
if float(f["ptr_check"]) >= 1e-4: bad.append("ptr_check >= 1e-4 (the drop kernel's pointer differs)")
if float(f["gain_mnat"]) < 0: bad.append("gain_mnat < 0")
if float(f["tokens"]) <= 0: bad.append("no tokens")
if float(f["lost_ptr"]) <= 0: bad.append("lost_ptr = 0 (the mask never reached the pointer: nothing was tested)")
if float(f["lost_cont"]) > 0: print("SMOKE on WARNING: lost_cont > 0: the mask drops pairs that occur in the text")
print("SMOKE on diag:", "ok" if not bad else "; ".join(bad))
sys.exit(1 if bad else 0)
EOF
        fi
    fi
    mark "$name" "$ok"
done

echo "SMOKE preflight on (validation at 262,144 tokens)"
log=logs/smoke-canon-preflight.txt
RTX_CANON_COPY=1 RTX_PREFLIGHT=1 RTX_LABEL=smoke-canon-preflight bash run_rtx.sh > "$log" 2>&1
grep -E "CANON_COPY run|PREFLIGHT|headroom|Error|error:" "$log" | cut -c1-240
grep -q "PREFLIGHT PASS" "$log" && grep -q "CANON_COPY run" "$log" && mark preflight 1 || mark preflight 0

echo "SMOKE_SUMMARY all=$all ${summary[*]} (logs: $here/logs/smoke-canon-*.txt)"
