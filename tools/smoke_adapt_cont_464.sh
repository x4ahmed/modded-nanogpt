#!/usr/bin/env bash
# Smoke checks of the adaptive continuation weight on the #464 port (branch experiment/adapt-cont-464,
# docs/adapt-cont-464.md), inside a one-RTX-5090 allocation:   bash tools/smoke_adapt_cont_464.sh
# 1. tests/check_rtx5090.py with the knob off (no proof line) and on: warmup, 2 updates, validation. The on check needs
#    its proof line and an ADAPT_CONT_DIAG line with tokens > 0, base_check < 1e-4 (the c = 1 expert is the
#    record's NLL) and matched > 0 (some rows have a continuation, so the experts differ).
# 2. RTX_PREFLIGHT=1 run_rtx.sh with the knob: memory at the real validation length (262,144 tokens).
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

for name in off on; do
    log="logs/smoke-adapt-$name.txt"
    if [[ $name == on ]]; then env_args=(--env RTX_ADAPT_CONT=1); else env_args=(); fi
    echo "SMOKE check $name"
    python tests/check_rtx5090.py "${env_args[@]}" > "$log" 2>&1
    grep -E "RTX5090_CHECK|ADAPT_CONT|Error|error:" "$log" | cut -c1-320
    ok=1
    grep -q "RTX5090_CHECK status=pass" "$log" || ok=0
    if [[ $name == off ]]; then
        grep -q "ADAPT_CONT run" "$log" && { echo "SMOKE off: the knob was on"; ok=0; }
    else
        grep -q "ADAPT_CONT run" "$log" || { echo "SMOKE on: no proof line"; ok=0; }
        diag=$(grep "ADAPT_CONT_DIAG" "$log" | tail -1)
        [[ -n $diag ]] || { echo "SMOKE on: no ADAPT_CONT_DIAG line"; ok=0; }
        if [[ -n $diag ]]; then
            python - "$diag" <<'PY' || ok=0
import re, sys
f = dict(re.findall(r"(\w+)=([-+0-9.e]+)", sys.argv[1]))
bad = []
if float(f["tokens"]) <= 0: bad.append("no tokens")
if float(f["base_check"]) >= 1e-4: bad.append("base_check >= 1e-4 (the c = 1 expert is not the record's NLL)")
if float(f["matched"]) <= 0: bad.append("matched = 0 (no continuation match: the experts never differ, nothing was tested)")
print("SMOKE on diag:", "ok" if not bad else "; ".join(bad))
sys.exit(1 if bad else 0)
PY
        fi
    fi
    mark "$name" "$ok"
done

echo "SMOKE preflight on (validation at 262,144 tokens)"
log=logs/smoke-adapt-preflight.txt
RTX_ADAPT_CONT=1 RTX_PREFLIGHT=1 RTX_LABEL=smoke-adapt-preflight bash run_rtx.sh > "$log" 2>&1
grep -E "ADAPT_CONT run|PREFLIGHT|headroom|Error|error:" "$log" | cut -c1-240
grep -q "PREFLIGHT PASS" "$log" && grep -q "ADAPT_CONT run" "$log" && mark preflight 1 || mark preflight 0

echo "SMOKE_SUMMARY all=$all ${summary[*]} (logs: $here/logs/smoke-adapt-*.txt)"
