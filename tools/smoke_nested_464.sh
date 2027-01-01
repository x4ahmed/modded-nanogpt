#!/usr/bin/env bash
# Smoke checks of nested stage-2 sampling on the #464 port (branch experiment/nested-464, docs/nested-464.md),
# inside a one-RTX-5090 allocation:   bash tools/smoke_nested_464.sh
# 1. tests/check_rtx5090.py, knob off: the #464 port through the reworked CPLM kernel table; no NESTED line allowed.
# 2. tests/check_rtx5090.py --nested --nested-width W for W = 8192 and 12288 (the check wipes shell RTX_* variables, so
#    the knobs go in as flags): the host replay of steps 0-1253 on all 8 ranks (5,936 subsampled chunks), the W-wide
#    LUT kernel check, nested warmup steps 883 and 1253 with the device mapping checked, 2 updates, the final validation.
# Waits first until no train_gpt_rtx.py runs. Ends with SMOKE_SUMMARY; start the pool only if it says all=pass.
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

for name in off on8192 on12288; do
    log="logs/smoke-nested-$name.txt"
    width="${name#on}"
    if [[ $name == off ]]; then args=(); else args=(--nested --nested-width "$width"); fi
    echo "SMOKE check $name"
    python tests/check_rtx5090.py "${args[@]}" > "$log" 2>&1
    grep -E "RTX5090_CHECK|^NESTED|^CHECK nested|Error|error:" "$log" | cut -c1-300
    ok=1
    grep -q "RTX5090_CHECK status=pass" "$log" || ok=0
    if [[ $name == off ]]; then
        grep -q "^NESTED " "$log" && { echo "SMOKE off: nested sampling was on"; ok=0; }
    else
        grep -q "^NESTED run parent=14336 width=$width steps=883-1253 lut=pass$" "$log" || { echo "SMOKE $name: no proof line"; ok=0; }
        grep -q "^CHECK nested data chunks=5936 " "$log" || { echo "SMOKE $name: no host replay line"; ok=0; }
        grep -q "^NESTED warmup chunks=[1-9]" "$log" || { echo "SMOKE $name: warmup missed nested sampling"; ok=0; }
    fi
    mark "$name" "$ok"
done

echo "SMOKE_SUMMARY all=$all ${summary[*]} (logs: $here/logs/smoke-nested-*.txt)"
