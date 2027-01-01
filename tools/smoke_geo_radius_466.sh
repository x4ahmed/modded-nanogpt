#!/usr/bin/env bash
# Smoke checks of Geo's asymmetric radial gains on the #466 port (branch experiment/geo-radius-466,
# docs/geo-radius-466.md), inside a one-RTX-5090 allocation:   bash tools/smoke_geo_radius_466.sh
# 1. tests/check_geo.py: #466's Geo kernels against the fp64 reference on this card.
# 2. tests/check_rtx5090.py with the knob off (the #466 port: GEO run line, no GEO_RADIUS line), then
#    --env RTX_GEO_RADIUS=balanced and =reverse (their GEO_RADIUS line and step-64 gains): warmup, 2 updates, validation.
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

echo "SMOKE geo kernels"
log=logs/smoke-geo-kernels.txt
python tests/check_geo.py > "$log" 2>&1
grep -E "GEO_CHECK|Error|error:" "$log" | cut -c1-240
grep -q "GEO_CHECK status=pass" "$log" && mark kernels 1 || mark kernels 0

declare -A step64=([off]="[0.25, 0.7, 0.25, 0.7]" [balanced]="[0.1875, 0.7, 0.375, 0.7]" [reverse]="[0.3125, 0.7, 0.125, 0.7]")
for name in off balanced reverse; do
    log="logs/smoke-geo-radius-$name.txt"
    if [[ $name == off ]]; then args=(); else args=(--env "RTX_GEO_RADIUS=$name"); fi
    echo "SMOKE check $name"
    python tests/check_rtx5090.py "${args[@]}" > "$log" 2>&1
    grep -E "RTX5090_CHECK|^GEO|Error|error:" "$log" | cut -c1-300
    ok=1
    grep -q "RTX5090_CHECK status=pass" "$log" || ok=0
    grep -qF "step 64 ${step64[$name]} " "$log" || { echo "SMOKE $name: wrong or missing GEO run line"; ok=0; }
    grep -q "steps 1463$" "$log" || { echo "SMOKE $name: not the 1,463-step schedule"; ok=0; }
    if [[ $name == off ]]; then
        grep -q "^GEO_RADIUS " "$log" && { echo "SMOKE off: the knob was on"; ok=0; }
    else
        grep -q "^GEO_RADIUS run $name " "$log" || { echo "SMOKE $name: no GEO_RADIUS proof line"; ok=0; }
    fi
    mark "$name" "$ok"
done

echo "SMOKE_SUMMARY all=$all ${summary[*]} (logs: $here/logs/smoke-geo-*.txt)"
