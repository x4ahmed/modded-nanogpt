#!/usr/bin/env bash
# Smoke checks of MoD on the #464 port (branch experiment/mod-464, docs/mod-464.md), inside a one-RTX-5090 allocation:
#   bash tools/smoke_mod_464.sh
# 1-3. tests/check_rtx5090.py (all-transition warmup = every microbatch shape compiles and every routed MoE shape is
#      checked against its reference, one trial reset, 2 full updates, validation): MoD off, keep 0.5, keep 0.25
#      (layers 1-6, 8), and keep 0.25 on the alternating layers 2, 4, 6, 8.
#      A MoD check passes only with status=pass AND its proof line AND a MOD_DIAG line; the off check must have no
#      proof line (the knob must be off by default).
# 4.   RTX_PREFLIGHT=1 run_rtx.sh at keep 0.5 (the most kept rows): memory at the real validation length (262,144).
# Waits first until no train_gpt_rtx.py runs. Ends with SMOKE_SUMMARY; start the batch only if it says all=pass.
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
check() {  # check <name> <proof regex or "none"> <RTX_X=v...>
    local name=$1 proof=$2; shift 2
    local args=(); for kv in "$@"; do args+=(--env "$kv"); done
    local log="logs/smoke-mod-$name.txt"
    echo "SMOKE check $name: ${*:-(no knobs)}"
    python tests/check_rtx5090.py "${args[@]}" > "$log" 2>&1
    grep -E "RTX5090_CHECK|MOD run|MOD_DIAG|dot check portable|^Warmup steps|Error|error:" "$log" | cut -c1-240
    local ok=1
    grep -q "RTX5090_CHECK status=pass" "$log" || ok=0
    if [[ $proof == none ]]; then
        grep -q "MOD run" "$log" && { echo "SMOKE $name: MoD ran with the knob off"; ok=0; }
    else
        grep -qE "$proof" "$log" || { echo "SMOKE $name: proof line /$proof/ missing"; ok=0; }
        grep -q "MOD_DIAG layers=" "$log" || { echo "SMOKE $name: no MOD_DIAG line"; ok=0; }
    fi
    if (( ok )); then summary+=("$name=pass"); else summary+=("$name=FAIL"); all=FAIL; fi
}
check off none
check k50 "MOD run layers=1,2,3,4,5,6,8 keep=0.5 \(512 of every 1024 positions\)" RTX_MOD=1 RTX_MOD_KEEP=0.5
check k25 "MOD run layers=1,2,3,4,5,6,8 keep=0.25 \(256 of every 1024 positions\)" RTX_MOD=1 RTX_MOD_KEEP=0.25
check alt25 "MOD run layers=2,4,6,8 keep=0.25 \(256 of every 1024 positions\)" RTX_MOD=1 RTX_MOD_KEEP=0.25 RTX_MOD_LAYERS=2,4,6,8

echo "SMOKE preflight k50 (validation at 262,144 tokens)"
log="logs/smoke-mod-preflight-k50.txt"
RTX_MOD=1 RTX_MOD_KEEP=0.5 RTX_PREFLIGHT=1 RTX_LABEL=mod-preflight bash run_rtx.sh > "$log" 2>&1
grep -E "MOD run|PREFLIGHT|headroom|Error|error:" "$log" | cut -c1-240
if grep -q "PREFLIGHT PASS" "$log" && grep -q "MOD run" "$log"; then summary+=("preflight-k50=pass"); else summary+=("preflight-k50=FAIL"); all=FAIL; fi

echo "SMOKE_SUMMARY all=$all ${summary[*]} (logs: $here/logs/smoke-mod-*.txt)"
