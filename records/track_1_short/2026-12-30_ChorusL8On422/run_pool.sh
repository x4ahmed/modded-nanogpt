#!/usr/bin/env bash
# The two pools for Chorus lean (layer 8, fp8, no pad, static grad scale; user 2026-12-30), on one 8xH100 node, from
# the repository root (the 2026-12-28 kit, with the arm CHORUS=lean):
#
#   run_pool.sh pool1 [seeds=4] [first=0]
#       #422 (baseline) and Chorus lean at #422's 1049 steps, both with TRAIN_SEED=s for each seed, order alternating
#       (B F, F B, ...): the gain and the time cost on H100, which size the step cut (pool_statistics.py prints it).
#   run_pool.sh pool2 <scheduled> [runs=12] [first=0]
#       Chorus lean with NUM_SCHEDULED_ITERATIONS=<scheduled> (#422: 981) for <runs> runs (seeds 100+i), with one #422
#       leg (seed 200+i) after the 2nd, 6th, 10th, ... cut run: F F B F F | F F B F F | ... Pool 1's #422 runs count as
#       baseline too (same node, same code). Time left at the end: run again with first = the runs done so far;
#       decide by the clock, never by the losses seen; every finished run counts.
#
# The baseline legs run #422's own commit from a second checkout (../modded-nanogpt-record-422), byte for byte, at
# 1049 steps. CHORUS and NUM_SCHEDULED_ITERATIONS are set per leg, so inherited values are refused. Each finished log
# is copied into baseline_422/, lean/ or lean_cut/ here. A failed leg stops the pool; logs already copied stay.
# POOL_DRY_RUN=1 prints the legs and runs nothing.
set -euo pipefail

pool=${1:?pool1 or pool2}
record_commit=fc772cfb7ba811c417d8c83e88ffb8defc417359  # PR #422
root=$(pwd)
here=$root/records/track_1_short/2026-12-30_ChorusL8On422
record=$root/../modded-nanogpt-record-422
dry=${POOL_DRY_RUN:-0}
for name in CHORUS NUM_SCHEDULED_ITERATIONS; do
    [[ -z "${!name+x}" ]] || { echo "unset $name: the pool sets it per leg" >&2; exit 1; }
done
[[ -f train_gpt.py && -d track_1_short ]] || { echo "run from the repository root" >&2; exit 1; }
case $pool in
    pool1) seeds=${2:-4}; first=${3:-0} ;;
    pool2) scheduled=${2:?scheduled iterations of the cut runs (pool_statistics.py prints it after pool 1)}
           runs=${3:-12}; first=${4:-0}
           [[ $scheduled =~ ^[0-9]+$ && $scheduled -ge 900 && $scheduled -lt 981 ]] \
               || { echo "scheduled must be an integer in 900..980 (#422: 981)" >&2; exit 1; } ;;
    *) echo "pool1 or pool2" >&2; exit 1 ;;
esac
if [[ $dry != 1 ]]; then
    [[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "commit or drop local changes first" >&2; exit 1; }
    git worktree prune  # a checkout made in an earlier container is gone; forget it
    [[ -d $record ]] || git worktree add --detach "$record" "$record_commit"
    [[ "$(git -C "$record" rev-parse HEAD)" == "$record_commit" ]] || { echo "$record is not the #422 commit" >&2; exit 1; }
    export DATA_PATH=${DATA_PATH:-$root}
    mkdir -p "$here/baseline_422" "$here/lean" "$here/lean_cut"
fi

leg() {  # leg <B|F|C> <seed>
    local arm=$1 seed=$2 dir=$root folder before after log
    local -a env=(TRAIN_SEED=$seed)
    case $arm in
        B) dir=$record; folder=baseline_422 ;;
        F) folder=lean; env+=(CHORUS=lean) ;;
        C) folder=lean_cut; env+=(CHORUS=lean NUM_SCHEDULED_ITERATIONS=$scheduled) ;;
    esac
    echo "=== $(date -u +%FT%TZ) $pool seed $seed $folder ${env[*]}"
    [[ $dry == 1 ]] && return
    before=$(ls "$dir/logs" 2>/dev/null | sort || true)
    (cd "$dir" && env "${env[@]}" torchrun --standalone --nproc_per_node=8 train_gpt.py)
    after=$(ls "$dir/logs" | sort)
    log=$(comm -13 <(echo "$before") <(echo "$after") | grep '\.txt$')
    [[ $(echo "$log" | wc -l) -eq 1 ]] || { echo "expected one new log in $dir/logs" >&2; exit 1; }
    cp "$dir/logs/$log" "$here/$folder/$log"
    grep -h "^step:[0-9]*/[0-9]* val_loss" "$here/$folder/$log" | tail -1
}

if [[ $pool == pool1 ]]; then
    for ((s = first; s < first + seeds; s++)); do
        if ((s % 2 == 0)); then leg B "$s"; leg F "$s"; else leg F "$s"; leg B "$s"; fi
    done
    echo "=== $(date -u +%FT%TZ) POOL1 DONE seeds=$first..$((first + seeds - 1))"
else
    for ((i = first; i < first + runs; i++)); do
        leg C $((100 + i))
        if ((i % 4 == 1)); then leg B $((200 + i)); fi
    done
    echo "=== $(date -u +%FT%TZ) POOL2 DONE scheduled=$scheduled runs=$first..$((first + runs - 1))"
fi
