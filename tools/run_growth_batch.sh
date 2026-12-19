#!/usr/bin/env bash
# Feed this file to bash via git show. Holding a branch-local script open across
# checkouts can leave an untracked .nfs file in tools/ and trip the clean check.
set -euo pipefail
base=pr422-moe-baseline
pin=f369135afcb9e1f794864d23b57ec15376379075
names=(mlp-growth moe-16x768 moe-16x1024-delay)
specs=("RTX_MLP_GROWTH=1" "RTX_MOE_EXPERTS=16 RTX_MOE_HIDDEN=768" "RTX_MOE_EXPERTS=16 RTX_MOE_INTERVAL=2")
if [[ -n $(git status --porcelain) ]]; then
    git status --short >&2
    echo "Clean the checkout before starting the batch." >&2
    exit 1
fi
# Check all refs before using any GPU time. Never reset a local branch.
for branch in "$base" "${names[@]/#/experiment/}"; do
    remote=$(git rev-parse --verify "refs/remotes/origin/$branch^{commit}")
    if [[ $branch == "$base" ]]; then
        [[ $remote == "$pin" ]] || { echo "Wrong #422 control" >&2; exit 1; }
    else
        [[ $(git merge-base "$pin" "$remote") == "$pin" ]] || exit 1
    fi
    if ! git show-ref --verify --quiet "refs/heads/$branch"; then
        git branch --track "$branch" "origin/$branch"
    fi
    if ! git merge-base --is-ancestor "$branch" "$remote"; then
        echo "Local $branch has extra commits. Stopping without moving it." >&2
        exit 1
    fi
done
[[ $(git rev-parse "$base") == "$pin" ]] || { echo "Wrong local #422 control" >&2; exit 1; }
mkdir -p logs
stamp=$(date -u +%Y%m%dT%H%M%SZ)
failed=0
checks=(--check-baseline)
for i in "${!names[@]}"; do
    name=${names[i]}
    branch=experiment/$name
    git switch "$branch"
    git merge --ff-only "origin/$branch"
    [[ $(git rev-parse HEAD) == "$(git rev-parse "origin/$branch")" ]] || exit 1
    log=logs/growth-batch-$name-$stamp.console.txt
    read -ra settings <<< "${specs[i]}"
    flags=()
    for setting in "${settings[@]}"; do flags+=(--candidate-env "$setting"); done
    if python -u tools/run_pair.py "${checks[@]}" --alternate-order --seeds 999 1000 --label "$name" \
        "${flags[@]}" 2>&1 | tee "$log"; then
        checks=()
    else
        echo "PAIR_FAILED $name" | tee -a "$log"
        failed=1
    fi
done
echo "Batch $stamp"
grep -hE '^(PAIR_(COMPLETE|FAILED)|PAIRED_SUMMARY)' logs/growth-batch-*-"$stamp".console.txt || true
exit "$failed"
