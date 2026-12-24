#!/usr/bin/env bash
# Run after git fetch origin, on one allocated 5090. Both branches carry this script.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
branches=(experiment/moe-fused-shapes experiment/moe-16x768-anvil)
base=f369135afcb9e1f794864d23b57ec15376379075
if [[ -n $(git status --porcelain) ]]; then
    git status --short
    echo "Use a clean checkout." >&2
    exit 1
fi
if ! git show-ref --verify --quiet refs/heads/pr422-moe-baseline; then
    git branch --track pr422-moe-baseline origin/pr422-moe-baseline
fi
if [[ $(git rev-parse pr422-moe-baseline) != "$base" ]]; then
    echo "Unexpected local #422 reference, leaving it untouched." >&2
    exit 1
fi
# Check both remote-tracking refs before spending GPU time on the first pair.
commits=()
for branch in "${branches[@]}"; do
    sha=$(git rev-parse --verify "refs/remotes/origin/$branch^{commit}")
    git merge-base --is-ancestor "$base" "$sha"
    if git show-ref --verify --quiet "refs/heads/$branch"; then
        git merge-base --is-ancestor "$branch" "$sha" || {
            echo "Local $branch has diverged from origin." >&2
            exit 1
        }
    fi
    commits+=("$sha")
done
log="logs/moe-followups-$(date -u +%Y%m%dT%H%M%SZ)-$$.txt"
echo "Batch log $log"
for i in "${!branches[@]}"; do
    branch=${branches[i]}
    if git show-ref --verify --quiet "refs/heads/$branch"; then
        git switch "$branch"
    else
        git switch --track "origin/$branch"
    fi
    git merge --ff-only "${commits[i]}"
    [[ $(git rev-parse HEAD) == "${commits[i]}" ]]
    echo "BATCH_START branch=$branch commit=${commits[i]}" | tee -a "$log"
    if ! bash tools/run_phase4_pair.sh 2>&1 | tee -a "$log"; then
        echo "BATCH_FAILED branch=$branch" | tee -a "$log"
        exit 1
    fi
    echo "BATCH_DONE branch=$branch" | tee -a "$log"
done
