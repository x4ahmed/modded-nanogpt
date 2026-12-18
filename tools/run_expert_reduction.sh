#!/usr/bin/env bash
# One allocated RTX 5090. The Python runner checks the candidate and runs both arms.
set -euo pipefail
cd "$(dirname "$0")/.."
control=pr422-moe-baseline
candidate=experiment/expert-reduction
pin=f369135afcb9e1f794864d23b57ec15376379075
if [[ $(git branch --show-current) != "$candidate" || -n $(git status --porcelain) ]]; then
    echo "Start on a clean $candidate checkout." >&2
    exit 1
fi
if ! git show-ref --verify --quiet "refs/heads/$control"; then
    git branch --track "$control" "origin/$control"
fi
if [[ $(git rev-parse "$control") != "$pin" ]]; then
    echo "Expected $control at $pin. No branch was moved." >&2
    exit 1
fi
# Keep the rest of the script in memory while the control checkout is active.
run_pair() {
    git switch "$control"
    trap 'git switch "$candidate"' EXIT
    python -u tests/check_rtx5090.py --seed 999
    git switch "$candidate"
    trap - EXIT
    python -u tools/run_pair.py --seeds 999 --label moe768 --candidate-env RTX_MOE_HIDDEN=768
}
run_pair
