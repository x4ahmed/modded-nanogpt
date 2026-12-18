#!/usr/bin/env bash
# One allocated RTX 5090. The Python runner checks the candidate and runs both arms.
set -euo pipefail
cd "$(dirname "$0")/.."
control=pr422-moe-baseline
candidate=experiment/expert-reduction
if [[ $(git branch --show-current) != "$candidate" ]]; then
    echo "Start on $candidate." >&2
    exit 1
fi
if ! git show-ref --verify --quiet "refs/heads/$control"; then
    git branch --track "$control" "origin/$control"
fi
# Bash must close this candidate-only script before the runner switches branches.
# Otherwise a shared filesystem can keep the unlinked file visible in tools/.
exec python -u tools/run_pair.py --check-baseline --seeds 999 --label moe768 --candidate-env RTX_MOE_HIDDEN=768
