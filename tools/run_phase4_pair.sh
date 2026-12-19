#!/usr/bin/env bash
# exec closes the branch-local launcher before the checkout changes on NFS.
set -euo pipefail
base=pr422-moe-baseline
pin=f369135afcb9e1f794864d23b57ec15376379075
[[ $(git branch --show-current) == experiment/contrastive-router ]] || exit 1
[[ $(git rev-parse HEAD) == "$(git rev-parse origin/experiment/contrastive-router)" ]] || exit 1
if ! git show-ref --verify --quiet "refs/heads/$base"; then
    git branch --track "$base" "origin/$base"
fi
[[ $(git rev-parse "$base") == "$pin" ]] || { echo "Wrong local control, expected $pin" >&2; exit 1; }
exec python -u tools/run_pair.py --check-baseline --alternate-order --seeds 999 1000 \
    --label contrastive-router --candidate-env RTX_CORM=1
