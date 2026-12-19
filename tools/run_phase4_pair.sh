#!/usr/bin/env bash
# exec closes the branch-local launcher before the checkout changes on NFS.
set -euo pipefail
base=pr422-moe-baseline
pin=f369135afcb9e1f794864d23b57ec15376379075
[[ $(git branch --show-current) == experiment/canon-b-fast ]] || exit 1
[[ $(git rev-parse HEAD) == "$(git rev-parse origin/experiment/canon-b-fast)" ]] || exit 1
if ! git show-ref --verify --quiet "refs/heads/$base"; then
    git branch --track "$base" "origin/$base"
fi
[[ $(git rev-parse "$base") == "$pin" ]] || { echo "Wrong local control, expected $pin" >&2; exit 1; }
PORTABLE=1 RTX_CANON_B=1 RTX_CANON_B_FAST=both python -u tools/bench_canon_b.py
exec python -u tools/run_pair.py --check-baseline --alternate-order --seeds 999 1000 \
    --label canon-b-fast --candidate-env RTX_CANON_B=1 --candidate-env RTX_CANON_B_FAST=both
