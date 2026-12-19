#!/usr/bin/env bash
set -euo pipefail
exec python -u tools/run_pair.py --check-baseline --seeds 999 --label canon-c --candidate-env RTX_CANON_C=1
