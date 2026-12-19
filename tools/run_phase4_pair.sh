#!/usr/bin/env bash
set -euo pipefail
exec python -u tools/run_pair.py --check-baseline --seeds 999 --label product-memory --candidate-env RTX_PKM=1
