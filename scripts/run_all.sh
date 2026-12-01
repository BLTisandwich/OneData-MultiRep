#!/usr/bin/env bash
# Every step, in README order, on one GPU machine (about 15 h on one A100 40 GB, plus the CPU-bound alignment).
#   DATA_ROOT=/path LEE_TAR=... LAZIZBEK_TAR=... bash scripts/run_all.sh
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
bash "$D/get_data.sh"            # 1. dataset (download; or regenerate with data_generation/)
bash "$D/align.sh"               #    shared alignment, 800 -> 678 episodes
bash "$D/limited_cache.sh"       # 2. Limited Track
bash "$D/limited_sweep.sh"
bash "$D/standard_prepare.sh"    # 3. Standard Track
bash "$D/standard_run.sh"
bash "$D/limited_demo.sh"        # 4. visualization and demos
bash "$D/figures.sh"
