#!/usr/bin/env bash
# Every step, in order, on one GPU machine (about 15 h on one A100 40 GB, plus the CPU-bound alignment). See README.md for each step.
#   DATA_ROOT=/path LEE_TAR=... LAZIZBEK_TAR=... bash scripts/run_all.sh
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
bash "$D/get_data.sh"
bash "$D/standard_prepare.sh"
bash "$D/limited_cache.sh"
bash "$D/limited_sweep.sh"
bash "$D/limited_demo.sh"
bash "$D/standard_run.sh"
