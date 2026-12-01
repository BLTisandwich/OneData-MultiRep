#!/usr/bin/env bash
# Limited Track frame cache, built from the aligned episodes (run scripts/standard_prepare.sh first: it writes $DATA_ROOT/aligned).
# CPU only, a few minutes from local disk (1.4 min with 32 cores). Output: $DATA_ROOT/omni_v1_cache_aligned.pkl (~1.9 GB; 7,200 train / 900 per other split).
source "$(dirname "$0")/env.sh"
OMNI_ROOTS="$DATA_ROOT/aligned" OMNI_OUT="$LIMITED_CACHE" OMNI_PHASE_ROOTS="$DATA_ROOT/raw" \
  "$PY_LIMITED" "$REPO/limited_track/scripts/run_notebook.py" "$REPO/limited_track/omnibench_cache.ipynb"
