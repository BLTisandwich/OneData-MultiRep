#!/usr/bin/env bash
# Real-time QA demo videos: the routed fusion model vs. blind and single-representation models, one episode per task.
#   bash scripts/limited_demo.sh                       # splits test_iid, test_compositional, test_visual_ood
#   SPLITS=test_iid bash scripts/limited_demo.sh
# Needs the sweep outputs (scripts/limited_sweep.sh). Videos: $DATA_ROOT/results/limited_track/demo_<split>/*.mp4
source "$(dirname "$0")/env.sh"
extra=()
[ -n "${SMOKE:-}" ] && extra=(--limit 512 --epochs 1)
export OMNI_PHASE_ROOTS="$DATA_ROOT/raw"     # expert phases of aligned episodes come from the raw episodes
for split in ${SPLITS:-test_iid test_compositional test_visual_ood}; do
  log "demo $split"
  "$PY_LIMITED" "$REPO/limited_track/scripts/omni_demo.py" --workdir "$LIMITED_WORK" --cache "$LIMITED_CACHE" \
    --episodes-root "$DATA_ROOT/aligned" --split "$split" --out "demo_$split" "${extra[@]}" "$@"
done
