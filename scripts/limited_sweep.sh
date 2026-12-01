#!/usr/bin/env bash
# Limited Track: the 21 budget-matched settings (2M trainable parameters each, frozen Qwen2.5-0.5B) + the router, one GPU.
#   bash scripts/limited_sweep.sh               # full sweep, 1 h 46 min on one A100 (about 5 min per setting)
#   SMOKE=1 bash scripts/limited_sweep.sh       # every code path on 512 examples, 1 epoch
# Outputs in $DATA_ROOT/results/limited_track: results_omni_v1/*.json, ckpt_robot/, stages_robot.json (router), figures.
source "$(dirname "$0")/env.sh"
extra=()
[ -n "${SMOKE:-}" ] && extra=(--limit 512 --epochs 1)
"$PY_LIMITED" "$REPO/limited_track/scripts/run_multirep.py" --notebook "$REPO/limited_track/multirep_robot.ipynb" \
  --cache "$LIMITED_CACHE" --workdir "$LIMITED_WORK" "${extra[@]}" "$@"
