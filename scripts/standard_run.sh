#!/usr/bin/env bash
# Standard Track training + evaluation (episode QA, offline EE, assisted execution) for one backbone on the visible GPU(s).
#   bash scripts/standard_run.sh                 # all three tracks: action qa joint_action (~10.5 h for 0.5B on one A100)
#   bash scripts/standard_run.sh qa              # one track
#   SMOKE=1 bash scripts/standard_run.sh qa      # 10-step check (after SMOKE=1 bash scripts/standard_prepare.sh)
# Outputs: $DATA_ROOT/results/standard_track/<experiment>/  (metrics JSON, checkpoints, execution rollouts with mp4s)
source "$(dirname "$0")/env.sh"
cd "$REPO/standard_track"
tracks=("$@")
[ ${#tracks[@]} -eq 0 ] && tracks=(action qa joint_action)
"$PY_STANDARD" -m omnibench --config "$STD_CONFIG" run --devices "${DEVICES:-1}" --tracks "${tracks[@]}"
