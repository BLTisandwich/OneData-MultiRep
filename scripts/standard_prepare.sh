#!/usr/bin/env bash
# Standard Track data: config -> base model + frozen encoders -> align (also used by the Limited Track) -> caches -> QA.
#   bash scripts/standard_prepare.sh                                   # 0.5B, micro batches for a 40 GB GPU
#   MODEL=llama32_1b MICRO_QA=8 MICRO_EE=16 bash scripts/standard_prepare.sh   # another backbone / a 24 GB GPU
# Mostly CPU (alignment replays all 800 episodes in the simulator); scales with WORKERS (default 8).
source "$(dirname "$0")/env.sh"
cd "$REPO/standard_track"
smoke=(); [ -n "${SMOKE:-}" ] && smoke=(--smoke)
"$PY_STANDARD" "$REPO/scripts/make_standard_config.py" --data-root "$DATA_ROOT" --model "${MODEL:-qwen25_05b}" \
  --micro-qa "${MICRO_QA:-32}" --micro-ee "${MICRO_EE:-64}" "${smoke[@]}"
P() { "$PY_STANDARD" -m omnibench --config "$STD_CONFIG" "$@"; }
P fetch --encoders
for stage in align cache static qa; do
  log "dataset prepare --stage $stage"
  P dataset prepare --stage "$stage" --workers "${WORKERS:-8}"
done
P dataset check || log "WARNING: dataset check differs from the frozen snapshot (expected: 4,449 instead of 4,469 QA items)"
P doctor
