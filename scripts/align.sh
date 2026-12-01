#!/usr/bin/env bash
# Alignment shared by both tracks: replays the 800 raw episodes in the simulator and keeps the 678 reference episodes.
#   bash scripts/align.sh          (CPU only; parallel workers: WORKERS, default 8)
# Output: $DATA_ROOT/aligned/episodes/ (678 episodes). Episodes that are already aligned are skipped.
source "$(dirname "$0")/env.sh"
cd "$REPO/standard_track"
config=$("$PY_STANDARD" "$REPO/scripts/make_standard_config.py" --data-root "$DATA_ROOT" --model "${MODEL:-qwen25_05b}" \
  --micro-qa "${MICRO_QA:-32}" --micro-ee "${MICRO_EE:-64}")      # alignment has no smoke mode: always the full config
"$PY_STANDARD" -m omnibench --config "$config" dataset prepare --stage align --workers "${WORKERS:-8}"
log "aligned: $(ls "$DATA_ROOT/aligned/episodes" | wc -l) episodes"
