#!/usr/bin/env bash
# Presentation figures and demo clips -> visualization/figures/<section>/ (CPU, a few minutes).
#   bash scripts/figures.sh
# Most figures need only the result files in this repository. With DATA_ROOT set, it also makes the ones that read raw
# episodes (slides 7-8: T1_0000, T7_0001) and Standard Track rollouts (slide 23: T8_0070, T8_0090 of the Joint-to-Action
# run, or set ROLLOUTS to that run's folder).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY_LIMITED:-$REPO/.venv-limited/bin/python}"; [ -x "$PY" ] || PY=python
export MPLBACKEND=Agg
for s in fig_motivation fig_benchmark fig_protocols fig_tracks fig_limited_arch fig_limited_results fig_router \
         fig_standard_arch fig_standard_results demo_videos; do
  echo "== $s"; "$PY" "$REPO/visualization/$s.py"
done
