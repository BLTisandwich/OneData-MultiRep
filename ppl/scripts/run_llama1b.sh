#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python -m omnibench --config configs/llama32_1b_complete.yaml run \
  --devices "${OMNIBENCH_DEVICES:-16}" --tracks action qa joint_action
