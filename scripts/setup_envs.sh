#!/usr/bin/env bash
# Two virtual environments, because the tracks pin different transformers versions. Python 3.11 and a CUDA GPU.
#   bash scripts/setup_envs.sh            # both
#   bash scripts/setup_envs.sh standard   # or: limited
# If your platform needs a specific CUDA build of torch, install it into the venv first (https://pytorch.org).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3.11}"
which="${1:-both}"
if [ "$which" = both ] || [ "$which" = standard ]; then
  "$PY" -m venv "$REPO/.venv-standard"
  "$REPO/.venv-standard/bin/pip" install -q --upgrade pip
  "$REPO/.venv-standard/bin/pip" install -q -e "$REPO/standard_track[simulation]"
  echo "standard env: $REPO/.venv-standard"
fi
if [ "$which" = both ] || [ "$which" = limited ]; then
  "$PY" -m venv "$REPO/.venv-limited"
  "$REPO/.venv-limited/bin/pip" install -q --upgrade pip
  "$REPO/.venv-limited/bin/pip" install -q -r "$REPO/limited_track/requirements.txt"
  echo "limited env:  $REPO/.venv-limited"
fi
