# Common settings, sourced by every script in scripts/. Only DATA_ROOT is required.
#   export DATA_ROOT=/path/with/space   (about 60 GB: raw shards ~6 GB, aligned episodes + caches ~40 GB, results)
#   optional: MODEL (Standard Track backbone, default qwen25_05b), SMOKE=1 (quick check of every code path),
#             PY_STANDARD / PY_LIMITED (python of each environment, see scripts/setup_envs.sh), HF_HOME, CUDA_VISIBLE_DEVICES
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_ROOT:?set DATA_ROOT to a folder for data, caches and results}"
mkdir -p "$DATA_ROOT/raw" "$DATA_ROOT/results"
PY_STANDARD="${PY_STANDARD:-$REPO/.venv-standard/bin/python}"   # Standard Track: transformers 5.3, peft 0.18
PY_LIMITED="${PY_LIMITED:-$REPO/.venv-limited/bin/python}"      # Limited Track:  transformers 4.57
[ -x "$PY_STANDARD" ] || PY_STANDARD=python
[ -x "$PY_LIMITED" ] || PY_LIMITED=python
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STD_CONFIG="${STD_CONFIG:-$REPO/standard_track/configs/run_${MODEL:-qwen25_05b}${SMOKE:+_smoke}.yaml}"
LIMITED_CACHE="$DATA_ROOT/omni_v1_cache_aligned.pkl"
LIMITED_WORK="$DATA_ROOT/results/limited_track${SMOKE:+_smoke}"
log() { echo "[$(date '+%F %T')] $*"; }
