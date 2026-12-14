#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
DATA_ROOT="${ORCATCA_DATA_ROOT:-/mnt/j/DCLED2027/dclde_2027_killer_whales}"
WORKSPACE="${ORCATCA_WORKSPACE:-$HOME/runs/orcatca-gpu25}"
if [[ $# -gt 0 && "$1" != --* ]]; then DATA_ROOT="$1"; shift; fi
if [[ $# -gt 0 && "$1" != --* ]]; then WORKSPACE="$1"; shift; fi
if [[ "${1:-}" == --resume ]]; then shift; set -- --resume-setup "$@"; fi
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
exec bash "$ROOT/run.sh" gpu-init --data-root "$DATA_ROOT" \
  --destination "$WORKSPACE" --gpus 0 1 --start "$@"
