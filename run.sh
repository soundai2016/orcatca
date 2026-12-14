#!/usr/bin/env bash
set -Eeuo pipefail
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export ORCATCA_ROOT="$ROOT"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 LOGURU_DIAGNOSE=NO
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
umask 077
PY="${PYTHON_BIN:-python}"

load_cann() {
  local cann_script="${CANN_ENV_SCRIPT:-}"
  if [[ -z "$cann_script" && "${CONDA_DEFAULT_ENV:-}" == "orcatca-npu" ]]; then
    cann_script="/usr/local/Ascend/cann-8.5.1/set_env.sh"
  fi
  if [[ -n "$cann_script" && -r "$cann_script" ]]; then
    set +u
    source "$cann_script"
    set -u
  fi
  cd "$ROOT"
}

case "${1:-}" in
  material)
    shift
    exec "$PY" "$ROOT/analysis/material.py" "$@"
    ;;
  release)
    shift
    exec "$PY" "$ROOT/scripts/export_release.py" "$@"
    ;;
  normalize)
    shift
    if (( $# == 0 )); then
      if [[ -n "${ORCATCA_CORPUS:-}" && -n "${ORCATCA_SIGNALS:-}" ]]; then
        printf '%s\n' 'Set only one of ORCATCA_CORPUS and ORCATCA_SIGNALS.' >&2
        exit 2
      elif [[ -n "${ORCATCA_CORPUS:-}" ]]; then
        set -- --corpus "$ORCATCA_CORPUS"
      elif [[ -n "${ORCATCA_SIGNALS:-}" ]]; then
        set -- --signals "$ORCATCA_SIGNALS"
      else
        printf '%s\n' 'normalize needs audio input; choose --corpus PATH or --signals PATH.' \
          'You may also set ORCATCA_CORPUS or ORCATCA_SIGNALS before running it without arguments.' ''
        exec "$PY" "$ROOT/analysis/rescore.py" --help
      fi
    fi
    case "${1:-}" in -h|--help) ;; *) load_cann ;; esac
    exec "$PY" "$ROOT/analysis/rescore.py" "$@"
    ;;
  check|html)
    printf '%s\n' 'Use: bash run.sh material  (Fig. 1–4 and paper tables; no HTML).' >&2
    exit 2
    ;;
  -h|--help)
    printf '%s\n' 'Paper and release commands:' \
      '  material    regenerate paper Fig. 1–4 and JSON tables in material/' \
      '  normalize   rescore audio with frozen models (--corpus or --signals)' \
      '  release     export completed fits; replace generated release files by default' \
      '              use --no-overwrite with material or release to refuse replacement' ''
    exec "$PY" -m orcatca --help
    ;;
esac

load_cann
exec "$PY" -m orcatca "$@"
