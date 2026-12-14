#!/usr/bin/env bash
set -Eeuo pipefail
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PY="${PYTHON_BIN:-$(command -v python)}"
INDEX="${ORCATCA_TORCH_INDEX:-https://download.pytorch.org/whl/cu132}"
TORCH_VERSION="${ORCATCA_TORCH_VERSION:-2.15.0+cu132}"
export ORCATCA_INSTALL_TORCH_VERSION="$TORCH_VERSION"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
"$PY" - <<'PY'
import sys
if not (3, 11) <= sys.version_info[:2] < (3, 15):
    raise SystemExit('Use Python 3.11-3.14; Python 3.12 is the documented environment.')
PY
"$PY" -m orcatca.devices --gpus 0 1 --profile rtx6000_ada_dual
"$PY" - <<'PY'
import importlib.util
import os
if importlib.util.find_spec('torch') is None:
    raise SystemExit(0)
import torch
expected = os.environ['ORCATCA_INSTALL_TORCH_VERSION']
if str(torch.__version__) != expected or torch.version.cuda is None:
    raise SystemExit(f'Found torch {torch.__version__}; this installer expects {expected}. '
                     'Create a fresh orcatca-gpu25 environment. Existing training environments are not replaced.')
PY
"$PY" -m pip install "torch==$TORCH_VERSION" --index-url "$INDEX"
"$PY" -m pip install -r "$ROOT/requirements.txt"
"$PY" -m pip install --no-deps -e "$ROOT"
"$PY" - <<'PY'
import torch
import os
print('PyTorch:', torch.__version__)
print('CUDA build:', torch.version.cuda)
expected = os.environ['ORCATCA_INSTALL_TORCH_VERSION']
if str(torch.__version__) != expected or torch.version.cuda is None:
    raise SystemExit('Installed PyTorch does not match the requested CUDA build.')
if expected == '2.15.0+cu132' and torch.version.cuda != '13.2':
    raise SystemExit('Expected the CUDA 13.2 PyTorch runtime.')
PY
"$PY" -m orcatca.devices --gpus 0 1 --profile rtx6000_ada_dual \
  --check-runtime --output "$ROOT/gpu_devices.json"
"$PY" -m pip freeze > "$ROOT/environment_cuda.lock.txt"
