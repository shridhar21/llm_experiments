#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source hpc/paths.sh
if [[ ! -x "$PROFILE_ENV/bin/python" ]]; then
  conda create -y --prefix "$PROFILE_ENV" python=3.11 pip
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$PROFILE_ENV"
[[ "$CONDA_PREFIX" == "$PROFILE_ENV" && "$(command -v python)" == "$PROFILE_ENV/bin/python" ]] || exit 1
if [[ ${1:-} == env-only ]]; then exit 0; fi
python -m pip install --upgrade pip
python -m pip install "torch==2.9.1" --index-url "${TORCH_INDEX_URL:?Set TORCH_INDEX_URL to the cluster-compatible PyTorch wheel index}"
python -m pip install -r requirements.txt
python -m pip check
python -m pip freeze > environment.lock
python -m unittest test_guard test_local
