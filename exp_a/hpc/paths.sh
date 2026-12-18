#!/usr/bin/env bash
export PROFILE_ROOT=/scratch/spanda/llm_measurements/exp_a
if [[ "$PWD" != "$PROFILE_ROOT" || ! -f "$PROFILE_ROOT/run.py" ]]; then
  echo "Run from $PROFILE_ROOT" >&2
  return 1
fi
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export TORCH_HOME="$PROFILE_ROOT/.cache/torch"
export HF_HUB_DOWNLOAD_TIMEOUT=120
export PROFILE_ENV="$PROFILE_ROOT/.conda311"
export XDG_CACHE_HOME="$PROFILE_ROOT/.cache"
export CONDA_PKGS_DIRS="$XDG_CACHE_HOME/conda"
export HF_HOME="$XDG_CACHE_HOME/hf"
export HF_TOKEN_PATH="$HF_HOME/token"
export HF_HUB_CACHE="$HF_HOME/hub"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export TMPDIR="$PROFILE_ROOT/tmp"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export RESULTS="$PROFILE_ROOT/results"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX
mkdir -p "$TMPDIR" "$HF_HOME" "$RESULTS" "$CONDA_PKGS_DIRS" || return 1
