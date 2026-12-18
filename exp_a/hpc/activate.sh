#!/usr/bin/env bash
source hpc/sharanga.sh || return 1
if [[ ! -x "$PROFILE_ENV/bin/python" ]]; then
  echo 'Create the environment first with bash hpc/setup.sh env-only'
  return 1
fi
conda activate "$PROFILE_ENV" || return 1
[[ "$(command -v python)" == "$PROFILE_ENV/bin/python" ]] || return 1
python --version
