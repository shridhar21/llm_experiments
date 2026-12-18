#!/usr/bin/env bash
# Source from the project root. No credentials belong here.
source hpc/paths.sh || return 1
export GPU_PARTITION="${GPU_PARTITION:-gpu_a100_8}"
export HPC_ACCOUNT="${HPC_ACCOUNT:-bits}"
export HPC_QOS="${HPC_QOS-qos_gpu_a100}"
export TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
mkdir -p "$HF_HUB_CACHE" "$RESULTS" || return 1
sharanga_job() {
  local opts=()
  if [[ -z ${GPU_PARTITION:-} ]]; then
    echo 'Set GPU_PARTITION to an eligible partition listed by sinfo.' >&2
    return 1
  fi
  if ! sinfo -h -o '%P' | sed 's/[*]$//' | grep -Fxq -- "$GPU_PARTITION"; then
    echo "Partition not listed: $GPU_PARTITION" >&2
    return 1
  fi
  if [[ -n ${HPC_ACCOUNT:-} ]]; then opts+=("--account=$HPC_ACCOUNT"); fi
  if [[ -n "$HPC_QOS" ]]; then opts+=("--qos=$HPC_QOS"); fi
  sbatch --partition="$GPU_PARTITION" --nodes=1 --mem="${JOB_RAM:-32G}" --time="${JOB_TIME:-02:00:00}" "${opts[@]}" hpc/job.sh "$@"
}
sinfo -h -o '%P %G %l' | sort -u
python --version
echo "Model cache: $HF_HUB_CACHE"
echo "Results: $RESULTS"
