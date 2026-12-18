#!/usr/bin/env bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=profile-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source hpc/paths.sh
export PATH="$PROFILE_ENV/bin:$PATH"
export CONDA_PREFIX="$PROFILE_ENV"
[[ "$(command -v python)" == "$PROFILE_ENV/bin/python" ]] || exit 1
GPU_UUID=$(python guard.py)
echo "Assigned device $GPU_UUID"
if [[ "$1" == probe ]]; then
  nvidia-smi -i "$GPU_UUID"
  for tool in nsys ncu; do command -v "$tool" || echo "$tool unavailable on PATH"; done
  exit 0
fi

export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
mode=$1
model=${2:-llama}
shift
if (($#)); then shift; fi
out=${RESULTS:-results}
prefix="$out/traces/$model-${SLURM_JOB_ID:-$$}"
mkdir -p "$out/traces"
cmd=(python run.py "$mode" --out "$out" --model "$model" "$@")
case "$mode" in
 nsys)
  nsys profile --trace=cuda,nvtx --sample=none --export=sqlite -o "$prefix" "${cmd[@]}"
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_size_sum,cuda_gpu_mem_time_sum --format csv "$prefix.sqlite" > "$prefix.stats.csv"
  python trace.py "$prefix.sqlite" ;;
 ncu)
  ncu --clock-control none --cache-control none --nvtx --nvtx-include "prefill/" --nvtx-include "decode/" --set detailed --launch-count "${KERNEL_LIMIT:-20}" -o "$prefix" "${cmd[@]}"
  ncu --import "$prefix.ncu-rep" --page raw --csv > "$prefix.counters.csv" ;;
 *) "${cmd[@]}" ;;
esac
